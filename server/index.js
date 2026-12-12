import dotenv from "dotenv";
import { createReadStream, existsSync } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import { Agent, MCPServerStdio, run } from "@openai/agents";
import { z } from "zod";
import { loadSkills } from "./agent/skillLoader.js";
import { connectToDatabase } from "./db.js";
import { Order } from "./models/Order.js";

const projectRoot = dirname(dirname(fileURLToPath(import.meta.url)));
// Load the root .env file regardless of which directory started this server.
dotenv.config({ path: join(projectRoot, ".env") });

const port = Number(process.env.PORT || 3001);
const clientDist = join(projectRoot, "client", "dist");

// The chat agent starts this local stdio MCP server as a child Node process.
const orderMcpServerPath = join(projectRoot, "server", "mcp-server", "order-server", "index.js");
const productMcpServerPath = join(projectRoot, "server", "mcp-server", "product-server", "index.ts");
const productCardSchema = z.object({
  productId: z.string().optional(),
  name: z.string(),
  brand: z.string().optional(),
  category: z.string().optional(),
  description: z.string().optional(),
  price: z.number(),
  attributes: z.record(z.string(), z.unknown()).default({}),
  inventory: z.object({
    available: z.boolean(),
    quantity: z.number(),
  }).optional(),
});
const chatOutputSchema = z.object({
  message: z.string(),
  products: z.array(productCardSchema),
});
const mimeTypes = {
  ".css": "text/css", ".html": "text/html", ".js": "text/javascript",
  ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
};

function sendJson(response, statusCode, value) {
  response.writeHead(statusCode, { "Content-Type": "application/json" });
  response.end(JSON.stringify(value));
}

// Read and parse JSON request bodies, with a size limit to avoid oversized payloads.
async function readJson(request) {
  let data = "";
  for await (const chunk of request) {
    data += chunk;
    if (data.length > 1_000_000) throw new Error("Request body is too large.");
  }
  return JSON.parse(data);
}

function normalizeProduct(product, index) {
  if (!product || typeof product !== "object" || typeof product.name !== "string") {
    return null;
  }

  const rawPrice = product.price;
  const price = typeof rawPrice === "number"
    ? rawPrice
    : typeof rawPrice === "string"
      ? Number(rawPrice.replace(/[^\d.-]/g, ""))
      : Number.NaN;
  if (!Number.isFinite(price)) return null;

  const attributes = product.attributes && typeof product.attributes === "object"
    ? { ...product.attributes }
    : {};
  if (typeof product.color === "string") attributes.color ??= product.color;
  if (typeof product.size === "string") attributes.size ??= product.size;
  if (Array.isArray(product.features)) attributes.features ??= product.features;
  if (typeof product.connectivity === "string") attributes.connectivity ??= product.connectivity;

  const normalized = {
    productId: typeof product.productId === "string" ? product.productId : `recommendation-${index + 1}`,
    name: product.name,
    brand: typeof product.brand === "string" ? product.brand : "",
    category: typeof product.category === "string" ? product.category : "",
    description: typeof product.description === "string" ? product.description : "",
    price,
    attributes,
  };

  if (product.inventory && typeof product.inventory.available === "boolean") {
    normalized.inventory = {
      available: product.inventory.available,
      quantity: Number.isFinite(product.inventory.quantity) ? product.inventory.quantity : 0,
    };
  }

  const parsed = productCardSchema.safeParse(normalized);
  return parsed.success ? parsed.data : null;
}

function normalizeProductList(products) {
  return Array.isArray(products)
    ? products.map(normalizeProduct).filter(Boolean)
    : [];
}

// Accept strict JSON, partial product JSON, fenced JSON, or ordinary assistant text.
export function normalizeAgentOutput(output) {
  if (typeof output === "string") {
    const trimmed = output.trim();
    const fencedJson = trimmed.replace(/^```(?:json)?\s*/i, "").replace(/\s*```$/, "");
    const objectStart = fencedJson.indexOf("{");
    const objectEnd = fencedJson.lastIndexOf("}");
    const jsonCandidate = objectStart >= 0 && objectEnd > objectStart
      ? fencedJson.slice(objectStart, objectEnd + 1)
      : fencedJson;

    try {
      const decoded = JSON.parse(jsonCandidate);
      const parsed = chatOutputSchema.safeParse(decoded);
      if (parsed.success) {
        return { ...parsed.data, products: normalizeProductList(parsed.data.products) };
      }
      if (decoded && typeof decoded === "object") {
        const products = normalizeProductList(decoded.products);
        if (typeof decoded.message === "string" || products.length > 0) {
          return {
            message: typeof decoded.message === "string" ? decoded.message : "Here are some products I found:",
            products,
          };
        }
      }
    } catch {
      // The response was plain text rather than JSON; keep it as the message.
    }

    return { message: trimmed, products: [] };
  }

  const parsed = chatOutputSchema.safeParse(output);
  if (parsed.success) {
    return { ...parsed.data, products: normalizeProductList(parsed.data.products) };
  }

  if (output && typeof output === "object") {
    const products = normalizeProductList(output.products);
    if (typeof output.message === "string" || products.length > 0) {
      return {
        message: typeof output.message === "string" ? output.message : "Here are some products I found:",
        products,
      };
    }
  }

  return { message: "I couldn't format a response. Please try again.", products: [] };
}

// Start the MCP servers, attach their tools and relevant skills to the agent, then clean up.
async function forwardAIServiceRequest(request, url) {
  const baseUrl = (process.env.AI_SERVICE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
  const hasBody = !["GET", "HEAD"].includes(request.method);
  const body = hasBody ? await readJson(request) : undefined;
  const response = await fetch(`${baseUrl}${url.pathname}${url.search}`, {
    method: request.method,
    headers: hasBody ? { "Content-Type": "application/json" } : undefined,
    body: hasBody ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(60000),
  });

  const data = await response.json();
  return { status: response.status, data };
}

async function forwardToAIService(payload) {
  const baseUrl = (process.env.AI_SERVICE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");
  const response = await fetch(`${baseUrl}/api/v1/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal: AbortSignal.timeout(60000),
  });

  const data = await response.json();
  return { status: response.status, data };
}

async function runOrderAgent(input) {
  const skills = await loadSkills(["order-support", "product-search"]);
  const orderServer = new MCPServerStdio({
    name: "Order MCP Server",
    command: process.execPath,
    args: [orderMcpServerPath],
    cwd: projectRoot,
  });
  await orderServer.connect();

  const productServer = new MCPServerStdio({
    name: "Product MCP Server",
    command: process.execPath,
    args: [productMcpServerPath],
    cwd: projectRoot,
  });

  try {
    await productServer.connect();
    const instructions = `You are CommerceOps, an e-commerce shopping and customer support assistant.
Use the connected MCP tools for factual product and order data. Never invent data.
When recommending products, return a JSON object with a concise "message" and a "products" array containing only retrieved products. Otherwise, a plain-text answer is acceptable or return an empty products array.

## Relevant skills
${skills}`;

    // The model receives order tools from MCP; instructions prohibit invented data.
    const agent = new Agent({
      name: "CommerceOps Assistant",
      model: process.env.OPENAI_MODEL || "gpt-6-luna",
      instructions: instructions, 
      mcpServers: [orderServer, productServer],
    });

    const result = await run(agent, input);
    return normalizeAgentOutput(result.finalOutput);
  } finally {
    // Close both child processes even if connecting or running one server fails.
    await Promise.allSettled([productServer.close(), orderServer.close()]);
  }
}

// Serve the built frontend. Unknown paths fall back to index.html for client routing.
async function serveClient(request, response) {
  const pathname = new URL(request.url, `http://${request.headers.host}`).pathname;
  const requestedPath = normalize(join(clientDist, pathname === "/" ? "index.html" : pathname));
  const filePath = requestedPath.startsWith(clientDist) && existsSync(requestedPath)
    ? requestedPath
    : join(clientDist, "index.html");

  try {
    const file = await stat(filePath);
    if (!file.isFile()) throw new Error("Not a file");
    response.writeHead(200, { "Content-Type": mimeTypes[extname(filePath)] || "application/octet-stream" });
    createReadStream(filePath).pipe(response);
  } catch {
    response.writeHead(404, { "Content-Type": "text/plain" });
    response.end("Client build not found. Run npm run build first.");
  }
}

export async function handleRequest(request, response) {
  const url = new URL(request.url, `http://${request.headers.host}`);

  // Look up a single order by its human-readable order number.
  if (request.method === "GET" && url.pathname.startsWith("/api/orders/")) {
    const orderNumber = decodeURIComponent(url.pathname.slice("/api/orders/".length)).trim();
    if (!orderNumber || orderNumber.includes("/")) {
      return sendJson(response, 400, { error: "A valid order number is required." });
    }

    try {
      await connectToDatabase();
      const order = await Order.findOne({ orderNumber }).lean();
      if (!order) return sendJson(response, 404, { error: "Order not found." });
      return sendJson(response, 200, { order });
    } catch (error) {
      console.error("Order lookup failed:", error);
      return sendJson(response, 500, { error: "Unable to retrieve the order." });
    }
  }

  // Create one order or a batch of orders after validating and connecting to MongoDB.
  if (request.method === "POST" && url.pathname === "/api/orders") {
    try {
      const body = await readJson(request);
      const orders = Array.isArray(body) ? body : body.orders || [body];
      if (!Array.isArray(orders) || orders.length === 0) {
        return sendJson(response, 400, { error: "Provide an order object or a non-empty orders array." });
      }

      await connectToDatabase();
      const createdOrders = await Order.create(orders);
      return sendJson(response, 201, { orders: createdOrders });
    } catch (error) {
      console.error("Order creation failed:", error);
      if (error instanceof SyntaxError || error?.name === "ValidationError") {
        return sendJson(response, 400, { error: error.message });
      }
      if (error?.code === 11000) {
        return sendJson(response, 409, { error: "An order with that orderNumber already exists." });
      }
      return sendJson(response, 500, { error: "Unable to create the order." });
    }
  }

  if (url.pathname.startsWith("/api/v1/")) {
    try {
      const result = await forwardAIServiceRequest(request, url);
      return sendJson(response, result.status, result.data);
    } catch (error) {
      console.error("Python AI service request failed:", error);
      return sendJson(response, 502, { error: "Unable to communicate with AI service." });
    }
  }

  if (request.method === "POST" && url.pathname === "/api/chat") {
    try {
      const { messages } = await readJson(request);

      if (!Array.isArray(messages) || !messages.length) {
        return sendJson(response, 400, { error: "Please provide at least one message." });
      }

      const validMessages = messages.filter(({ role, content }) =>
        ["user", "assistant"].includes(role) && typeof content === "string"
      );

      if (!validMessages.length) {
        return sendJson(response, 400, { error: "No valid messages provided." });
      }

      const result = await forwardToAIService({ messages: validMessages });

      if (result.status >= 400) {
        return sendJson(response, result.status, {
          error: result.data.detail || "AI service failed.",
        });
      }

      return sendJson(response, 200, { message: result.data.message });
    } catch (error) {
      console.error("AI service request failed:", error);
      return sendJson(response, 502, { error: "Unable to communicate with AI service." });
    }
  }

  if (request.method === "GET") return serveClient(request, response);
  sendJson(response, 404, { error: "Not found" });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  // Start the standalone HTTP server only when this file is run directly.
  createServer(handleRequest).listen(port, () => console.log(`Server listening on http://localhost:${port}`));
}
