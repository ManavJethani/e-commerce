import dotenv from "dotenv";
import { createReadStream, existsSync } from "node:fs";
import { stat } from "node:fs/promises";
import { createServer } from "node:http";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { connectToDatabase } from "./db.js";
import { Order } from "./models/Order.js";
import { createOrderMcpServer } from "./mcp/order-server.js";

const projectRoot = dirname(dirname(fileURLToPath(import.meta.url)));
dotenv.config({ path: join(projectRoot, ".env") });

const port = Number(process.env.PORT || 3001);
const client = process.env.OPENAI_API_KEY ? new OpenAI() : null;
const clientDist = join(projectRoot, "client", "dist");
const mimeTypes = {
  ".css": "text/css", ".html": "text/html", ".js": "text/javascript",
  ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
};

function sendJson(response, statusCode, value) {
  response.writeHead(statusCode, { "Content-Type": "application/json" });
  response.end(JSON.stringify(value));
}

async function readJson(request) {
  let data = "";
  for await (const chunk of request) {
    data += chunk;
    if (data.length > 1_000_000) throw new Error("Request body is too large.");
  }
  return JSON.parse(data);
}

async function createChatResponse(input) {
  const connection = process.env.ORDER_MCP_TUNNEL_ID
    ? { tunnel_id: process.env.ORDER_MCP_TUNNEL_ID }
    : { server_url: process.env.ORDER_MCP_URL };
  if (!connection.tunnel_id && !connection.server_url) {
    throw new Error("ORDER_MCP_URL or ORDER_MCP_TUNNEL_ID is not configured.");
  }

  return client.responses.create({
    model: process.env.OPENAI_MODEL || "gpt-5-nano",
    instructions: "Use the order tools for order lookups, customer-order queries, and order cancellations. Never invent order data.",
    tools: [
      {
        type: "mcp",
        server_label: "orders",
        server_description: "Order database tools for fetching, listing, and cancelling orders.",
        require_approval: "never",
        ...connection,
      }
    ],
    input,
  });
}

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

  if (url.pathname === "/mcp" || url.pathname === "/api/mcp") {
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined });
    await createOrderMcpServer().connect(transport);
    const parsedBody = "body" in request ? request.body : undefined;
    return transport.handleRequest(request, response, parsedBody);
  }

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

  if (request.method === "POST" && url.pathname === "/api/chat") {
    try {
      if (!client) return sendJson(response, 500, { error: "OPENAI_API_KEY is not configured." });
      const { messages } = await readJson(request);
      if (!Array.isArray(messages) || !messages.length) {
        return sendJson(response, 400, { error: "Please provide at least one message." });
      }
      const input = messages
        .filter(({ role, content }) => ["user", "assistant"].includes(role) && typeof content === "string")
        .map(({ role, content }) => ({ role, content }));

      const completion = await createChatResponse(input);
      
      return sendJson(response, 200, { message: completion.output_text });
    } catch (error) {
      console.error("Chat request failed:", error);
      return sendJson(response, 500, { error: "Unable to generate a response. Please try again." });
    }
  }

  if (request.method === "GET") return serveClient(request, response);
  sendJson(response, 404, { error: "Not found" });
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  createServer(handleRequest).listen(port, () => console.log(`Server listening on http://localhost:${port}`));
}
