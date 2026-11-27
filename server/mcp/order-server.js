import "dotenv/config";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { connectToDatabase } from "../db.js";
import { Order } from "../models/Order.js";

const orderNumberSchema = z.string().trim().min(1).max(100);
const customerIdSchema = z.string().regex(/^[a-f\d]{24}$/i, "customerId must be a MongoDB ObjectId.");

function textResult(value, isError = false) {
  return {
    content: [{ type: "text", text: JSON.stringify(value, null, 2) }],
    ...(isError ? { isError: true } : {}),
  };
}

async function withDatabase(operation) {
  try {
    await connectToDatabase();
    return await operation();
  } catch (error) {
    console.error("Order MCP operation failed:", error);
    return textResult({ error: "Unable to access order data." }, true);
  }
}

export function createOrderMcpServer() {
  const server = new McpServer({ name: "order-mcp", version: "1.0.0" });

  server.registerTool("get_order", {
    title: "Get order",
    description: "Find one order by its order number.",
    inputSchema: { orderNumber: orderNumberSchema },
    annotations: { readOnlyHint: true },
  }, async ({ orderNumber }) => withDatabase(async () => {
    const order = await Order.findOne({ orderNumber }).lean();
    return order ? textResult({ order }) : textResult({ error: `No order found for ${orderNumber}.` }, true);
  }));

  server.registerTool("get_customer_orders", {
    title: "Get customer orders",
    description: "List all orders belonging to a customer, newest first.",
    inputSchema: { customerId: customerIdSchema },
    annotations: { readOnlyHint: true },
  }, async ({ customerId }) => withDatabase(async () => {
    const orders = await Order.find({ customerId }).sort({ createdAt: -1 }).lean();
    return textResult({ customerId, count: orders.length, orders });
  }));

  server.registerTool("cancel_order", {
    title: "Cancel order",
    description: "Cancel an order by number. Delivered and already-cancelled orders cannot be cancelled.",
    inputSchema: { orderNumber: orderNumberSchema },
    annotations: { readOnlyHint: false, destructiveHint: true },
  }, async ({ orderNumber }) => withDatabase(async () => {
    const order = await Order.findOne({ orderNumber });
    if (!order) return textResult({ error: `No order found for ${orderNumber}.` }, true);
    if (order.status === "DELIVERED" || order.status === "CANCELLED") {
      return textResult({ error: `Order ${orderNumber} cannot be cancelled because it is ${order.status}.` }, true);
    }
    order.status = "CANCELLED";
    await order.save();
    return textResult({ order: order.toObject(), message: `Order ${orderNumber} was cancelled.` });
  }));

  return server;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await createOrderMcpServer().connect(new StdioServerTransport());
}
