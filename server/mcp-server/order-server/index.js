import dotenv from "dotenv";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from
  "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { connectToDatabase } from "../../db.js";
import { Order } from "../../models/Order.js";
import {
  createGetCustomerOrdersHandler,
  customerOrdersInputSchema,
} from "./customerOrdersTool.js";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
dotenv.config({ path: resolve(projectRoot, ".env") });

const server = new McpServer({
  name: "order-server",
  version: "1.0.0",
});

server.registerTool(
  "get_order",
  {
    description: "Fetch order details using order number",
    inputSchema: {
      orderNumber: z.string().trim().min(1).max(100),
    },
  },
  async ({ orderNumber }) => {
    try {
      await connectToDatabase();
      const order = await Order.findOne({ orderNumber })
        .select("orderNumber status totalAmount currency items createdAt updatedAt")
        .lean();

      if (!order) {
        return {
          isError: true,
          content: [{ type: "text", text: `No order found for ${orderNumber}.` }],
        };
      }

      return {
        content: [{ type: "text", text: JSON.stringify(order, null, 2) }],
        structuredContent: order,
      };
    } catch (error) {
      console.error("Order lookup failed:", error);
      return {
        isError: true,
        content: [{ type: "text", text: "Unable to retrieve the order. Check the server logs and database configuration." }],
      };
    }
  }
);

server.registerTool(
  "get_customer_orders",
  {
    description: "List orders for the authenticated customer. Requires trusted customer context.",
    inputSchema: customerOrdersInputSchema,
    annotations: { readOnlyHint: true },
  },
  createGetCustomerOrdersHandler(),
);

server.registerTool(
  "cancel_order",
  {
    description: "Cancel an order by number. Delivered and already-cancelled orders cannot be cancelled.",
    inputSchema: {
      orderNumber: z.string().trim().min(1).max(100),
    },
  },
  async ({ orderNumber }) => {
    try {
      await connectToDatabase();
      const order = await Order.findOneAndUpdate(
        { orderNumber, status: { $nin: ["DELIVERED", "CANCELLED"] } },
        { $set: { status: "CANCELLED" } },
        { new: true, runValidators: true },
      )
        .select("orderNumber status totalAmount currency items createdAt updatedAt")
        .lean();

      if (!order) {
        const existingOrder = await Order.findOne({ orderNumber })
          .select("orderNumber status")
          .lean();

        if (!existingOrder) {
          return {
            isError: true,
            content: [{ type: "text", text: `No order found for ${orderNumber}.` }],
          };
        }

        return {
          isError: true,
          content: [{
            type: "text",
            text: `Order ${orderNumber} cannot be cancelled because it is ${existingOrder.status}.`,
          }],
        };
      }

      return {
        content: [{ type: "text", text: `Order ${orderNumber} has been cancelled.` }],
        structuredContent: order,
      };
    } catch (error) {
      console.error("Order cancellation failed:", error);
      return {
        isError: true,
        content: [{ type: "text", text: "Unable to cancel the order. Check the server logs and database configuration." }],
      };
    }
  }
);

const transport = new StdioServerTransport();

await server.connect(transport);
