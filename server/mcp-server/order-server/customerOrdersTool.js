import mongoose from "mongoose";
import { z } from "zod";
import { connectToDatabase } from "../../db.js";
import { Order } from "../../models/Order.js";

export const customerOrdersInputSchema = {
  customerId: z.string().trim().regex(/^[a-f\d]{24}$/i, "customerId must be a MongoDB ObjectId."),
};

function errorResult(message) {
  return {
    isError: true,
    content: [{ type: "text", text: message }],
  };
}

/**
 * Creates a read-only handler. `getTrustedCustomerId` must obtain identity from
 * authenticated application context, never from MCP/LLM tool arguments.
 */
export function createGetCustomerOrdersHandler({
  connect = connectToDatabase,
  orderModel = Order,
  getTrustedCustomerId = async () => null,
  isValidObjectId = mongoose.Types.ObjectId.isValid,
} = {}) {
  return async ({ customerId }) => {
    if (!isValidObjectId(customerId)) {
      return errorResult("Invalid customer ID.");
    }

    const trustedCustomerId = await getTrustedCustomerId();
    if (!trustedCustomerId || !isValidObjectId(trustedCustomerId)) {
      return errorResult("Customer order access requires authenticated customer context.");
    }
    if (String(trustedCustomerId) !== String(customerId)) {
      return errorResult("Customer identity is not authorized for this request.");
    }

    try {
      await connect();
      const orders = await orderModel.find({ customerId })
        .select("orderNumber status totalAmount currency items createdAt updatedAt")
        .sort({ createdAt: -1 })
        .lean();

      if (!orders.length) {
        // Do not disclose whether a Customer document exists.
        return errorResult("No orders found for the authenticated customer.");
      }

      return {
        content: [{ type: "text", text: JSON.stringify({ orders }, null, 2) }],
        structuredContent: { orders },
      };
    } catch (error) {
      console.error("Customer order lookup failed:", error);
      return errorResult("Unable to retrieve customer orders. Check the server logs and database configuration.");
    }
  };
}
