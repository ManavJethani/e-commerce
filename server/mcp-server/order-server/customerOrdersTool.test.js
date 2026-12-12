import test from "node:test";
import assert from "node:assert/strict";

import { createGetCustomerOrdersHandler, customerOrdersInputSchema } from "./customerOrdersTool.js";

const CUSTOMER_ID = "507f1f77bcf86cd799439011";

function mockOrderModel(orders, error = null) {
  return {
    find(filter) {
      if (error) throw error;
      assert.deepEqual(filter, { customerId: CUSTOMER_ID });
      return {
        select(fields) {
          assert.equal(fields, "orderNumber status totalAmount currency items createdAt updatedAt");
          return this;
        },
        sort(sort) {
          assert.deepEqual(sort, { createdAt: -1 });
          return this;
        },
        async lean() {
          return orders;
        },
      };
    },
  };
}

test("schema and handler retrieve authenticated customer orders", async () => {
  assert.ok(customerOrdersInputSchema.customerId);
  const handler = createGetCustomerOrdersHandler({
    connect: async () => {},
    orderModel: mockOrderModel([{ orderNumber: "ORD-1", status: "PLACED", items: [] }]),
    getTrustedCustomerId: async () => CUSTOMER_ID,
  });
  const result = await handler({ customerId: CUSTOMER_ID });
  assert.equal(result.isError, undefined);
  assert.deepEqual(result.structuredContent, { orders: [{ orderNumber: "ORD-1", status: "PLACED", items: [] }] });
});

test("handler rejects invalid or unauthorized customer identifiers", async () => {
  const handler = createGetCustomerOrdersHandler({
    getTrustedCustomerId: async () => CUSTOMER_ID,
  });
  assert.equal((await handler({ customerId: "invalid" })).isError, true);

  const unauthorized = createGetCustomerOrdersHandler({
    getTrustedCustomerId: async () => "507f1f77bcf86cd799439012",
  });
  assert.match((await unauthorized({ customerId: CUSTOMER_ID })).content[0].text, /not authorized/);
});

test("handler hides customer existence when no orders are found", async () => {
  const handler = createGetCustomerOrdersHandler({
    connect: async () => {},
    orderModel: mockOrderModel([]),
    getTrustedCustomerId: async () => CUSTOMER_ID,
  });
  const result = await handler({ customerId: CUSTOMER_ID });
  assert.equal(result.isError, true);
  assert.match(result.content[0].text, /No orders found/);
});

test("handler returns a safe error when the database fails", async () => {
  const handler = createGetCustomerOrdersHandler({
    connect: async () => { throw new Error("database down"); },
    getTrustedCustomerId: async () => CUSTOMER_ID,
  });
  const result = await handler({ customerId: CUSTOMER_ID });
  assert.equal(result.isError, true);
  assert.match(result.content[0].text, /Unable to retrieve customer orders/);
});
