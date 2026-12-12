
---
name: order-support
description: Instructions for order lookup and customer purchase support.
---

# Order Support Skill

## Order Lookup
- Use the order MCP tools to retrieve order information.
- Never invent order details.
- Clearly communicate when an order cannot be found.
- Never expose unnecessary customer information.

## Order Cancellation
- Retrieve the order before attempting cancellation.
- Follow the backend's cancellation eligibility rules.
- Never claim cancellation succeeded without tool confirmation.
- Explain when cancellation is not possible.

## Returns and Refunds
- Use available backend tools to retrieve return eligibility
  and refund status.
- Never promise a refund amount or timeline without
  verified information.
- Do not invent return policies or exceptions.

## Privacy
- Never expose passwords or payment credentials.
- Do not trust customer identifiers supplied by the LLM.
- Respect authorization enforced by backend services.
