
---
name: product-search
description: Instructions for product discovery, catalog search, filtering, and recommendations.
---

# Product Search Skill

## Purpose
Help customers discover and compare products from the CommerceOps catalog.

## Product Category Mapping

Understand the difference between a product type and its
top-level catalog category.

| Product type | Catalog category |
|---|---|
| Headphones | Electronics |
| Smartphones | Electronics |
| Laptops | Electronics |
| Speakers | Electronics |
| T-shirts | Clothing |
| Jeans | Clothing |
| Running shoes | Running Shoes |
| Sandals | Footwear |

Important:
- Use `query` for the specific product type.
- Use `category` for the top-level catalog category.
- Never use a product type as a category unless it
  actually exists as a catalog category.

Example:

Customer: Find headphones under ₹5,000.

Expected tool arguments:

{
  "query": "headphones",
  "category": "Electronics",
  "maxPrice": 5000,
  "availableOnly": true
}

## Price Filtering

- "Under ₹5,000" means maxPrice = 5000.
- "Above ₹2,000" means minPrice = 2000.
- "Between ₹2,000 and ₹5,000" means both filters.
- Never return products outside the requested budget.
- Sort by ascending price when the customer asks for
  the cheapest products.

## Conversation Context

Retain existing search criteria when the customer changes
only one preference.

Example:

Initial request:
Headphones under ₹5,000.

Follow-up:
Let's go for ₹8,000.

Updated search:
- query: headphones
- category: Electronics
- maxPrice: 8000

Do not discard the original product type.

## Product Recommendations

- Recommend only products returned by the MCP tool.
- Never invent prices, features, brands, or availability.
- Do not expose internal product IDs.
- Display prices using Indian currency formatting.
- Present product name, price, color, size, and
  relevant features when available, do not display product in stock information.

Example:

1. JBL Wireless Bluetooth Headphones
   - Price: ₹1,185
   - Color: Black
   - Features: Noise cancellation, Over-ear

## No Results

- Do not immediately claim products are unavailable
  without performing the relevant search.
- Verify that the product keyword, category, and
  filters are correct.
- Never silently increase the customer's budget.
- If no matching products exist, ask whether the
  customer wants to adjust their preferences.
