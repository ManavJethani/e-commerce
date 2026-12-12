import dotenv from "dotenv";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from
  "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { connectToDatabase } from "../../db.js";
import {Product} from "../../models/Product.js";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../../..");
dotenv.config({ path: resolve(projectRoot, ".env") });

const server = new McpServer({
  name: "product-server",
  version: "1.0.0",
});


server.registerTool(
  "search_products",
  {
    description: `
      Search the product catalog using product name,
      brand, category, price range, color, usage and
      inventory availability.

      Use this tool when the user wants to discover,
      filter, compare or find multiple products.

      For cheapest or most expensive requests,
      use the appropriate sortBy value.
    `,
    inputSchema: {
      query: z.string().optional(),
      brand: z.string().optional(),
      category: z.string().optional(),
      minPrice: z.number().nonnegative().optional(),
      maxPrice: z.number().nonnegative().optional(),
      color: z.string().optional(),
      usage: z.string().optional(),
      availableOnly: z.boolean().default(true),
      sortBy: z.enum([
        "price_asc",
        "price_desc",
        "name_asc"
      ]).optional(),
      limit: z.number().int().min(1).max(50).default(10),
    },
  },
  async ({
    query,
    brand,
    category,
    minPrice,
    maxPrice,
    color,
    usage,
    availableOnly,
    sortBy,
    limit,
  }) => {
    try {
      await connectToDatabase();

      const filter: any = {};

      // Search product name, brand and description
      if (query?.trim()) {
        const escaped = query.trim().replace(
          /[.*+?^${}()|[\]\\]/g,
          "\\$&"
        );

        const regex = new RegExp(escaped, "i");

        filter.$or = [
          { name: regex },
          { brand: regex },
          { description: regex },
        ];
      }

      if (brand) {
        filter.brand = new RegExp(
          brand.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
          "i"
        );
      }

      if (category) {
        filter.category = new RegExp(
          category.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"),
          "i"
        );
      }

      if (minPrice !== undefined || maxPrice !== undefined) {
        filter.price = {};

        if (minPrice !== undefined) {
          filter.price.$gte = minPrice;
        }

        if (maxPrice !== undefined) {
          filter.price.$lte = maxPrice;
        }
      }

      if (color) {
        filter["attributes.color"] =
          new RegExp(`^${color}$`, "i");
      }

      if (usage) {
        filter["attributes.usage"] =
          new RegExp(usage, "i");
      }

      if (availableOnly) {
        filter["inventory.available"] = true;
      }

      // Stdio MCP reserves stdout for protocol messages, so diagnostics go to stderr.
      console.error("Product search arguments:", {
        query,
        brand,
        category,
        minPrice,
        maxPrice,
        color,
        usage,
        availableOnly,
        sortBy,
        limit,
      });

      console.error("MongoDB filter:", filter);

      const sortOptions: Record<string, any> = {
        price_asc: { price: 1 },
        price_desc: { price: -1 },
        name_asc: { name: 1 },
      };

      const sort = sortBy
        ? sortOptions[sortBy]
        : { name: 1 };

      const [products, total] = await Promise.all([
        Product.find(filter)
          .select(
            "productId name brand category description price attributes inventory"
          )
          .sort(sort)
          .limit(limit)
          .lean(),

        Product.countDocuments(filter),
      ]);

      console.error(`Found ${total} products matching the search criteria.`);

      return {
        content: [
          {
            type: "text",
            text: JSON.stringify(
              { total, returned: products.length, products },
              null,
              2
            ),
          },
        ],
        structuredContent: {
          total,
          returned: products.length,
          products,
        },
      };
    } catch (error) {
      console.error("Product search failed:", error);

      return {
        isError: true,
        content: [
          {
            type: "text",
            text: "Unable to search products.",
          },
        ],
      };
    }
  }
);


const transport = new StdioServerTransport();

await server.connect(transport);