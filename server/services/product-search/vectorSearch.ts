
import { Product } from "../../models/Product.js";
import { generateEmbedding } from "./embeddingService.ts";

interface VectorSearchOptions {
  query: string;
  category?: string;
  brand?: string;
  maxPrice?: number;
  availableOnly?: boolean;
  limit?: number;
}

export async function vectorSearch({
  query,
  category,
  brand,
  maxPrice,
  availableOnly = true,
  limit = 10,
}: VectorSearchOptions) {

  // 1. Generate query embedding
  const queryVector = await generateEmbedding(query);

  // 2. Construct pre-filters
  const vectorFilter: Record<string, any> = {};

  if (category) {
    vectorFilter.category = category;
  }

  if (brand) {
    vectorFilter.brand = brand;
  }

  if (maxPrice !== undefined) {
    vectorFilter.price = { $lte: maxPrice };
  }

  if (availableOnly) {
    vectorFilter["inventory.available"] = true;
  }

  // 3. Execute vector search
  const results = await Product.aggregate([
    {
      $vectorSearch: {
        index: "product_vector_index",
        path: "embedding",
        queryVector,
        numCandidates: Math.max(limit * 15, 100),
        limit,
        ...(Object.keys(vectorFilter).length > 0 && {
          filter: vectorFilter,
        }),
      },
    },
    {
      $project: {
        _id: 0,
        productId: 1,
        name: 1,
        brand: 1,
        category: 1,
        description: 1,
        price: 1,
        attributes: 1,
        inventory: 1,
        score: {
          $meta: "vectorSearchScore",
        },
      },
    },
  ]);

  return results;
}
