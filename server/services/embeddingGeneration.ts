import dotenv from "dotenv";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import OpenAI from "openai";
import { Product } from "../models/Product.js";
import { connectToDatabase } from "../db.js";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
dotenv.config({ path: resolve(projectRoot, ".env") });

const openai = new OpenAI();
const embeddingModel = "text-embedding-3-small";

type ProductEmbeddingInput = {
  name: string;
  brand: string;
  category: string;
  description: string;
  price: number;
  attributes?: Record<string, unknown>;
};

function createProductText(product: ProductEmbeddingInput) {
  const attributes = Object.entries(product.attributes ?? {})
    .map(([key, value]) => `${key}: ${Array.isArray(value) ? value.join(", ") : String(value)}`)
    .join("; ");

  return [
    `Product: ${product.name}`,
    `Brand: ${product.brand}`,
    `Category: ${product.category}`,
    `Description: ${product.description}`,
    `Price: ${product.price}`,
    attributes ? `Attributes: ${attributes}` : "",
  ].filter(Boolean).join("\n");
}

async function generateProductEmbeddings() {
  await connectToDatabase();

  const products = await Product.find({
    embedding: { $exists: false }
  })
    .select("productId name brand category description price attributes")
    .lean();

  if (products.length === 0) {
    console.log("All products already have embeddings.");
    return;
  }

  const batchSize = 100;
  let processed = 0;

  for (let i = 0; i < products.length; i += batchSize) {
    const batch = products.slice(i, i + batchSize);

    const inputs = batch.map(createProductText);

    const response = await openai.embeddings.create({
      model: embeddingModel,
      input: inputs,
    });

    if (response.data.length !== batch.length) {
      throw new Error(`Expected ${batch.length} embeddings, received ${response.data.length}.`);
    }

    const operations = batch.map((product, index) => ({
      updateOne: {
        filter: { productId: product.productId },
        update: {
          $set: {
            embedding: response.data[index].embedding,
          },
        },
      },
    }));

    await Product.bulkWrite(operations);
    processed += batch.length;

    console.log(
      `Processed ${processed} / ${products.length}`
    );
  }

  console.log(`Generated ${embeddingModel} embeddings for ${processed} products.`);
}

try {
  await generateProductEmbeddings();
} catch (error) {
  console.error("Product embedding generation failed:", error);
  process.exitCode = 1;
} finally {
  const mongoose = (await import("mongoose")).default;
  await mongoose.disconnect();
}