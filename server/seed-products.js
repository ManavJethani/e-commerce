import dotenv from "dotenv";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import mongoose from "mongoose";
import { connectToDatabase } from "./db.js";
import { Product } from "./models/Product.js";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const datasetPath = resolve(projectRoot, "commerceops_products_10000.json");
dotenv.config({ path: resolve(projectRoot, ".env") });

function loadProducts() {
  const products = JSON.parse(readFileSync(datasetPath, "utf8"));
  if (!Array.isArray(products) || products.length === 0) {
    throw new Error("The product JSON must contain a non-empty array.");
  }

  const productIds = new Set();
  for (const [index, product] of products.entries()) {
    const valid = product &&
      typeof product.productId === "string" && product.productId.trim() &&
      typeof product.name === "string" &&
      typeof product.brand === "string" &&
      typeof product.category === "string" &&
      typeof product.description === "string" &&
      Number.isFinite(product.price) && product.price >= 0 &&
      product.attributes && typeof product.attributes === "object" && !Array.isArray(product.attributes) &&
      product.inventory && typeof product.inventory.available === "boolean" &&
      Number.isInteger(product.inventory.quantity) && product.inventory.quantity >= 0;

    if (!valid) {
      throw new Error(`Invalid product data at array index ${index}.`);
    }
    if (productIds.has(product.productId)) {
      throw new Error(`Duplicate productId in JSON: ${product.productId}`);
    }
    productIds.add(product.productId);
  }

  return products;
}

try {
  const products = loadProducts();
  await connectToDatabase();

  let inserted = 0;
  let modified = 0;
  const batchSize = 500;

  for (let start = 0; start < products.length; start += batchSize) {
    const batch = products.slice(start, start + batchSize);
    const result = await Product.bulkWrite(
      batch.map((product) => ({
        updateOne: {
          filter: { productId: product.productId },
          update: { $set: product },
          upsert: true,
        },
      })),
      { ordered: true },
    );
    inserted += result.upsertedCount;
    modified += result.modifiedCount;
    console.log(`Imported ${Math.min(start + batch.length, products.length)}/${products.length}`);
  }

  const totalProducts = await Product.countDocuments();
  console.log(
    `Product import complete: ${products.length} processed, ${inserted} inserted, ${modified} updated; ${totalProducts} total products in the collection.`,
  );
} catch (error) {
  console.error("Product import failed:", error.message);
  process.exitCode = 1;
} finally {
  await mongoose.disconnect();
}
