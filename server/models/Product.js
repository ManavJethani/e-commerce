import mongoose from "mongoose";

const { Schema } = mongoose;

const ProductSchema = new Schema(
  {
    productId: { type: String, required: true, unique: true, index: true, trim: true },
    name: { type: String, required: true, trim: true },
    brand: { type: String, required: true, trim: true },
    category: { type: String, required: true, trim: true, index: true },
    description: { type: String, required: true, trim: true },
    price: { type: Number, required: true, min: 0 },
    attributes: { type: Schema.Types.Mixed, default: {} },
    embedding: { type: [Number], default: undefined, select: false },
    inventory: {
      available: { type: Boolean, required: true, default: true },
      quantity: { type: Number, required: true, min: 0, default: 0 },
    },
  },
  { timestamps: true, collection: "products" },
);

export const Product = mongoose.models.Product || mongoose.model("Product", ProductSchema);
