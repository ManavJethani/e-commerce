import json

from pymongo.database import Database

from app.ingestion.schemas.document import SourceDocument


class ProductIngestion:
    def __init__(self, database: Database) -> None:
        self.collection = database["products"]

    def load_products(self) -> list[SourceDocument]:
        cursor = self.collection.find({}, {"_id": 0, "embedding": 0, "inventory": 0})
        documents = []
        for product in cursor:
            product_id = str(product["productId"])
            attributes = product.get("attributes") or {}
            content_parts = [
                f"Product: {product.get('name', '')}",
                f"Brand: {product.get('brand', '')}",
                f"Category: {product.get('category', '')}",
                f"Description: {product.get('description', '')}",
                f"Price: {product.get('price', '')} {product.get('currency', 'INR')}",
            ]
            for key, value in sorted(attributes.items()):
                content_parts.append(f"{key}: {json.dumps(value, ensure_ascii=False, sort_keys=True)}")

            documents.append(
                SourceDocument(
                    document_id=f"product-{product_id}",
                    content="\n".join(content_parts),
                    source=f"mongodb:products/{product_id}",
                    source_type="product",
                    metadata={
                        "product_id": product_id,
                        "brand": product.get("brand", ""),
                        "category": product.get("category", ""),
                        "attributes": attributes,
                    },
                )
            )
        return documents
