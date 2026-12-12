import re

from pymongo.database import Database


class ProductRepository:
    def __init__(self, database: Database) -> None:
        self.collection = database["products"]

    def search(self, query: str | None = None, category: str | None = None, brand: str | None = None, limit: int = 20) -> list[dict]:
        filters: dict = {}
        if query:
            safe_query = re.escape(query)
            filters["$or"] = [
                {"name": {"$regex": safe_query, "$options": "i"}},
                {"brand": {"$regex": safe_query, "$options": "i"}},
                {"description": {"$regex": safe_query, "$options": "i"}},
                {"productId": {"$regex": safe_query, "$options": "i"}},
            ]
        if category:
            filters["category"] = category
        if brand:
            filters["brand"] = brand

        cursor = self.collection.find(filters, {"_id": 0, "embedding": 0}).limit(min(max(limit, 1), 100))
        return list(cursor)
