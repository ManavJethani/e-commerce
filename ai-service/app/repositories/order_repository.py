from bson import ObjectId
from pymongo.database import Database


class OrderRepository:
    def __init__(self, database: Database) -> None:
        self.collection = database["orders"]

    def get_customer_orders(self, customer_id: str, limit: int = 20) -> list[dict]:
        if not ObjectId.is_valid(customer_id):
            raise ValueError("Invalid customer ID")

        cursor = self.collection.find({"customerId": ObjectId(customer_id)}).sort("createdAt", -1).limit(min(max(limit, 1), 100))
        orders = []
        for order in cursor:
            order["_id"] = str(order["_id"])
            order["customerId"] = str(order["customerId"])
            for item in order.get("items", []):
                item["productId"] = str(item["productId"])
            orders.append(order)
        return orders
