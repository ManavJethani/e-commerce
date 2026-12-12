import certifi
from pymongo import MongoClient
from pymongo.database import Database

from app.core.config import settings


class MongoDB:
    def __init__(self) -> None:
        self.client: MongoClient | None = None
        self.database: Database | None = None

    def connect(self) -> None:
        connection_options = {"serverSelectionTimeoutMS": 5000}
        if settings.mongodb_uri.startswith("mongodb+srv://"):
            connection_options["tlsCAFile"] = certifi.where()

        self.client = MongoClient(settings.mongodb_uri, **connection_options)
        self.client.admin.command("ping")
        self.database = self.client.get_default_database(default=settings.mongodb_database)

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
        self.client = None
        self.database = None

    def get_database(self) -> Database:
        if self.database is None:
            raise RuntimeError("MongoDB is not connected")
        return self.database


mongodb = MongoDB()
