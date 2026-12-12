from app.core.database import mongodb
from app.ingestion.pipeline import IngestionPipeline


def main() -> None:
    try:
        mongodb.connect()
        pipeline = IngestionPipeline(chunk_size=2000, chunk_overlap=200)
        result = pipeline.run(mongodb.get_database())
        print("Ingestion completed successfully")
        print(result)
    finally:
        mongodb.close()


if __name__ == "__main__":
    main()
