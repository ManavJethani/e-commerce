from app.ingestion.chunkers.recursive_chunker import RecursiveChunker
from app.ingestion.cleaners.text_cleaner import TextCleaner
from app.ingestion.loaders.json_loader import JSONLoader
from app.ingestion.loaders.markdown_loader import MarkdownLoader
from app.ingestion.product_ingestion import ProductIngestion
from app.ingestion.schemas.document import SourceDocument


def test_text_cleaner_preserves_headings_and_normalizes_whitespace():
    text = "# Heading\r\nHello    world\n\n\n\nPython"
    assert TextCleaner.clean(text) == "# Heading\nHello world\n\nPython"


def test_loaders_read_sample_knowledge_documents():
    policy = MarkdownLoader().load("datasets/policies/returns.md")
    faqs = JSONLoader().load("datasets/faqs/ecommerce_faq.json")
    assert policy.source_type == "policy"
    assert len(faqs) == 2
    assert all(document.source_type == "faq" for document in faqs)


def test_recursive_chunker_respects_size_overlap_and_deterministic_ids():
    document = SourceDocument(
        document_id="test-document",
        content=("This is a test sentence. " * 100),
        source="test.md",
        source_type="policy",
    )
    chunks = RecursiveChunker(chunk_size=200, chunk_overlap=30).chunk(document)
    assert len(chunks) > 1
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert [chunk.chunk_id for chunk in chunks] == [f"test-document-chunk-{i:04d}" for i in range(len(chunks))]
    assert all(len(chunk.content) <= 200 for chunk in chunks)
    assert chunks[0].content[-30:] in chunks[1].content


def test_product_ingestion_excludes_inventory_and_embedding():
    class Collection:
        def find(self, filters, projection):
            assert filters == {}
            assert projection == {"_id": 0, "embedding": 0, "inventory": 0}
            return [{
                "productId": "PROD001",
                "name": "Example phone",
                "brand": "Example",
                "category": "Electronics",
                "description": "A test product.",
                "price": 99,
                "attributes": {"color": "blue"},
                "inventory": {"available": True, "quantity": 42},
                "embedding": [0.1, 0.2],
            }]

    class Database:
        def __getitem__(self, name):
            assert name == "products"
            return Collection()

    document = ProductIngestion(Database()).load_products()[0]
    assert document.document_id == "product-PROD001"
    assert "color: \"blue\"" in document.content
    assert "inventory" not in document.content.lower()
    assert "embedding" not in document.content.lower()
    assert "inventory" not in document.metadata
    assert "embedding" not in document.metadata
