from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.routes.retrieval import router
import app.main as main_module
from app.main import initialize_retrieval


def create_test_app(service=None):
    app = FastAPI()
    app.include_router(router)
    app.state.retrieval_service = service
    return app


class FakeService:
    async def retrieve(self, query, top_k):
        return [{
            "id": "policy-1",
            "document": "Return policy",
            "metadata": {"source_type": "policy"},
            "rrf_score": 0.03,
            "reranker_score": 1.2,
            "retrieval_sources": ["semantic", "bm25"],
            "source_ranks": {"semantic": 1, "bm25": 2},
            "final_rank": 1,
        }]


def test_retrieve_successfully_maps_actual_retrieval_fields():
    client = TestClient(create_test_app(FakeService()))
    response = client.post("/api/v1/retrieve", json={"query": "return policy", "top_k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["total_results"] == 1
    assert body["results"][0]["document_id"] == "policy-1"
    assert body["results"][0]["retrieval_sources"] == ["semantic", "bm25"]


def test_retrieve_validates_empty_query_and_invalid_top_k():
    client = TestClient(create_test_app(FakeService()))
    assert client.post("/api/v1/retrieve", json={"query": ""}).status_code == 422
    assert client.post("/api/v1/retrieve", json={"query": "test", "top_k": 21}).status_code == 422


def test_retrieve_returns_503_when_service_unavailable():
    client = TestClient(create_test_app())
    response = client.post("/api/v1/retrieve", json={"query": "return policy"})
    assert response.status_code == 503


def test_retrieval_initialization_failure_leaves_service_disabled(monkeypatch):
    class FailingChroma:
        def connect(self):
            raise RuntimeError("Chroma unavailable")

    test_app = FastAPI()
    monkeypatch.setattr("app.main.ChromaClient", FailingChroma)
    assert initialize_retrieval(test_app) is None
    assert test_app.state.retrieval_service is None


def test_retrieval_initialization_failure_keeps_health_and_chat_available(monkeypatch):
    class FailingChroma:
        def connect(self):
            raise RuntimeError("Chroma unavailable")

        def close(self):
            pass

    class FakeChatService:
        async def generate_response(self, messages, retrieval_context="", retrieval_status="not_requested"):
            return "Still available"

    monkeypatch.setattr(main_module.mongodb, "connect", lambda: None)
    monkeypatch.setattr(main_module.mongodb, "get_database", lambda: object())
    monkeypatch.setattr(main_module.mongodb, "close", lambda: None)
    monkeypatch.setattr(main_module, "ChromaClient", FailingChroma)
    monkeypatch.setattr(main_module, "chat_service", FakeChatService())

    with TestClient(main_module.app) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/api/v1/chat", json={"messages": [{"role": "user", "content": "Hello"}]})
        assert response.status_code == 200
        assert response.json() == {"message": "Still available", "model": main_module.settings.openai_model}
