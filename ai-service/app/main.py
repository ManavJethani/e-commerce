import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from openai import OpenAIError

from app.api.routes.products import router as products_router
from app.api.routes.retrieval import router as retrieval_router
from app.api.routes.visualization import router as visualization_router
from app.evaluation.evaluation_api import router as evaluation_router
from app.core.config import PROJECT_ROOT, settings
from app.core.database import mongodb
from app.embeddings.embedding_service import EmbeddingService
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.cross_encoder_reranker import CrossEncoderReranker
from app.retrieval.hybrid_retriever import HybridRetriever
from app.mcp.mcp_client import MCPClient
from app.schemas.chat import ChatMessage, ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.services.rag_context import RetrievalContext, build_retrieval_context, build_retrieval_query
from app.services.retrieval_service import RetrievalService
from app.services.order_tool_service import MissingOrderToolsError, OrderToolService
from app.vectorstore.chroma_client import ChromaClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def initialize_retrieval(app: FastAPI) -> ChromaClient | None:
    """Create shared retrieval resources once per FastAPI process."""
    chroma = None
    app.state.retrieval_service = None
    app.state.embedding_visualization_service = None
    try:
        chroma = ChromaClient()
        collection = chroma.connect()
        bm25 = BM25Retriever(collection)
        bm25.build_index()
        embedding_service = EmbeddingService()
        hybrid_retriever = HybridRetriever(collection, bm25, embedding_service)
        reranker = CrossEncoderReranker()
        app.state.retrieval_service = RetrievalService(hybrid_retriever, reranker)
        from app.services.embedding_visualization_service import EmbeddingVisualizationService
        app.state.embedding_visualization_service = EmbeddingVisualizationService(collection)
        logger.info("Retrieval service initialized with %s indexed documents", collection.count())
        return chroma
    except Exception:
        logger.exception("Retrieval initialization failed; retrieval endpoint disabled")
        if chroma is not None:
            try:
                chroma.close()
            except Exception:
                logger.exception("Failed to close partially initialized Chroma client")
        return None


async def prepare_retrieval_context(messages) -> RetrievalContext:
    query = build_retrieval_query(messages)
    if not query:
        return RetrievalContext(query="", content="", status="not_requested")

    service = getattr(app.state, "retrieval_service", None)
    if service is None:
        return RetrievalContext(query=query, content="", status="unavailable")

    try:
        results = await service.retrieve(query, top_k=5)
    except Exception:
        logger.exception("Chat retrieval failed")
        return RetrievalContext(query=query, content="", status="failed")

    if not results:
        return RetrievalContext(query=query, content="", status="empty")
    context = build_retrieval_context(results)
    return RetrievalContext(query=query, content=context, status="success" if context else "empty")


async def initialize_mcp(app: FastAPI) -> MCPClient | None:
    """Start one persistent stdio session to the local Node order MCP server."""
    app.state.mcp_client = None
    app.state.order_tool_service = None
    app.state.mcp_tools = []
    try:
        server_path = Path(settings.mcp_order_server_path)
        if not server_path.is_absolute():
            server_path = PROJECT_ROOT / server_path
        client = MCPClient(settings.mcp_order_command, [str(server_path)])
        tools = await client.connect()
        order_service = OrderToolService(client)
        app.state.mcp_client = client
        app.state.order_tool_service = order_service
        app.state.mcp_tools = sorted(name for name in tools if name in OrderToolService.REQUIRED_TOOLS)
        logger.info("MCP order service initialized with tools: %s", app.state.mcp_tools)
        return client
    except MissingOrderToolsError:
        logger.exception("MCP server is missing required read-only order tools; MCP disabled")
        if "client" in locals():
            await client.close()
        return None
    except Exception:
        logger.exception("MCP initialization failed; MCP disabled")
        if "client" in locals():
            await client.close()
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    mongodb.connect()
    app.state.database = mongodb.get_database()
    chroma = initialize_retrieval(app)
    mcp_client = await initialize_mcp(app)
    try:
        yield
    finally:
        if mcp_client is not None:
            await mcp_client.close()
        app.state.mcp_client = None
        app.state.order_tool_service = None
        app.state.mcp_tools = []
        if chroma is not None:
            chroma.close()
        app.state.retrieval_service = None
        app.state.embedding_visualization_service = None
        mongodb.close()


app = FastAPI(
    title="E-commerce AI Service",
    description="AI backend for the e-commerce assistant",
    version="1.0.0",
    lifespan=lifespan,
)
app.include_router(products_router)
app.include_router(retrieval_router)
app.include_router(visualization_router)
app.include_router(evaluation_router)

chat_service = (
    ChatService(settings.openai_api_key, settings.openai_model)
    if settings.openai_api_key
    else None
)

app.state.evaluation_running = False


async def evaluation_chat_callable(messages, case=None, order_tool_service=None, tool_trace=None):
    if chat_service is None:
        raise RuntimeError("OpenAI chat service is not configured")
    chat_messages = [
        ChatMessage(role=message["role"] if isinstance(message, dict) else message.role,
                    content=message["content"] if isinstance(message, dict) else message.content)
        for message in messages
    ]
    retrieval = await prepare_retrieval_context(chat_messages)
    return await chat_service.generate_response(
        chat_messages,
        retrieval_context=retrieval.content,
        retrieval_status=retrieval.status,
        order_tool_service=order_tool_service,
        tool_trace=tool_trace,
    )


async def evaluation_retrieval_callable(query, top_k=5):
    service = getattr(app.state, "retrieval_service", None)
    if service is None:
        return []
    return await service.retrieve(query, top_k=top_k)


from app.evaluation.evaluation_runner import EvaluationRunner
from app.evaluation.llm_judge import LLMJudge

app.state.evaluation_runner = EvaluationRunner(
    chat_callable=evaluation_chat_callable,
    retrieval_callable=evaluation_retrieval_callable,
    order_tool_service=None,
    judge=LLMJudge(settings.openai_api_key, settings.openai_model) if settings.openai_api_key else None,
    model=settings.openai_model,
)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "ecommerce-ai-service",
        "mcp": {
            "available": getattr(app.state, "order_tool_service", None) is not None,
            "read_only_tools": getattr(app.state, "mcp_tools", []),
        },
    }


@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, http_request: Request):
    if chat_service is None:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY is not configured.")

    try:
        retrieval = await prepare_retrieval_context(request.messages)
        order_tool_service = getattr(app.state, "order_tool_service", None)
        try:
            message = await chat_service.generate_response(
                request.messages,
                retrieval_context=retrieval.content,
                retrieval_status=retrieval.status,
                order_tool_service=order_tool_service,
            )
        except TypeError as error:
            if "order_tool_service" not in str(error):
                raise
            message = await chat_service.generate_response(
                request.messages,
                retrieval_context=retrieval.content,
                retrieval_status=retrieval.status,
            )
        return ChatResponse(message=message, model=settings.openai_model)
    except OpenAIError as error:
        logger.exception("Chat generation failed")
        raise HTTPException(status_code=502, detail="OpenAI request failed.") from error
