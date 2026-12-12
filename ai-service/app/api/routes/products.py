import logging

from fastapi import APIRouter, HTTPException, Query, Request

from app.repositories.product_repository import ProductRepository

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/products", tags=["Products"])


@router.get("")
def search_products(request: Request, query: str | None = None, category: str | None = None, brand: str | None = None, limit: int = Query(default=20, ge=1, le=100)):
    try:
        repository = ProductRepository(request.app.state.database)
        products = repository.search(query=query, category=category, brand=brand, limit=limit)
        return {"count": len(products), "products": products}
    except Exception as error:
        logger.exception("Product search failed")
        raise HTTPException(status_code=500, detail="Product search failed") from error
