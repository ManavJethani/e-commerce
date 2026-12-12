from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.evaluation.evaluation_runner import get_run, list_runs, load_golden_dataset

router = APIRouter(prefix="/api/v1/evaluation", tags=["Evaluation"])


class EvaluationRunRequest(BaseModel):
    dataset_id: str = "ecommerce_golden_v1"
    category: str | None = None
    max_cases: int | None = Field(default=None, ge=1, le=40)
    judge_enabled: bool = False
    retrieval_only: bool = False


@router.get("/datasets")
async def datasets() -> dict:
    path = Path(__file__).resolve().parents[2] / "evaluation" / "datasets" / "ecommerce_golden_v1.jsonl"
    cases = load_golden_dataset("ecommerce_golden_v1")
    categories = sorted({case.category for case in cases})
    return {"datasets": [{"dataset_id": "ecommerce_golden_v1", "name": "E-commerce Golden v1", "path": str(path), "case_count": len(cases), "categories": categories}]}


@router.get("/datasets/{dataset_id}")
async def dataset_detail(dataset_id: str) -> dict:
    try:
        cases = load_golden_dataset(dataset_id)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"dataset_id": dataset_id, "case_count": len(cases), "cases": [case.model_dump() for case in cases]}


@router.post("/runs")
async def start_run(payload: EvaluationRunRequest, request: Request) -> dict:
    runner = getattr(request.app.state, "evaluation_runner", None)
    if runner is None:
        raise HTTPException(status_code=503, detail="Evaluation runner is currently unavailable.")

    if getattr(request.app.state, "evaluation_running", False):
        raise HTTPException(status_code=409, detail="An evaluation run is already in progress.")

    request.app.state.evaluation_running = True
    try:
        run = await runner.run(
            dataset_id=payload.dataset_id,
            category=payload.category,
            max_cases=payload.max_cases,
            judge_enabled=payload.judge_enabled,
            retrieval_only=payload.retrieval_only,
        )
        return run
    finally:
        request.app.state.evaluation_running = False


@router.get("/runs")
async def runs() -> dict:
    return {"runs": list_runs()}


@router.get("/runs/{run_id}")
async def run_detail(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return run


@router.get("/runs/{run_id}/results")
async def run_results(run_id: str) -> dict:
    run = get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Evaluation run not found.")
    return {"run_id": run_id, "results": run.get("results", []), "summary": run.get("summary", {})}
