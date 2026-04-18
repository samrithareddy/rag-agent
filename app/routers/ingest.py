from fastapi import APIRouter, Depends, BackgroundTasks

from app.models.schemas import IngestRequest, IngestResponse
from app.dependencies import get_settings
from ingestion.pipeline import run_ingestion_pipeline

router = APIRouter(prefix="/ingest", tags=["Ingestion"])


@router.post("", response_model=IngestResponse)
async def ingest_documents(
    req: IngestRequest,
    background_tasks: BackgroundTasks,
    settings=Depends(get_settings),
):
    result = await run_ingestion_pipeline(
        source_path=req.source_path,
        namespace=req.namespace,
        doc_type=req.doc_type,
        department=req.department,
        force_reembed=req.force_reembed,
    )
    return IngestResponse(**result)
