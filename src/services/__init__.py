"""Service layer — orchestrates repositories, embedders, and external clients.

Services are the business-logic boundary called by HTTP/CLI handlers. They
own multi-step workflows so the entry points stay thin.
"""

from src.services.embedding_service import EmbeddingService
from src.services.ingest_service import IngestService
from src.services.llm_judge_factory import create_llm_judge
from src.services.reconcile_service import ReconcileService

__all__ = [
    "EmbeddingService",
    "IngestService",
    "ReconcileService",
    "create_llm_judge",
]
