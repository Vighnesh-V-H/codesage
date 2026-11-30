from pathlib import Path

from celery_app import celery_app

from src.core.config import config
from src.utils.repo import get_repo_id
from src.services.vectore_store import VectorStore
from src.qdrant.qdrant import QdrantService
from src.embed.embedder import EmbeddingService
from src.chunking.hash_chunk import dedup_stream
from src.chunking.chunker import ASTChunker
from src.services.language_detector import detect_language
from src.services.file_walker import walk_repository
from src.services.clone_repo import RepoCloneService

from qdrant_client import QdrantClient
from openai import OpenAI


def _build_services():
    """Lazily build service objects for the worker process."""
    openai_client = OpenAI(
        api_key=config.EMBEDDING_API_KEY,
        base_url=config.AI_API_BASE_URL,
        timeout=30.0,
    )
    qdrant_client = QdrantClient(url=config.QDRANT_URL)
    embedding_service = EmbeddingService(client=openai_client)
    qdrant_service = QdrantService(client=qdrant_client)
    vector_store = VectorStore(
        embedding_service=embedding_service,
        qdrant_service=qdrant_service,
    )
    chunker = ASTChunker()
    return vector_store, chunker


_services = None


def _get_services():
    global _services
    if _services is None:
        _services = _build_services()
    return _services


@celery_app.task(bind=True)
def embed_repo_task(self, repo_url: str):
    """Clone and index a repository, storing vectors under its canonical URL ID."""
    vector_store, chunker = _get_services()

    repo_path = RepoCloneService().clone(repo_url).resolve()
    if not repo_path.is_dir():
        raise ValueError(f"Cloned repository path is not a directory: {repo_path}")
    repo_id = get_repo_id(repo_url)

    def iter_chunks():
        for file_path in walk_repository(repo_path):
            lang = detect_language(file_path)

            if lang.value == "unknown":
                continue
            try:
                source = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            relative_path = file_path.relative_to(repo_path).as_posix()
            yield from chunker.chunk_file(source, lang.value, relative_path)

    chunks_embedded = vector_store.store_embeddings(
        collection_name=repo_id,
        chunks=dedup_stream(iter_chunks()),
        model=config.EMBEDDING_MODEL,
    )

    if not chunks_embedded:
        return {
            "repo_id": repo_id,
            "chunks_embedded": 0,
            "message": "No embeddable code chunks found.",
        }

    return {
        "repo_id": repo_id,
        "chunks_embedded": chunks_embedded,
        "message": f"Embedded {chunks_embedded} chunks into collection '{repo_id}'.",
    }
