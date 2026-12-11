"""
ChromaDB persistent vector store for project-scoped academic document chunks.
"""

import hashlib
from pathlib import Path
import re

import chromadb
from pydantic import BaseModel

from config.settings import CHROMA_DIR
from document_processing.chunker import DocumentChunk
from document_processing.embeddings import get_embedding_function


class RetrievedChunk(BaseModel):
    """A retrieved chunk with source metadata and semantic similarity score."""

    chunk_id: str
    paper_id: str
    filename: str
    page_number: int
    chunk_index: int
    text: str
    distance: float
    similarity: float


def _project_collection_name(project_name: str) -> str:
    """Build a valid, deterministic ChromaDB collection name (3-63 chars)."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", project_name.strip()).strip("_-").lower()
    digest = hashlib.sha1(project_name.encode("utf-8")).hexdigest()[:8]
    prefix = (slug[:40] or "project").strip("_-")
    name = f"rc_{prefix}_{digest}"
    # Ensure start/end are alphanumeric as required by ChromaDB
    return re.sub(r"^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$", "", name)


class ChromaVectorStore:
    """Manages ChromaDB persistent collections and similarity search per project."""

    def __init__(self, persist_dir: Path = CHROMA_DIR) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._embedding_fn = get_embedding_function()

    def _get_collection(self, project_name: str):
        """Return or create the cosine-similarity collection for a project."""
        return self._client.get_or_create_collection(
            name=_project_collection_name(project_name),
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine", "project_name": project_name},
        )

    def add_chunks(
        self,
        project_name: str,
        chunks: list[DocumentChunk],
        batch_size: int = 64,
    ) -> int:
        """Upsert extracted document chunks and metadata into ChromaDB."""
        if not chunks:
            return 0

        collection = self._get_collection(project_name)
        total_added = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {
                        "paper_id": c.paper_id,
                        "filename": c.filename,
                        "page_number": int(c.page_number),
                        "chunk_index": int(c.chunk_index),
                        "char_count": int(c.char_count),
                        "project_name": project_name,
                    }
                    for c in batch
                ],
            )
            total_added += len(batch)
        return total_added

    def delete_paper(self, project_name: str, paper_id: str) -> None:
        """Delete all stored chunks belonging to a specific paper ID."""
        collection = self._get_collection(project_name)
        if collection.count() == 0:
            return
        collection.delete(where={"paper_id": paper_id})

    def clear_project(self, project_name: str) -> None:
        """Delete all stored chunks in a project's collection."""
        name = _project_collection_name(project_name)
        existing = {c.name for c in self._client.list_collections()}
        if name in existing:
            self._client.delete_collection(name=name)

    def count_chunks(self, project_name: str, paper_id: str | None = None) -> int:
        """Count indexed chunks for a project (optionally filtered by paper_id)."""
        collection = self._get_collection(project_name)
        if paper_id is None:
            return collection.count()
        results = collection.get(where={"paper_id": paper_id}, include=[])
        return len(results.get("ids", []))

    def query(
        self,
        project_name: str,
        query_text: str,
        top_k: int = 5,
        filenames: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run semantic similarity search and return top-k chunks with metadata."""
        clean_query = query_text.strip()
        if not clean_query:
            return []

        collection = self._get_collection(project_name)
        total_available = collection.count()
        if total_available == 0:
            return []

        where_filter = None
        if filenames:
            if len(filenames) == 1:
                where_filter = {"filename": filenames[0]}
            else:
                where_filter = {"filename": {"$in": filenames}}

        n_results = min(max(1, top_k), total_available)
        raw = collection.query(
            query_texts=[clean_query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            distance = float(dist)
            similarity = max(0.0, round(1.0 - distance, 4))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(cid),
                    paper_id=str(meta.get("paper_id", "")),
                    filename=str(meta.get("filename", "Unknown")),
                    page_number=int(meta.get("page_number", 0)),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc),
                    distance=round(distance, 4),
                    similarity=similarity,
                )
            )
        return retrieved

    def list_indexed_filenames(self, project_name: str) -> list[str]:
        """Return sorted unique filenames currently indexed in a project's collection."""
        collection = self._get_collection(project_name)
        if collection.count() == 0:
            return []
        raw = collection.get(include=["metadatas"])
        names = {
            str(meta.get("filename", ""))
            for meta in (raw.get("metadatas") or [])
            if meta and meta.get("filename")
        }
        return sorted(names)

    def get_representative_chunks(
        self,
        project_name: str,
        filenames: list[str] | None = None,
        per_paper_limit: int = 4,
    ) -> list[RetrievedChunk]:
        """Fetch evenly sampled chunks across each selected/indexed paper."""
        collection = self._get_collection(project_name)
        if collection.count() == 0:
            return []

        target_files = filenames or self.list_indexed_filenames(project_name)
        sampled: list[RetrievedChunk] = []

        for fname in target_files:
            raw = collection.get(
                where={"filename": fname},
                include=["documents", "metadatas"],
            )
            ids = raw.get("ids") or []
            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []

            items = sorted(
                zip(ids, docs, metas),
                key=lambda row: (
                    int((row[2] or {}).get("page_number", 0)),
                    int((row[2] or {}).get("chunk_index", 0)),
                ),
            )
            for cid, doc, meta in items[: max(1, per_paper_limit)]:
                sampled.append(
                    RetrievedChunk(
                        chunk_id=str(cid),
                        paper_id=str((meta or {}).get("paper_id", "")),
                        filename=str((meta or {}).get("filename", fname)),
                        page_number=int((meta or {}).get("page_number", 0)),
                        chunk_index=int((meta or {}).get("chunk_index", 0)),
                        text=str(doc),
                        distance=0.0,
                        similarity=1.0,
                    )
                )
        return sampled
