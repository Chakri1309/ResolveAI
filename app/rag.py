import re
import time
import uuid
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.config import Settings
from app.db import Database, now_iso
from app.llm import (
    ENTITY_TOKENS,
    build_engine,
    content_tokens,
    finalize_generated,
    format_context,
    get_embeddings,
    intent_source_bonus,
    tokenize,
)
from app.prompts import PROMPTS, REFUSAL_TEXT
from app.schemas import AnswerResponse, Citation, RetrievedContext

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
COLLECTION_NAME = "resolveai_docs"


def page_has_boilerplate(line: str, filename: str) -> bool:
    lowered = line.strip().lower()
    if not lowered:
        return True
    if re.fullmatch(r"page \d+", lowered):
        return True
    if lowered.startswith("haven home") and "customer support knowledge base" in lowered:
        return True
    if lowered == filename.lower():
        return True
    if lowered.startswith("fictional sample documents for the resolveai demo"):
        return True
    return False


def parse_pdf(data: bytes, filename: str) -> list[tuple[int, str]]:
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as exc:
        raise ValueError("The PDF file could not be read") from exc
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        kept = [line for line in lines if not page_has_boilerplate(line, filename)]
        text = "\n".join(kept).strip()
        if text:
            pages.append((number, text))
    return pages


def parse_document(data: bytes, filename: str) -> list[tuple[int, str]]:
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        return parse_pdf(data, filename)
    if extension in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ValueError("Text files must be UTF-8 encoded") from exc
        text = text.strip()
        return [(1, text)] if text else []
    raise ValueError("Only PDF, TXT and Markdown files are supported")


def derive_title(pages: list[tuple[int, str]], filename: str, provided: str | None) -> str:
    if provided and provided.strip():
        return provided.strip()[:120]
    if pages:
        for line in pages[0][1].splitlines():
            clean = line.strip().lstrip("#").strip()
            if clean:
                return clean[:120]
    return Path(filename).stem.replace("_", " ").replace("-", " ").title()[:120]


def safe_filename(filename: str) -> str:
    name = Path(filename or "").name.strip()
    if not name:
        raise ValueError("A file name is required")
    extension = Path(name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF, TXT and Markdown files are supported")
    return name[:180]


def split_faq_text(text: str, max_chars: int) -> list[str] | None:
    lines = text.splitlines()
    first_question = next((index for index, line in enumerate(lines) if line.strip().startswith("Q:")), None)
    if first_question is None:
        return None
    units: list[str] = []
    current_lines: list[str] = []
    for line in lines[first_question:]:
        if line.strip().startswith("Q:") and current_lines:
            units.append("\n".join(current_lines).strip())
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_lines:
        units.append("\n".join(current_lines).strip())
    units = [unit for unit in units if unit]
    if not units:
        return None
    if any(len(unit) > max_chars for unit in units):
        return None
    return units


@dataclass
class RAGResult:
    answer: str
    refused: bool
    citations: list[Citation] = field(default_factory=list)
    contexts: list[RetrievedContext] = field(default_factory=list)
    provider: str = "offline"
    prompt_version: str = "v2"
    latency_ms: int = 0
    fallback_used: bool = False

    def to_response(self) -> AnswerResponse:
        return AnswerResponse(
            answer=self.answer,
            refused=self.refused,
            citations=self.citations,
            provider=self.provider,
            prompt_version=self.prompt_version,
            latency_ms=self.latency_ms,
            fallback_used=self.fallback_used,
        )


class RAGService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.sqlite_path)
        self.db.init()
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings = get_embeddings(settings.embedding_model)
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=str(settings.chroma_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        self.engine = build_engine(settings)

    @property
    def provider(self) -> str:
        return self.engine.provider

    def list_documents(self) -> list[dict[str, Any]]:
        return self.db.list_documents()

    def _delete_vector_document(self, doc_id: str) -> None:
        existing = self.vectorstore.get(where={"doc_id": doc_id})
        ids = existing.get("ids") or []
        if ids:
            self.vectorstore.delete(ids=ids)

    def delete_document(self, doc_id: str) -> bool:
        document = self.db.get_document(doc_id)
        if document is None:
            return False
        self._delete_vector_document(doc_id)
        self.db.delete_document(doc_id)
        return True

    def ingest(self, filename: str, data: bytes, title: str | None = None) -> dict[str, Any]:
        filename = safe_filename(filename)
        if not data:
            raise ValueError("The uploaded file is empty")
        max_bytes = self.settings.max_upload_mb * 1024 * 1024
        if len(data) > max_bytes:
            raise ValueError(f"File exceeds the {self.settings.max_upload_mb} MB upload limit")
        pages = parse_document(data, filename)
        if not pages:
            raise ValueError("No readable text was found in the file")
        resolved_title = derive_title(pages, filename, title)

        chunks: list[Document] = []
        for page_number, page_text in pages:
            metadata = {"source": filename, "page": page_number, "title": resolved_title}
            faq_parts = split_faq_text(page_text, self.settings.chunk_size)
            if faq_parts:
                for part in faq_parts:
                    chunks.append(Document(page_content=part, metadata=dict(metadata)))
            else:
                base_document = Document(page_content=page_text, metadata=metadata)
                chunks.extend(self.splitter.split_documents([base_document]))
        chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
        if not chunks:
            raise ValueError("The document could not be split into chunks")

        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        existing = self.db.find_document_by_filename(filename)
        if existing is not None:
            self.delete_document(existing["id"])

        ids = []
        for index, chunk in enumerate(chunks):
            chunk.metadata.update({"doc_id": doc_id, "chunk_index": index})
            ids.append(f"{doc_id}-{index:04d}")

        self.vectorstore.add_documents(chunks, ids=ids)
        document = {
            "id": doc_id,
            "filename": filename,
            "title": resolved_title,
            "file_type": Path(filename).suffix.lower().lstrip("."),
            "pages": len(pages),
            "chunks": len(chunks),
            "size_bytes": len(data),
            "uploaded_at": now_iso(),
        }
        self.db.save_document(document)
        return document

    def document_count(self) -> int:
        return len(self.db.list_documents())

    def vector_count(self) -> int:
        return int(self.vectorstore._collection.count())

    def seed_if_empty(self) -> list[dict[str, Any]]:
        if not self.settings.seed_documents or self.document_count() > 0:
            return []
        directory = Path(self.settings.documents_dir)
        if not directory.exists():
            return []
        ingested = []
        files = sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)
        for path in files:
            ingested.append(self.ingest(path.name, path.read_bytes()))
        return ingested

    def retrieve(
        self,
        question: str,
        k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedContext]:
        total = self.vector_count()
        if total == 0:
            return []
        limit = k or self.settings.retrieval_k
        limit = max(1, min(limit, total))
        threshold = self.settings.min_relevance if min_score is None else min_score
        pool_size = min(total, max(limit * 2, 10))

        vector_rows = self.vectorstore.similarity_search_with_score(question, k=pool_size)
        collection = self.vectorstore._collection.get(include=["documents", "metadatas"])
        records: dict[tuple[str, int], dict[str, Any]] = {}
        for text, metadata in zip(collection.get("documents") or [], collection.get("metadatas") or []):
            metadata = metadata or {}
            key = (str(metadata.get("doc_id", "")), int(metadata.get("chunk_index", 0)))
            records[key] = {"text": text or "", "metadata": metadata}

        query_tokens = content_tokens(question)
        weights = {token: (0.25 if token in ENTITY_TOKENS else 1.0) for token in query_tokens}
        total_weight = sum(weights.values()) or 1.0
        lexical_scores: dict[tuple[str, int], float] = {}
        for key, record in records.items():
            chunk_tokens = set(tokenize(record["text"]))
            earned = sum(weight for token, weight in weights.items() if token in chunk_tokens)
            lexical_scores[key] = earned / total_weight

        merged: dict[tuple[str, int], dict[str, Any]] = {}
        for document, distance in vector_rows:
            metadata = document.metadata or {}
            key = (str(metadata.get("doc_id", "")), int(metadata.get("chunk_index", 0)))
            vector_score = max(0.0, min(1.0, 1.0 - float(distance)))
            merged[key] = {
                "document": document,
                "vector_score": vector_score,
                "lexical_score": lexical_scores.get(key, 0.0),
            }
        for key, lexical_score in sorted(lexical_scores.items(), key=lambda item: -item[1]):
            if key in merged or lexical_score < 0.34:
                continue
            record = records.get(key)
            if record is None:
                continue
            merged[key] = {
                "document": Document(page_content=record["text"], metadata=record["metadata"]),
                "vector_score": None,
                "lexical_score": lexical_score,
            }

        intent_tokens = [token for token in query_tokens if token not in ENTITY_TOKENS]
        intent_weights = {token: 1.0 for token in intent_tokens}
        intent_total = sum(intent_weights.values()) or 1.0

        eligible: list[dict[str, Any]] = []
        for key, item in merged.items():
            if item["vector_score"] is None:
                score = 0.55 * item["lexical_score"]
            else:
                score = 0.6 * item["vector_score"] + 0.4 * item["lexical_score"]
            if score < threshold:
                continue
            document = item["document"]
            chunk_tokens = set(tokenize(document.page_content))
            intent_lexical = sum(weight for token, weight in intent_weights.items() if token in chunk_tokens) / intent_total
            eligible.append(
                {
                    "key": key,
                    "score": score,
                    "lexical_score": item["lexical_score"],
                    "intent_lexical": intent_lexical,
                    "document": document,
                    "source_bonus": intent_source_bonus(question, str(document.metadata.get("source", ""))),
                }
            )

        eligible.sort(key=lambda item: -item["score"])
        selected = eligible[:limit]
        selected_keys = {item["key"] for item in selected}
        anchors = sorted(
            (item for item in eligible if item["source_bonus"] > 0 and item["key"] not in selected_keys),
            key=lambda item: (-item["intent_lexical"], -item["source_bonus"], -item["lexical_score"], -item["score"]),
        )
        for anchor in anchors[:2]:
            replace_index = next(
                (
                    index
                    for index in range(len(selected) - 1, -1, -1)
                    if selected[index]["source_bonus"] < 0
                    or (selected[index]["source_bonus"] <= 0 and selected[index]["lexical_score"] < 0.67)
                ),
                None,
            )
            if replace_index is None:
                break
            selected[replace_index] = anchor
            selected_keys.add(anchor["key"])
        selected.sort(key=lambda item: -item["score"])

        contexts = []
        for index, item in enumerate(selected[:limit], start=1):
            document = item["document"]
            metadata = document.metadata
            contexts.append(
                RetrievedContext(
                    index=index,
                    source=str(metadata.get("source", "unknown")),
                    page=int(metadata.get("page", 1)),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=float(item["score"]),
                    text=document.page_content,
                    doc_id=str(metadata.get("doc_id", "")),
                )
            )
        return contexts

    def answer(
        self,
        question: str,
        prompt_version: str | None = None,
        contexts: list[RetrievedContext] | None = None,
    ) -> RAGResult:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty")
        version = prompt_version or self.settings.prompt_version
        if version not in PROMPTS:
            raise ValueError(f"Unknown prompt version: {version}")
        started = time.perf_counter()
        if contexts is None:
            contexts = self.retrieve(question)
        if not contexts:
            elapsed = int((time.perf_counter() - started) * 1000)
            return RAGResult(
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                contexts=[],
                provider=self.provider,
                prompt_version=version,
                latency_ms=elapsed,
            )
        raw = self.engine.generate(question, contexts, version)
        final = finalize_generated(question, raw, contexts)
        elapsed = int((time.perf_counter() - started) * 1000)
        return RAGResult(
            answer=final.answer,
            refused=final.refused,
            citations=[] if final.refused else final.citations,
            contexts=contexts,
            provider=self.provider,
            prompt_version=version,
            latency_ms=elapsed,
            fallback_used=final.fallback_used,
        )

    def context_text(self, contexts: list[RetrievedContext]) -> str:
        return format_context(contexts)
