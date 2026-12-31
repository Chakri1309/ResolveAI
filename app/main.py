import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import AgentService
from app.config import Settings, get_settings
from app.rag import RAGService
from app.schemas import (
    AgentResponse,
    AnswerResponse,
    ApprovalRequest,
    AskRequest,
    ChatRequest,
    DocumentInfo,
    DraftCreate,
    DraftTicket,
    Order,
    RejectRequest,
    Ticket,
)

logger = logging.getLogger("resolveai")


def normalize_draft(row: dict[str, Any]) -> DraftTicket:
    return DraftTicket(
        id=row["id"],
        subject=row["subject"],
        description=row["description"],
        order_id=row.get("order_id"),
        priority=row["priority"],
        customer_email=row.get("customer_email"),
        status=row["status"],
        created_at=row["created_at"],
        reviewed_at=row.get("reviewed_at"),
        reviewed_by=row.get("reviewed_by"),
        rejection_reason=row.get("rejection_reason"),
        ticket_id=row.get("ticket_id"),
    )


def normalize_ticket(row: dict[str, Any]) -> Ticket:
    return Ticket(
        id=row["id"],
        draft_id=row["draft_id"],
        subject=row["subject"],
        description=row["description"],
        order_id=row.get("order_id"),
        priority=row["priority"],
        customer_email=row.get("customer_email"),
        status=row["status"],
        created_at=row["created_at"],
        approved_by=row["approved_by"],
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        rag = RAGService(resolved_settings)
        rag.seed_if_empty()
        agent = AgentService(resolved_settings, rag)
        orders: dict[str, dict[str, Any]] = {}
        orders_path = Path(resolved_settings.orders_path)
        if orders_path.exists():
            for item in json.loads(orders_path.read_text(encoding="utf-8")):
                orders[item["order_id"].upper()] = item
        app.state.rag = rag
        app.state.agent = agent
        app.state.orders = orders
        yield

    app = FastAPI(
        title="ResolveAI",
        description="RAG-powered customer support agent for Haven Home with cited answers and human-approved tickets.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    ui_dir = Path(__file__).resolve().parent.parent / "ui"
    if ui_dir.exists():
        app.mount("/ui", StaticFiles(directory=str(ui_dir)), name="ui")

    def services() -> tuple[RAGService, AgentService]:
        return app.state.rag, app.state.agent

    @app.get("/")
    def root():
        index_path = ui_dir / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return {
            "name": "ResolveAI",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health")
    def health():
        rag, agent = services()
        return {
            "status": "ok",
            "provider": agent.provider,
            "embedding_model": resolved_settings.embedding_model,
            "gemini_model": resolved_settings.gemini_model if agent.provider == "gemini" else None,
            "prompt_version": resolved_settings.prompt_version,
            "documents": rag.document_count(),
            "chunks": rag.vector_count(),
        }

    @app.get("/api/documents", response_model=list[DocumentInfo])
    def list_documents():
        rag, _ = services()
        return rag.list_documents()

    @app.post("/api/documents/upload", response_model=DocumentInfo, status_code=201)
    def upload_document(file: UploadFile = File(...), title: str | None = Form(None)):
        rag, _ = services()
        data = file.file.read()
        try:
            return rag.ingest(file.filename or "", data, title=title)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str):
        rag, _ = services()
        if not rag.delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": True, "id": doc_id}

    @app.post("/api/ask", response_model=AnswerResponse)
    def ask(payload: AskRequest):
        rag, _ = services()
        try:
            return rag.answer(payload.question, payload.prompt_version).to_response()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("RAG request failed")
            raise HTTPException(
                status_code=502,
                detail="The answer provider failed. Check the LLM configuration or try again.",
            ) from exc

    @app.post("/api/chat", response_model=AgentResponse)
    def chat(payload: ChatRequest):
        _, agent = services()
        try:
            return agent.chat(payload.question, payload.prompt_version)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Agent request failed")
            raise HTTPException(
                status_code=502,
                detail="The agent provider failed. Check the LLM configuration or try again.",
            ) from exc

    @app.get("/api/orders/{order_id}", response_model=Order)
    def get_order(order_id: str):
        normalized = order_id.strip().upper()
        order = app.state.orders.get(normalized)
        if order is None:
            raise HTTPException(status_code=404, detail=f"Order {normalized} was not found")
        return order

    @app.post("/api/tickets/drafts", response_model=DraftTicket, status_code=201)
    def create_draft(payload: DraftCreate):
        rag, _ = services()
        draft_id = f"DRF-{uuid.uuid4().hex[:8].upper()}"
        data = payload.model_dump()
        if data.get("order_id"):
            data["order_id"] = data["order_id"].strip().upper()
        row = rag.db.create_draft(draft_id, data)
        return normalize_draft(row)

    @app.get("/api/tickets/drafts", response_model=list[DraftTicket])
    def list_drafts():
        rag, _ = services()
        return [normalize_draft(row) for row in rag.db.list_drafts()]

    @app.get("/api/tickets/drafts/{draft_id}", response_model=DraftTicket)
    def get_draft(draft_id: str):
        rag, _ = services()
        row = rag.db.get_draft(draft_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Draft not found")
        return normalize_draft(row)

    @app.post("/api/tickets/drafts/{draft_id}/approve", response_model=Ticket)
    def approve_draft(draft_id: str, payload: ApprovalRequest):
        rag, _ = services()
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        try:
            result = rag.db.approve_draft(draft_id, payload.reviewer.strip(), ticket_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(status_code=404, detail="Draft not found")
        return normalize_ticket(result["ticket"])

    @app.post("/api/tickets/drafts/{draft_id}/reject", response_model=DraftTicket)
    def reject_draft(draft_id: str, payload: RejectRequest):
        rag, _ = services()
        try:
            row = rag.db.reject_draft(draft_id, payload.reviewer.strip(), payload.reason)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if row is None:
            raise HTTPException(status_code=404, detail="Draft not found")
        return normalize_draft(row)

    @app.get("/api/tickets", response_model=list[Ticket])
    def list_tickets():
        rag, _ = services()
        return [normalize_ticket(row) for row in rag.db.list_tickets()]

    @app.get("/api/tickets/{ticket_id}", response_model=Ticket)
    def get_ticket(ticket_id: str):
        rag, _ = services()
        row = rag.db.get_ticket(ticket_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Ticket not found")
        return normalize_ticket(row)

    @app.get("/api/evaluations/latest")
    def latest_evaluation():
        path = Path(__file__).resolve().parent.parent / "data" / "eval" / "results" / "comparison.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No evaluation results found")
        return json.loads(path.read_text(encoding="utf-8"))

    return app


app = create_app()
