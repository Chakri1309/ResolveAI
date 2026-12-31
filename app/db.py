import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    file_type TEXT NOT NULL,
    pages INTEGER NOT NULL,
    chunks INTEGER NOT NULL,
    size_bytes INTEGER NOT NULL,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ticket_drafts (
    id TEXT PRIMARY KEY,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    order_id TEXT,
    priority TEXT NOT NULL,
    customer_email TEXT,
    status TEXT NOT NULL DEFAULT 'pending_approval',
    created_at TEXT NOT NULL,
    reviewed_at TEXT,
    reviewed_by TEXT,
    rejection_reason TEXT,
    ticket_id TEXT
);

CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    draft_id TEXT NOT NULL UNIQUE,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    order_id TEXT,
    priority TEXT NOT NULL,
    customer_email TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TEXT NOT NULL,
    approved_by TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        return connection

    def init(self) -> None:
        connection = self.connect()
        try:
            connection.executescript(SCHEMA)
            connection.commit()
        finally:
            connection.close()

    def save_document(self, document: dict[str, Any]) -> dict[str, Any]:
        connection = self.connect()
        try:
            connection.execute(
                """
                INSERT INTO documents (id, filename, title, file_type, pages, chunks, size_bytes, uploaded_at)
                VALUES (:id, :filename, :title, :file_type, :pages, :chunks, :size_bytes, :uploaded_at)
                """,
                document,
            )
            connection.commit()
        finally:
            connection.close()
        return document

    def find_document_by_filename(self, filename: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            row = connection.execute("SELECT * FROM documents WHERE filename = ?", (filename,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            row = connection.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    def list_documents(self) -> list[dict[str, Any]]:
        connection = self.connect()
        try:
            rows = connection.execute("SELECT * FROM documents ORDER BY uploaded_at, filename").fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def delete_document(self, doc_id: str) -> bool:
        connection = self.connect()
        try:
            cursor = connection.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            connection.commit()
            return cursor.rowcount > 0
        finally:
            connection.close()

    def create_draft(self, draft_id: str, data: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": draft_id,
            "subject": data["subject"],
            "description": data["description"],
            "order_id": data.get("order_id") or None,
            "priority": data.get("priority", "medium"),
            "customer_email": data.get("customer_email") or None,
            "status": "pending_approval",
            "created_at": now_iso(),
            "reviewed_at": None,
            "reviewed_by": None,
            "rejection_reason": None,
            "ticket_id": None,
        }
        connection = self.connect()
        try:
            connection.execute(
                """
                INSERT INTO ticket_drafts (
                    id, subject, description, order_id, priority, customer_email, status, created_at
                ) VALUES (
                    :id, :subject, :description, :order_id, :priority, :customer_email, :status, :created_at
                )
                """,
                record,
            )
            connection.commit()
        finally:
            connection.close()
        return record

    def get_draft(self, draft_id: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            row = connection.execute("SELECT * FROM ticket_drafts WHERE id = ?", (draft_id,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()

    def list_drafts(self) -> list[dict[str, Any]]:
        connection = self.connect()
        try:
            rows = connection.execute("SELECT * FROM ticket_drafts ORDER BY created_at DESC, id DESC").fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def approve_draft(self, draft_id: str, reviewer: str, ticket_id: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            draft = connection.execute("SELECT * FROM ticket_drafts WHERE id = ?", (draft_id,)).fetchone()
            if draft is None:
                connection.rollback()
                return None
            if draft["status"] == "rejected":
                connection.rollback()
                raise ValueError("A rejected draft cannot be approved")
            if draft["status"] == "approved":
                ticket = connection.execute("SELECT * FROM tickets WHERE draft_id = ?", (draft_id,)).fetchone()
                connection.commit()
                return {"draft": dict(draft), "ticket": dict(ticket)}
            timestamp = now_iso()
            connection.execute(
                """
                INSERT INTO tickets (id, draft_id, subject, description, order_id, priority, customer_email, status, created_at, approved_by)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)
                """,
                (
                    ticket_id,
                    draft_id,
                    draft["subject"],
                    draft["description"],
                    draft["order_id"],
                    draft["priority"],
                    draft["customer_email"],
                    timestamp,
                    reviewer,
                ),
            )
            connection.execute(
                """
                UPDATE ticket_drafts
                SET status = 'approved', reviewed_at = ?, reviewed_by = ?, ticket_id = ?
                WHERE id = ?
                """,
                (timestamp, reviewer, ticket_id, draft_id),
            )
            connection.commit()
            updated_draft = connection.execute("SELECT * FROM ticket_drafts WHERE id = ?", (draft_id,)).fetchone()
            ticket = connection.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            return {"draft": dict(updated_draft), "ticket": dict(ticket)}
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def reject_draft(self, draft_id: str, reviewer: str, reason: str | None = None) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            draft = connection.execute("SELECT * FROM ticket_drafts WHERE id = ?", (draft_id,)).fetchone()
            if draft is None:
                connection.rollback()
                return None
            if draft["status"] == "approved":
                connection.rollback()
                raise ValueError("An approved draft cannot be rejected")
            if draft["status"] == "pending_approval":
                timestamp = now_iso()
                connection.execute(
                    """
                    UPDATE ticket_drafts
                    SET status = 'rejected', reviewed_at = ?, reviewed_by = ?, rejection_reason = ?
                    WHERE id = ?
                    """,
                    (timestamp, reviewer, reason, draft_id),
                )
                connection.commit()
                draft = connection.execute("SELECT * FROM ticket_drafts WHERE id = ?", (draft_id,)).fetchone()
            else:
                connection.commit()
            return dict(draft)
        except Exception:
            if connection.in_transaction:
                connection.rollback()
            raise
        finally:
            connection.close()

    def list_tickets(self) -> list[dict[str, Any]]:
        connection = self.connect()
        try:
            rows = connection.execute("SELECT * FROM tickets ORDER BY created_at DESC, id DESC").fetchall()
            return [dict(row) for row in rows]
        finally:
            connection.close()

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            row = connection.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
            return dict(row) if row else None
        finally:
            connection.close()
