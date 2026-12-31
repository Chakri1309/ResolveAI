import pytest

from app.db import Database


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "tickets.db")
    database.init()
    return database


def draft_payload(**overrides):
    payload = {
        "subject": "AeroBrew Pro leaking",
        "description": "Customer reports water leaking from the base during brewing.",
        "order_id": "ORD-1003",
        "priority": "high",
        "customer_email": "asha@example.com",
    }
    payload.update(overrides)
    return payload


def test_create_draft_sets_pending_status(db):
    created = db.create_draft("DRF-1", draft_payload())
    assert created["status"] == "pending_approval"
    assert created["ticket_id"] is None
    assert created["reviewed_at"] is None
    fetched = db.get_draft("DRF-1")
    assert fetched["subject"] == "AeroBrew Pro leaking"
    assert fetched["order_id"] == "ORD-1003"
    assert fetched["priority"] == "high"
    assert db.list_tickets() == []


def test_create_draft_normalizes_optional_fields(db):
    created = db.create_draft("DRF-2", draft_payload(order_id="", customer_email="", priority="medium"))
    assert created["order_id"] is None
    assert created["customer_email"] is None
    assert created["priority"] == "medium"


def test_list_drafts_is_sorted_by_creation_descending(db):
    for index in range(3):
        db.create_draft(f"DRF-{index}", draft_payload(subject=f"Ticket number {index}"))
    ids = [row["id"] for row in db.list_drafts()]
    assert ids == ["DRF-2", "DRF-1", "DRF-0"]


def test_approve_draft_creates_ticket(db):
    db.create_draft("DRF-10", draft_payload())
    result = db.approve_draft("DRF-10", "reviewer-1", "TKT-10")
    assert result is not None
    ticket = result["ticket"]
    draft = result["draft"]
    assert ticket["id"] == "TKT-10"
    assert ticket["draft_id"] == "DRF-10"
    assert ticket["status"] == "open"
    assert ticket["approved_by"] == "reviewer-1"
    assert ticket["subject"] == "AeroBrew Pro leaking"
    assert ticket["order_id"] == "ORD-1003"
    assert draft["status"] == "approved"
    assert draft["ticket_id"] == "TKT-10"
    assert draft["reviewed_by"] == "reviewer-1"
    assert draft["reviewed_at"] is not None
    assert len(db.list_tickets()) == 1
    assert db.get_ticket("TKT-10")["description"].startswith("Customer reports")


def test_approve_draft_is_idempotent(db):
    db.create_draft("DRF-11", draft_payload())
    first = db.approve_draft("DRF-11", "reviewer-1", "TKT-11")
    second = db.approve_draft("DRF-11", "reviewer-2", "TKT-OTHER")
    assert first["ticket"]["id"] == "TKT-11"
    assert second["ticket"]["id"] == "TKT-11"
    assert second["draft"]["reviewed_by"] == "reviewer-1"
    assert len(db.list_tickets()) == 1


def test_approve_missing_draft_returns_none(db):
    assert db.approve_draft("DRF-404", "reviewer-1", "TKT-404") is None
    assert db.list_tickets() == []


def test_reject_pending_draft(db):
    db.create_draft("DRF-20", draft_payload())
    rejected = db.reject_draft("DRF-20", "reviewer-1", "Duplicate request")
    assert rejected["status"] == "rejected"
    assert rejected["reviewed_by"] == "reviewer-1"
    assert rejected["rejection_reason"] == "Duplicate request"
    assert rejected["ticket_id"] is None
    assert db.list_tickets() == []


def test_reject_is_idempotent_and_keeps_first_reason(db):
    db.create_draft("DRF-21", draft_payload())
    first = db.reject_draft("DRF-21", "reviewer-1", "First reason")
    second = db.reject_draft("DRF-21", "reviewer-2", "Second reason")
    assert second["status"] == "rejected"
    assert second["rejection_reason"] == first["rejection_reason"] == "First reason"
    assert second["reviewed_by"] == "reviewer-1"


def test_reject_missing_draft_returns_none(db):
    assert db.reject_draft("DRF-404", "reviewer-1", "Nope") is None


def test_rejected_draft_cannot_be_approved(db):
    db.create_draft("DRF-30", draft_payload())
    db.reject_draft("DRF-30", "reviewer-1", "Not a valid request")
    with pytest.raises(ValueError):
        db.approve_draft("DRF-30", "reviewer-2", "TKT-30")
    assert db.list_tickets() == []
    assert db.get_draft("DRF-30")["status"] == "rejected"


def test_approved_draft_cannot_be_rejected(db):
    db.create_draft("DRF-31", draft_payload())
    db.approve_draft("DRF-31", "reviewer-1", "TKT-31")
    with pytest.raises(ValueError):
        db.reject_draft("DRF-31", "reviewer-2", "Too late")
    assert db.get_draft("DRF-31")["status"] == "approved"
    assert db.get_draft("DRF-31")["rejection_reason"] is None
    assert len(db.list_tickets()) == 1


def test_document_records_round_trip(db, tmp_path):
    database = Database(tmp_path / "docs.db")
    database.init()
    record = {
        "id": "doc_1",
        "filename": "guide.pdf",
        "title": "Guide",
        "file_type": "pdf",
        "pages": 2,
        "chunks": 5,
        "size_bytes": 1234,
        "uploaded_at": "2026-12-31T00:00:00+00:00",
    }
    database.save_document(record)
    assert database.find_document_by_filename("guide.pdf")["id"] == "doc_1"
    assert database.get_document("doc_1")["chunks"] == 5
    assert [row["filename"] for row in database.list_documents()] == ["guide.pdf"]
    assert database.delete_document("doc_1") is True
    assert database.delete_document("doc_1") is False
    assert database.get_document("doc_1") is None
    assert database.find_document_by_filename("guide.pdf") is None
    assert database.list_documents() == []
