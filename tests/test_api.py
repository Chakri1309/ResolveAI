from app.prompts import REFUSAL_TEXT

SEED_FILES = {
    "aerobrew_pro_user_manual.pdf",
    "faqs.pdf",
    "purezone_p2_user_manual.pdf",
    "returns_and_refunds_policy.pdf",
    "shipping_policy.pdf",
    "warranty_policy.pdf",
}


def test_root_and_health(api):
    root = api.get("/")
    assert root.status_code == 200
    assert "ResolveAI" in root.text
    assert "text/html" in root.headers.get("content-type", "")

    health = api.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["provider"] == "offline"
    assert body["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert body["gemini_model"] is None
    assert body["prompt_version"] == "v2"
    assert body["documents"] == 6
    assert body["chunks"] >= 50


def test_openapi_documents_routes(api):
    schema = api.get("/openapi.json").json()
    paths = schema["paths"]
    for route in [
        "/api/ask",
        "/api/chat",
        "/api/documents",
        "/api/documents/upload",
        "/api/orders/{order_id}",
        "/api/tickets/drafts",
        "/api/tickets/drafts/{draft_id}/approve",
        "/api/tickets/drafts/{draft_id}/reject",
        "/api/tickets",
    ]:
        assert route in paths
    draft_routes = [path for path in paths if "tickets" in path and "approve" in path]
    assert draft_routes == ["/api/tickets/drafts/{draft_id}/approve"]


def test_list_documents_returns_seeded_pdfs(api):
    response = api.get("/api/documents")
    assert response.status_code == 200
    documents = response.json()
    assert SEED_FILES <= {document["filename"] for document in documents}
    faqs = next(document for document in documents if document["filename"] == "faqs.pdf")
    assert faqs["file_type"] == "pdf"
    assert faqs["pages"] >= 1
    assert faqs["chunks"] >= 20
    assert faqs["size_bytes"] > 0
    assert faqs["uploaded_at"]


def test_ask_returns_cited_answer(api):
    response = api.post("/api/ask", json={"question": "What is the water tank capacity of the AeroBrew Pro?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["provider"] == "offline"
    assert body["prompt_version"] == "v2"
    assert body["fallback_used"] is False
    assert "1.5 L" in body["answer"]
    assert "[1]" in body["answer"]
    assert body["citations"]
    citation = body["citations"][0]
    assert citation["index"] == 1
    assert citation["source"] == "aerobrew_pro_user_manual.pdf"
    assert citation["page"] >= 1
    assert isinstance(citation["chunk_index"], int)
    assert 0.0 <= citation["score"] <= 1.0
    assert "1.5 L" in citation["snippet"]
    assert isinstance(body["latency_ms"], int)


def test_ask_honours_prompt_version_and_tracks_fallback_flag(api):
    response = api.post(
        "/api/ask",
        json={"question": "How do I descale the AeroBrew Pro?", "prompt_version": "v1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["prompt_version"] == "v1"
    assert body["refused"] is False
    assert "30 days" in body["answer"]
    assert body["fallback_used"] is False


def test_ask_refuses_question_without_evidence(api):
    response = api.post("/api/ask", json={"question": "Does the PureZone P2 emit ozone?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["answer"] == REFUSAL_TEXT
    assert body["citations"] == []


def test_ask_and_chat_validation(api):
    for path in ["/api/ask", "/api/chat"]:
        assert api.post(path, json={"question": "x"}).status_code == 422
        assert api.post(path, json={"question": "   "}).status_code == 422
        assert api.post(path, json={"question": "What is the return window?", "prompt_version": "v9"}).status_code == 422
        assert api.post(path, json={}).status_code == 422
        assert api.post(path, json={"question": "What is the return window?", "prompt_version": "v1"}).status_code == 200


def test_upload_document_is_searchable_and_deletable(api):
    before = len(api.get("/api/documents").json())
    content = (
        b"# Haven Home Extended Warranty\n\n"
        b"The Haven Home extended warranty for the AeroBrew Pro adds 12 months of coverage "
        b"after the standard warranty ends."
    )
    upload = api.post(
        "/api/documents/upload",
        files={"file": ("warranty_extension.md", content, "text/markdown")},
        data={"title": "Warranty Extension Notice"},
    )
    assert upload.status_code == 201
    document = upload.json()
    assert document["id"].startswith("doc_")
    assert document["filename"] == "warranty_extension.md"
    assert document["title"] == "Warranty Extension Notice"
    assert document["file_type"] == "md"
    assert document["pages"] == 1
    assert document["chunks"] == 1
    assert len(api.get("/api/documents").json()) == before + 1
    assert int(api.get("/health").json()["chunks"]) >= 51

    answer = api.post("/api/ask", json={"question": "How many months does the extended warranty add?"})
    assert answer.status_code == 200
    body = answer.json()
    assert body["refused"] is False
    assert "12 months" in body["answer"]
    assert body["citations"][0]["source"] == "warranty_extension.md"
    assert body["citations"][0]["page"] == 1

    deleted = api.delete(f"/api/documents/{document['id']}")
    assert deleted.status_code == 200
    assert deleted.json() == {"deleted": True, "id": document["id"]}
    assert len(api.get("/api/documents").json()) == before
    assert document["id"] not in {item["id"] for item in api.get("/api/documents").json()}

    after_delete = api.post("/api/ask", json={"question": "How many months does the extended warranty add?"})
    assert after_delete.status_code == 200
    assert after_delete.json()["refused"] is True
    assert api.delete(f"/api/documents/{document['id']}").status_code == 404


def test_upload_txt_without_title_and_duplicate_replacement(api):
    before = len(api.get("/api/documents").json())
    first = api.post(
        "/api/documents/upload",
        files={"file": ("desk_lamp.txt", b"The desk lamp brightness has three settings: low, medium and high.")},
    )
    assert first.status_code == 201
    first_doc = first.json()
    assert first_doc["title"].startswith("The desk lamp brightness")
    second = api.post(
        "/api/documents/upload",
        files={"file": ("desk_lamp.txt", b"The desk lamp brightness has four settings: dim, low, medium and high.")},
    )
    assert second.status_code == 201
    second_doc = second.json()
    assert second_doc["id"] != first_doc["id"]
    names = [item["filename"] for item in api.get("/api/documents").json()]
    assert names.count("desk_lamp.txt") == 1
    assert len(api.get("/api/documents").json()) == before + 1
    answer = api.post("/api/ask", json={"question": "How many brightness settings does the desk lamp have?"})
    assert answer.status_code == 200
    body = answer.json()
    assert body["refused"] is False
    assert "four settings" in body["answer"]
    assert "three settings" not in body["answer"]
    assert body["citations"][0]["source"] == "desk_lamp.txt"
    assert api.delete(f"/api/documents/{second_doc['id']}").status_code == 200
    assert len(api.get("/api/documents").json()) == before


def test_upload_rejects_invalid_files(api):
    before = len(api.get("/api/documents").json())
    cases = [
        ("malware.exe", b"binary", "Only PDF, TXT and Markdown files are supported"),
        ("empty.txt", b"", "The uploaded file is empty"),
        ("blank.txt", b"   \n\n", "No readable text was found in the file"),
        ("broken.pdf", b"this is not a pdf", "The PDF file could not be read"),
    ]
    for filename, data, expected_detail in cases:
        response = api.post("/api/documents/upload", files={"file": (filename, data)})
        assert response.status_code == 400, filename
        assert expected_detail in response.json()["detail"]
    assert len(api.get("/api/documents").json()) == before


def test_orders_endpoint_lookup_and_404(api):
    found = api.get("/api/orders/ORD-1001")
    assert found.status_code == 200
    order = found.json()
    assert order["order_id"] == "ORD-1001"
    assert order["customer_name"] == "Ananya Rao"
    assert order["status"] == "delivered"
    assert order["payment_status"] == "paid"
    assert order["amount_inr"] == 7999
    assert order["tracking_number"] == "DL4482917301"

    lower = api.get("/api/orders/ord-1006")
    assert lower.status_code == 200
    assert lower.json()["status"] == "cancelled"
    assert lower.json()["payment_status"] == "refunded"

    missing = api.get("/api/orders/ORD-0000")
    assert missing.status_code == 404
    assert "ORD-0000" in missing.json()["detail"]


def test_draft_creation_validation_and_direct_lifecycle(api):
    assert api.post("/api/tickets/drafts", json={"subject": "A", "description": "Too short subject"}).status_code == 422
    assert api.post("/api/tickets/drafts", json={"subject": "   ", "description": "Blank subject"}).status_code == 422
    assert api.post("/api/tickets/drafts", json={"subject": "Valid subject", "description": "no"}).status_code == 422
    assert api.post(
        "/api/tickets/drafts",
        json={"subject": "Valid subject", "description": "Valid description", "priority": "urgent"},
    ).status_code == 422

    created = api.post(
        "/api/tickets/drafts",
        json={
            "subject": "Filter noise complaint",
            "description": "Customer says the purifier rattles at high speed.",
            "order_id": "ord-1002",
            "priority": "low",
            "customer_email": "  rohan@example.com  ",
        },
    )
    assert created.status_code == 201
    draft = created.json()
    assert draft["id"].startswith("DRF-")
    assert draft["status"] == "pending_approval"
    assert draft["order_id"] == "ORD-1002"
    assert draft["customer_email"] == "rohan@example.com"
    assert draft["priority"] == "low"
    assert draft["ticket_id"] is None
    assert any(item["id"] == draft["id"] for item in api.get("/api/tickets/drafts").json())
    assert api.get(f"/api/tickets/drafts/{draft['id']}").json() == draft

    assert api.post(f"/api/tickets/drafts/{draft['id']}/reject", json={"reviewer": "  "}).status_code == 422
    assert api.post(f"/api/tickets/drafts/{draft['id']}/reject", json={"reviewer": "A"}).status_code == 422
    assert api.post(f"/api/tickets/drafts/{draft['id']}/reject", json={}).status_code == 422
    rejected = api.post(
        f"/api/tickets/drafts/{draft['id']}/reject",
        json={"reviewer": "qa.reviewer", "reason": "  Duplicate of another complaint  "},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"
    assert rejected.json()["rejection_reason"] == "Duplicate of another complaint"
    assert api.post(f"/api/tickets/drafts/{draft['id']}/approve", json={"reviewer": "qa.reviewer"}).status_code == 409

    tickets_before = len(api.get("/api/tickets").json())
    second = api.post(
        "/api/tickets/drafts",
        json={"subject": "Missing filter pack", "description": "The 2-pack arrived with one cartridge."},
    ).json()
    assert second["order_id"] is None
    assert api.post(f"/api/tickets/drafts/{second['id']}/approve", json={"reviewer": "  "}).status_code == 422
    approved = api.post(f"/api/tickets/drafts/{second['id']}/approve", json={"reviewer": "qa.reviewer"})
    assert approved.status_code == 200
    ticket = approved.json()
    assert ticket["draft_id"] == second["id"]
    assert ticket["approved_by"] == "qa.reviewer"
    assert ticket["status"] == "open"
    assert len(api.get("/api/tickets").json()) == tickets_before + 1
    assert api.get(f"/api/tickets/{ticket['id']}").json() == ticket
    assert api.post(
        f"/api/tickets/drafts/{second['id']}/reject",
        json={"reviewer": "qa.reviewer", "reason": "Too late"},
    ).status_code == 409


def test_ticket_endpoints_return_404_for_missing_records(api):
    assert api.get("/api/tickets/drafts/DRF-00000000").status_code == 404
    assert api.get("/api/tickets/TKT-00000000").status_code == 404
    assert api.post("/api/tickets/drafts/DRF-00000000/approve", json={"reviewer": "qa.reviewer"}).status_code == 404
    assert api.post(
        "/api/tickets/drafts/DRF-00000000/reject",
        json={"reviewer": "qa.reviewer", "reason": "Missing"},
    ).status_code == 404
