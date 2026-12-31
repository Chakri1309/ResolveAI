import json

import pytest
from conftest import free_port

from app.agent import (
    AgentService,
    draft_intro,
    extract_order_id,
    make_description,
    make_subject,
    make_tools,
    order_summary,
    ticket_priority,
    wants_ticket,
)
from app.config import BASE_DIR
from app.prompts import REFUSAL_TEXT
from app.schemas import DraftTicket

ORDERS = {
    item["order_id"]: item
    for item in json.loads((BASE_DIR / "data" / "orders.json").read_text(encoding="utf-8"))
}
IN_TRANSIT = ORDERS["ORD-1002"]
DELIVERED = ORDERS["ORD-1001"]
PROCESSING = ORDERS["ORD-1003"]
CANCELLED = ORDERS["ORD-1006"]


def test_extract_order_id_is_case_insensitive():
    assert extract_order_id("Where is my order ORD-1002?") == "ORD-1002"
    assert extract_order_id("please check ord-1005") == "ORD-1005"
    assert extract_order_id("My order is ORD-123456") == "ORD-123456"
    assert extract_order_id("Where is my order?") is None
    assert extract_order_id("") is None


def test_wants_ticket_detects_ticket_intents():
    positives = [
        "Please open a ticket about my broken AeroBrew Pro.",
        "I need to create a support ticket.",
        "Can I speak to a human agent?",
        "I want to escalate this issue.",
        "I need to report a damaged item.",
        "Raise a complaint about the courier please.",
        "Connect me with a representative.",
    ]
    negatives = [
        "What is the return window?",
        "Where is my order ORD-1002?",
        "The manual describes a ticket draft feature.",
        "How do I submit a warranty claim?",
        "Tell me about the warranty policy.",
    ]
    for question in positives:
        assert wants_ticket(question) is True, question
    for question in negatives:
        assert wants_ticket(question) is False, question


def test_ticket_priority_escalates_unsafe_or_damaged_cases():
    assert ticket_priority("My AeroBrew is leaking water everywhere.") == "high"
    assert ticket_priority("The parcel arrived with a cracked carafe.") == "high"
    assert ticket_priority("The purifier is not working at all.") == "high"
    assert ticket_priority("I have a question about my invoice.") == "medium"
    assert ticket_priority("Please open a ticket about my delivery date.") == "medium"


def test_subject_and_description_include_order_context():
    with_order = make_subject("My AeroBrew Pro is leaking.", PROCESSING)
    assert with_order == "AeroBrew Pro Coffee Maker (ORD-1003) - support request"
    without_order = make_subject("Please open a ticket about a bulk order for my office.", None)
    assert without_order.startswith("Support request - ")
    assert len(without_order) <= 140

    description = make_description("My AeroBrew Pro is leaking.", IN_TRANSIT)
    assert description.startswith("Customer request: My AeroBrew Pro is leaking.")
    assert "Order ID: ORD-1002" in description
    assert "Order status: in_transit" in description
    assert "Carrier: BlueDart" in description
    assert "Tracking number: BD882104559IN" in description
    assert "Expected delivery: 2027-01-02" in description
    assert make_description("Please open a ticket.", None) == "Customer request: Please open a ticket."
    processing_description = make_description("Broken.", PROCESSING)
    assert "Tracking number: not assigned" in processing_description
    assert len(make_description("x" * 5000, None)) <= 4000


def test_order_summary_variants():
    in_transit = order_summary(IN_TRANSIT)
    assert "Order ORD-1002 (PureZone P2 Air Purifier) is currently in transit." in in_transit
    assert "Carrier: BlueDart. Tracking number: BD882104559IN." in in_transit
    assert "Expected delivery: 2027-01-02." in in_transit
    assert "Payment status: paid. Order total: INR 12999." in in_transit

    delivered = order_summary(DELIVERED)
    assert "is currently delivered." in delivered
    assert "Delivered on 2026-12-05 via Delhivery." in delivered
    assert "Tracking number" not in delivered
    assert "Expected delivery" not in delivered

    processing = order_summary(PROCESSING)
    assert "is currently processing." in processing
    assert "Expected delivery: 2027-01-05." in processing
    assert "Carrier" not in processing

    cancelled = order_summary(CANCELLED)
    assert "is currently cancelled." in cancelled
    assert "Payment status: refunded. Order total: INR 12999." in cancelled


def test_draft_intro_mentions_pending_human_approval():
    draft = DraftTicket(
        id="DRF-ABC12345",
        subject="AeroBrew Pro Coffee Maker (ORD-1003) - support request",
        description="Customer request: leaking.",
        order_id="ORD-1003",
        priority="high",
        customer_email="priya.sharma@example.com",
        status="pending_approval",
        created_at="2026-12-31T00:00:00+00:00",
    )
    intro = draft_intro(draft, PROCESSING)
    assert "draft ticket DRF-ABC12345" in intro
    assert "ORD-1003" in intro
    assert "high priority" in intro
    assert "pending human approval" in intro
    without_order = draft_intro(draft, None)
    assert "draft ticket DRF-ABC12345" in without_order
    assert "ORD-1003" not in without_order
    assert "pending human approval" in without_order


def test_make_tools_exposes_only_lookup_and_draft_creation():
    tools = make_tools("http://127.0.0.1:8000")
    assert [tool.name for tool in tools] == ["get_order_status", "create_ticket_draft"]
    assert "order" in tools[0].description.lower()
    assert "draft" in tools[1].description.lower()
    assert "approve" not in " ".join(tool.name for tool in tools)


def test_tools_report_unreachable_api_as_json_errors():
    dead_url = f"http://127.0.0.1:{free_port()}"
    tools = make_tools(dead_url)
    order_tool, draft_tool = tools
    empty = json.loads(order_tool.invoke({"order_id": "   "}))
    assert empty == {"ok": False, "error": "order_id_required"}
    unreachable = json.loads(order_tool.invoke({"order_id": "ORD-1002"}))
    assert unreachable["ok"] is False
    assert unreachable["error"] == "order_api_unreachable"
    draft_error = json.loads(draft_tool.invoke({"subject": "Leaking unit", "description": "Customer reports a leak."}))
    assert draft_error["ok"] is False
    assert draft_error["error"] == "ticket_api_unreachable"


def test_agent_service_validates_inputs_and_answers_without_tools(seeded_rag):
    agent = AgentService(seeded_rag.settings, seeded_rag)
    with pytest.raises(ValueError):
        agent.chat("   ")
    with pytest.raises(ValueError):
        agent.chat("What is the return window?", "v9")
    response = agent.chat("What is the return window?")
    assert response.refused is False
    assert response.provider == "offline"
    assert response.prompt_version == "v2"
    assert response.tool_calls == []
    assert response.draft is None
    assert response.citations
    assert "30 calendar days" in response.answer
    refused = agent.chat("Can I pay with PayPal?")
    assert refused.refused is True
    assert refused.answer == REFUSAL_TEXT
    assert refused.tool_calls == []


def test_chat_answers_policy_question_without_tools(api):
    response = api.post("/api/chat", json={"question": "What is the return window?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["provider"] == "offline"
    assert body["prompt_version"] == "v2"
    assert body["draft"] is None
    assert body["tool_calls"] == []
    assert body["citations"]
    assert body["citations"][0]["source"] in {"returns_and_refunds_policy.pdf", "faqs.pdf"}
    assert "30 calendar days" in body["answer"]
    assert isinstance(body["latency_ms"], int)


def test_chat_refuses_unanswerable_question_without_tools(api):
    response = api.post("/api/chat", json={"question": "Can I pay with PayPal?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["answer"] == REFUSAL_TEXT
    assert body["citations"] == []
    assert body["tool_calls"] == []


def test_chat_looks_up_order_through_rest_tool(api):
    response = api.post("/api/chat", json={"question": "Where is my order ORD-1002?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["draft"] is None
    assert body["citations"] == []
    assert "in transit" in body["answer"]
    assert "BlueDart" in body["answer"]
    assert "BD882104559IN" in body["answer"]
    assert len(body["tool_calls"]) == 1
    call = body["tool_calls"][0]
    assert call["tool"] == "get_order_status"
    assert call["arguments"] == {"order_id": "ORD-1002"}
    assert call["result"]["ok"] is True
    assert call["result"]["order"]["status"] == "in_transit"

    lowercase = api.post("/api/chat", json={"question": "where is ord-1005"})
    assert lowercase.status_code == 200
    assert "out for delivery" in lowercase.json()["answer"]
    assert lowercase.json()["tool_calls"][0]["arguments"] == {"order_id": "ORD-1005"}


def test_chat_refuses_unknown_order(api):
    response = api.post("/api/chat", json={"question": "Where is my order ORD-9999?"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert "couldn't find order ORD-9999" in body["answer"]
    assert body["draft"] is None
    assert body["citations"] == []
    assert len(body["tool_calls"]) == 1
    assert body["tool_calls"][0]["tool"] == "get_order_status"
    assert body["tool_calls"][0]["result"] == {
        "ok": False,
        "error": "order_not_found",
        "order_id": "ORD-9999",
    }


def test_chat_draft_ticket_requires_human_approval(api):
    tickets_before = len(api.get("/api/tickets").json())
    drafts_before = len(api.get("/api/tickets/drafts").json())
    question = "My AeroBrew Pro is leaking water all over the counter. Please open a ticket for order ORD-1003."
    response = api.post("/api/chat", json={"question": question})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert [call["tool"] for call in body["tool_calls"]] == ["get_order_status", "create_ticket_draft"]
    assert body["tool_calls"][0]["result"]["ok"] is True
    assert body["tool_calls"][1]["result"]["ok"] is True
    draft = body["draft"]
    assert draft is not None
    assert draft["id"].startswith("DRF-")
    assert draft["status"] == "pending_approval"
    assert draft["ticket_id"] is None
    assert draft["order_id"] == "ORD-1003"
    assert draft["priority"] == "high"
    assert draft["customer_email"] == "priya.sharma@example.com"
    assert draft["subject"] == "AeroBrew Pro Coffee Maker (ORD-1003) - support request"
    assert "AeroBrew Pro Coffee Maker" in draft["description"]
    assert "Order status: processing" in draft["description"]
    assert draft["id"] in body["answer"]
    assert "pending human approval" in body["answer"]

    assert len(api.get("/api/tickets/drafts").json()) == drafts_before + 1
    assert len(api.get("/api/tickets").json()) == tickets_before
    fetched = api.get(f"/api/tickets/drafts/{draft['id']}").json()
    assert fetched["status"] == "pending_approval"
    assert fetched["ticket_id"] is None

    approved = api.post(
        f"/api/tickets/drafts/{draft['id']}/approve",
        json={"reviewer": "agent.supervisor"},
    )
    assert approved.status_code == 200
    ticket = approved.json()
    assert ticket["id"].startswith("TKT-")
    assert ticket["draft_id"] == draft["id"]
    assert ticket["status"] == "open"
    assert ticket["approved_by"] == "agent.supervisor"
    assert ticket["order_id"] == "ORD-1003"
    assert ticket["priority"] == "high"
    assert ticket["customer_email"] == "priya.sharma@example.com"
    assert len(api.get("/api/tickets").json()) == tickets_before + 1
    stored_draft = api.get(f"/api/tickets/drafts/{draft['id']}").json()
    assert stored_draft["status"] == "approved"
    assert stored_draft["ticket_id"] == ticket["id"]
    assert api.get(f"/api/tickets/{ticket['id']}").json() == ticket

    repeated = api.post(
        f"/api/tickets/drafts/{draft['id']}/approve",
        json={"reviewer": "someone.else"},
    )
    assert repeated.status_code == 200
    assert repeated.json()["id"] == ticket["id"]
    assert repeated.json()["approved_by"] == "agent.supervisor"
    assert len(api.get("/api/tickets").json()) == tickets_before + 1

    conflict = api.post(
        f"/api/tickets/drafts/{draft['id']}/reject",
        json={"reviewer": "agent.supervisor", "reason": "Too late"},
    )
    assert conflict.status_code == 409


def test_chat_draft_without_order_can_be_rejected(api):
    tickets_before = len(api.get("/api/tickets").json())
    drafts_before = len(api.get("/api/tickets/drafts").json())
    response = api.post(
        "/api/chat",
        json={"question": "Please create a support ticket because I need help with a bulk order for my office."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert [call["tool"] for call in body["tool_calls"]] == ["create_ticket_draft"]
    draft = body["draft"]
    assert draft["status"] == "pending_approval"
    assert draft["order_id"] is None
    assert draft["customer_email"] is None
    assert draft["priority"] in {"low", "medium", "high"}
    assert draft["subject"].startswith("Support request - ")
    assert draft["id"] in body["answer"]
    assert "pending human approval" in body["answer"]
    assert len(api.get("/api/tickets/drafts").json()) == drafts_before + 1

    rejected = api.post(
        f"/api/tickets/drafts/{draft['id']}/reject",
        json={"reviewer": "agent.supervisor", "reason": "Out of scope for demo"},
    )
    assert rejected.status_code == 200
    rejected_body = rejected.json()
    assert rejected_body["status"] == "rejected"
    assert rejected_body["ticket_id"] is None
    repeated = api.post(
        f"/api/tickets/drafts/{draft['id']}/reject",
        json={"reviewer": "another.reviewer", "reason": "Different reason"},
    )
    assert repeated.status_code == 200
    assert repeated.json()["rejection_reason"] == "Out of scope for demo"
    approval = api.post(
        f"/api/tickets/drafts/{draft['id']}/approve",
        json={"reviewer": "agent.supervisor"},
    )
    assert approval.status_code == 409
    assert len(api.get("/api/tickets").json()) == tickets_before


def test_chat_unknown_order_blocks_ticket_draft(api):
    drafts_before = len(api.get("/api/tickets/drafts").json())
    response = api.post(
        "/api/chat",
        json={"question": "My AeroBrew is broken and leaking. Please open a ticket for order ORD-9999."},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["draft"] is None
    assert "couldn't find order ORD-9999" in body["answer"]
    assert "did not create a ticket draft" in body["answer"]
    assert [call["tool"] for call in body["tool_calls"]] == ["get_order_status"]
    assert body["tool_calls"][0]["result"]["error"] == "order_not_found"
    assert len(api.get("/api/tickets/drafts").json()) == drafts_before
