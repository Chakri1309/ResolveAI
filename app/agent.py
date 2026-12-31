import json
import re
import time
from typing import Any
from urllib.parse import quote

import httpx
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from app.llm import (
    extractive_answer,
    finalize_generated,
    format_context,
    is_refusal,
    message_text,
    sanitize_citations,
    unsupported_citations,
)
from app.prompts import AGENT_SYSTEM_PROMPT, PROMPTS, REFUSAL_TEXT
from app.rag import RAGService
from app.schemas import AgentResponse, DraftTicket, RetrievedContext, ToolCallInfo

ORDER_ID_RE = re.compile(r"\bORD-\d{4,6}\b", re.IGNORECASE)
TICKET_INTENT_RE = re.compile(
    r"\b(open|create|raise|file|submit|log|start|need|want|request)\b.{0,35}\b(ticket|case|complaint|request)\b"
    r"|\b(escalate|escalation)\b"
    r"|\b(talk|speak|connect|transfer)\b.{0,25}\b(human|agent|representative|person|someone)\b"
    r"|\breport\b.{0,30}\b(damage|damaged|defect|defective|issue|problem|missing|wrong)\b",
    re.IGNORECASE | re.DOTALL,
)
HIGH_PRIORITY_RE = re.compile(
    r"\b(damaged|cracked|broken|leaking|leak|smoke|smoking|burning|burn|fire|injury|injured|unsafe|"
    r"not working|defective|missing|lost|urgent|immediately|shock|allergic)\b",
    re.IGNORECASE,
)


def extract_order_id(question: str) -> str | None:
    match = ORDER_ID_RE.search(question or "")
    return match.group(0).upper() if match else None


def wants_ticket(question: str) -> bool:
    return bool(TICKET_INTENT_RE.search(question or ""))


def ticket_priority(question: str) -> str:
    return "high" if HIGH_PRIORITY_RE.search(question or "") else "medium"


def make_subject(question: str, order: dict[str, Any] | None) -> str:
    if order:
        return f"{order['item']} ({order['order_id']}) - support request"[:140]
    cleaned = " ".join((question or "").split())
    return f"Support request - {cleaned[:105]}"[:140]


def make_description(question: str, order: dict[str, Any] | None) -> str:
    parts = [f"Customer request: {question.strip()}"]
    if order:
        tracking = order.get("tracking_number") or "not assigned"
        parts.append(
            "Order record:\n"
            f"Order ID: {order['order_id']}\n"
            f"Item: {order['item']}\n"
            f"Order status: {order['status']}\n"
            f"Payment status: {order['payment_status']}\n"
            f"Carrier: {order.get('carrier') or 'not assigned'}\n"
            f"Tracking number: {tracking}\n"
            f"Expected delivery: {order.get('expected_delivery') or 'not available'}"
        )
    return "\n\n".join(parts)[:4000]


def order_summary(order: dict[str, Any]) -> str:
    status = str(order["status"]).replace("_", " ")
    lines = [f"Order {order['order_id']} ({order['item']}) is currently {status}."]
    if order.get("delivered_at"):
        lines.append(f"Delivered on {order['delivered_at']} via {order.get('carrier') or 'the courier'}.")
    elif order.get("tracking_number"):
        lines.append(f"Carrier: {order.get('carrier')}. Tracking number: {order['tracking_number']}.")
    if order.get("expected_delivery") and not order.get("delivered_at"):
        lines.append(f"Expected delivery: {order['expected_delivery']}.")
    lines.append(f"Payment status: {order['payment_status']}. Order total: INR {order['amount_inr']}.")
    return " ".join(lines)


def draft_intro(draft: DraftTicket, order: dict[str, Any] | None) -> str:
    if order:
        return (
            f"I've created draft ticket {draft.id} for order {order['order_id']} ({order['item']}), "
            f"with {draft.priority} priority. It is pending human approval before it is submitted to the support team."
        )
    return (
        f"I've created draft ticket {draft.id} with {draft.priority} priority. "
        "It is pending human approval before it is submitted to the support team."
    )


def make_tools(api_base_url: str):
    base_url = api_base_url.rstrip("/")

    @tool
    def get_order_status(order_id: str) -> str:
        """Look up the status of a Haven Home order using an order ID such as ORD-1002."""
        normalized = (order_id or "").strip().upper()
        if not normalized:
            return json.dumps({"ok": False, "error": "order_id_required"})
        try:
            response = httpx.get(f"{base_url}/api/orders/{quote(normalized, safe='')}", timeout=15)
        except httpx.HTTPError as exc:
            return json.dumps({"ok": False, "error": "order_api_unreachable", "detail": str(exc)})
        if response.status_code == 404:
            return json.dumps({"ok": False, "error": "order_not_found", "order_id": normalized})
        if response.status_code >= 400:
            return json.dumps({"ok": False, "error": "order_api_error", "status_code": response.status_code})
        return json.dumps({"ok": True, "order": response.json()}, ensure_ascii=False)

    @tool
    def create_ticket_draft(
        subject: str,
        description: str,
        order_id: str = "",
        priority: str = "medium",
        customer_email: str = "",
    ) -> str:
        """Create a draft support ticket for a human to review. The draft is not a submitted ticket."""
        payload: dict[str, Any] = {
            "subject": subject,
            "description": description,
            "priority": priority if priority in {"low", "medium", "high"} else "medium",
        }
        if order_id.strip():
            payload["order_id"] = order_id.strip().upper()
        if customer_email.strip():
            payload["customer_email"] = customer_email.strip()
        try:
            response = httpx.post(f"{base_url}/api/tickets/drafts", json=payload, timeout=15)
        except httpx.HTTPError as exc:
            return json.dumps({"ok": False, "error": "ticket_api_unreachable", "detail": str(exc)})
        if response.status_code >= 400:
            detail = response.text[:300]
            return json.dumps(
                {"ok": False, "error": "ticket_api_error", "status_code": response.status_code, "detail": detail}
            )
        return json.dumps({"ok": True, "draft": response.json()}, ensure_ascii=False)

    return [get_order_status, create_ticket_draft]


class AgentService:
    def __init__(self, settings, rag: RAGService, agent_model: Any | None = None):
        self.settings = settings
        self.rag = rag
        self.tools = make_tools(settings.api_base_url)
        self.tool_map = {item.name: item for item in self.tools}
        self.agent_model = agent_model

    @property
    def provider(self) -> str:
        return self.rag.provider

    def _invoke_tool(self, name: str, arguments: dict[str, Any], calls: list[ToolCallInfo]) -> dict[str, Any]:
        if name not in self.tool_map:
            parsed = {"ok": False, "error": "unknown_tool", "tool": name}
            calls.append(ToolCallInfo(tool=name, arguments=arguments, result=parsed))
            return parsed
        try:
            raw = self.tool_map[name].invoke(arguments)
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(parsed, dict):
                parsed = {"ok": False, "error": "invalid_tool_response", "raw": str(raw)}
        except Exception as exc:
            parsed = {"ok": False, "error": "tool_execution_failed", "detail": str(exc)}
        calls.append(ToolCallInfo(tool=name, arguments=arguments, result=parsed))
        return parsed

    def _draft_args(self, question: str, order: dict[str, Any] | None, order_id: str | None) -> dict[str, Any]:
        args: dict[str, Any] = {
            "subject": make_subject(question, order),
            "description": make_description(question, order),
            "priority": ticket_priority(question),
        }
        if order_id:
            args["order_id"] = order_id
        if order and order.get("customer_email"):
            args["customer_email"] = order["customer_email"]
        return args

    def _draft_from_calls(self, calls: list[ToolCallInfo]) -> DraftTicket | None:
        for call in reversed(calls):
            if call.tool == "create_ticket_draft" and isinstance(call.result, dict) and call.result.get("ok"):
                try:
                    return DraftTicket(**call.result["draft"])
                except Exception:
                    return None
        return None

    def _order_from_calls(self, calls: list[ToolCallInfo]) -> dict[str, Any] | None:
        for call in reversed(calls):
            if call.tool == "get_order_status" and isinstance(call.result, dict) and call.result.get("ok"):
                order = call.result.get("order")
                if isinstance(order, dict):
                    return order
        return None

    def chat(self, question: str, prompt_version: str | None = None) -> AgentResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("Question cannot be empty")
        version = prompt_version or self.settings.prompt_version
        if version not in PROMPTS:
            raise ValueError(f"Unknown prompt version: {version}")
        started = time.perf_counter()
        contexts = self.rag.retrieve(question)
        if self.provider == "gemini":
            response = self._gemini_chat(question, contexts, version, started)
        else:
            response = self._offline_chat(question, contexts, version, started)
        response.latency_ms = int((time.perf_counter() - started) * 1000)
        response.provider = self.provider
        return response

    def _offline_chat(
        self,
        question: str,
        contexts: list[RetrievedContext],
        version: str,
        started: float,
    ) -> AgentResponse:
        calls: list[ToolCallInfo] = []
        order_id = extract_order_id(question)
        wants = wants_ticket(question)
        elapsed = lambda: int((time.perf_counter() - started) * 1000)

        if not order_id and not wants:
            result = self.rag.answer(question, version, contexts=contexts)
            return AgentResponse(
                answer=result.answer,
                refused=result.refused,
                citations=result.citations,
                provider=self.provider,
                prompt_version=version,
                latency_ms=elapsed(),
                fallback_used=result.fallback_used,
                draft=None,
                tool_calls=[],
            )

        order = None
        if order_id:
            parsed = self._invoke_tool("get_order_status", {"order_id": order_id}, calls)
            if parsed.get("ok") and isinstance(parsed.get("order"), dict):
                order = parsed["order"]

        if wants:
            if order_id and order is None:
                return AgentResponse(
                    answer=(
                        f"I couldn't find order {order_id} in the order system, so I did not create a ticket draft. "
                        "Please check the order ID and try again."
                    ),
                    refused=True,
                    citations=[],
                    provider=self.provider,
                    prompt_version=version,
                    latency_ms=elapsed(),
                    draft=None,
                    tool_calls=calls,
                )
            rag_result = self.rag.answer(question, version, contexts=contexts)
            args = self._draft_args(question, order, order_id)
            parsed = self._invoke_tool("create_ticket_draft", args, calls)
            if not parsed.get("ok"):
                return AgentResponse(
                    answer="I wasn't able to create a ticket draft because the ticket service returned an error. Please try again.",
                    refused=False,
                    citations=[],
                    provider=self.provider,
                    prompt_version=version,
                    latency_ms=elapsed(),
                    draft=None,
                    tool_calls=calls,
                )
            draft = DraftTicket(**parsed["draft"])
            intro = draft_intro(draft, order)
            if not rag_result.refused and rag_result.citations:
                answer = f"{rag_result.answer}\n\n{intro}"
                citations = rag_result.citations
            else:
                answer = intro
                citations = []
            return AgentResponse(
                answer=answer,
                refused=False,
                citations=citations,
                provider=self.provider,
                prompt_version=version,
                latency_ms=elapsed(),
                draft=draft,
                tool_calls=calls,
            )

        if order is None:
            return AgentResponse(
                answer=(
                    f"I couldn't find order {order_id} in the order system. Please check the order ID and try again."
                ),
                refused=True,
                citations=[],
                provider=self.provider,
                prompt_version=version,
                latency_ms=elapsed(),
                draft=None,
                tool_calls=calls,
            )
        return AgentResponse(
            answer=order_summary(order),
            refused=False,
            citations=[],
            provider=self.provider,
            prompt_version=version,
            latency_ms=elapsed(),
            draft=None,
            tool_calls=calls,
        )

    def _get_agent_model(self):
        if self.agent_model is None:
            from langchain_google_genai import ChatGoogleGenerativeAI

            self.agent_model = ChatGoogleGenerativeAI(
                model=self.settings.gemini_model,
                google_api_key=self.settings.gemini_api_key,
                temperature=0,
                max_output_tokens=700,
            )
        return self.agent_model

    def _gemini_chat(
        self,
        question: str,
        contexts: list[RetrievedContext],
        version: str,
        started: float,
    ) -> AgentResponse:
        calls: list[ToolCallInfo] = []
        order_id = extract_order_id(question)
        wants = wants_ticket(question)
        system_prompt = AGENT_SYSTEM_PROMPT.format(
            refusal=REFUSAL_TEXT,
            context=format_context(contexts),
        )
        messages: list[Any] = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
        bound = self._get_agent_model().bind_tools(self.tools)
        final_text = ""

        for _ in range(5):
            response = bound.invoke(messages)
            messages.append(response)
            tool_calls = getattr(response, "tool_calls", None) or []
            if not tool_calls:
                final_text = message_text(response)
                break
            for call in tool_calls:
                name = call.get("name", "")
                arguments = call.get("args") or {}
                if not isinstance(arguments, dict):
                    arguments = {}
                if name not in self.tool_map:
                    parsed = {"ok": False, "error": "unknown_tool", "tool": name}
                    calls.append(ToolCallInfo(tool=name, arguments=arguments, result=parsed))
                else:
                    parsed = self._invoke_tool(name, arguments, calls)
                messages.append(
                    ToolMessage(
                        content=json.dumps(parsed, ensure_ascii=False),
                        tool_call_id=call.get("id", ""),
                        name=name,
                    )
                )
        if not final_text and messages and isinstance(messages[-1], ToolMessage):
            final_text = ""

        if order_id and not any(call.tool == "get_order_status" for call in calls):
            self._invoke_tool("get_order_status", {"order_id": order_id}, calls)
        order = self._order_from_calls(calls)
        draft = self._draft_from_calls(calls)

        if wants and draft is None:
            if order_id and order is None:
                return AgentResponse(
                    answer=(
                        f"I couldn't find order {order_id} in the order system, so I did not create a ticket draft. "
                        "Please check the order ID and try again."
                    ),
                    refused=True,
                    citations=[],
                    provider=self.provider,
                    prompt_version=version,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    draft=None,
                    tool_calls=calls,
                )
            parsed = self._invoke_tool("create_ticket_draft", self._draft_args(question, order, order_id), calls)
            if parsed.get("ok"):
                draft = DraftTicket(**parsed["draft"])

        if draft is not None:
            cleaned_draft_text, draft_indices = sanitize_citations(final_text, len(contexts))
            draft_text_supported = (
                bool(draft_indices)
                and bool(final_text)
                and not is_refusal(final_text)
                and not unsupported_citations(cleaned_draft_text, contexts)
            )
            if draft_text_supported:
                if draft.id not in cleaned_draft_text:
                    cleaned_draft_text = (
                        f"{cleaned_draft_text.rstrip()}\n\n"
                        f"Draft ticket {draft.id} is pending human approval before submission."
                    )
                final_text = cleaned_draft_text
            else:
                extracted = extractive_answer(question, contexts)
                base = "" if extracted == REFUSAL_TEXT else extracted
                final_text = "\n\n".join(part for part in [base, draft_intro(draft, order)] if part)
            cleaned, indices = sanitize_citations(final_text, len(contexts))
            citations = [contexts[index - 1].citation() for index in indices]
            return AgentResponse(
                answer=cleaned,
                refused=False,
                citations=citations,
                provider=self.provider,
                prompt_version=version,
                latency_ms=int((time.perf_counter() - started) * 1000),
                draft=draft,
                tool_calls=calls,
            )

        if not final_text or is_refusal(final_text):
            return AgentResponse(
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                provider=self.provider,
                prompt_version=version,
                latency_ms=int((time.perf_counter() - started) * 1000),
                draft=None,
                tool_calls=calls,
            )

        if not contexts and order is None:
            return AgentResponse(
                answer=REFUSAL_TEXT,
                refused=True,
                citations=[],
                provider=self.provider,
                prompt_version=version,
                latency_ms=int((time.perf_counter() - started) * 1000),
                draft=None,
                tool_calls=calls,
            )

        cleaned, indices = sanitize_citations(final_text, len(contexts))
        if order is None and contexts:
            final = finalize_generated(question, final_text, contexts, fallback_allowed=True)
            return AgentResponse(
                answer=final.answer,
                refused=final.refused,
                citations=final.citations,
                provider=self.provider,
                prompt_version=version,
                latency_ms=int((time.perf_counter() - started) * 1000),
                fallback_used=final.fallback_used,
                draft=None,
                tool_calls=calls,
            )
        citations = [contexts[index - 1].citation() for index in indices]
        return AgentResponse(
            answer=cleaned,
            refused=False,
            citations=citations,
            provider=self.provider,
            prompt_version=version,
            latency_ms=int((time.perf_counter() - started) * 1000),
            draft=None,
            tool_calls=calls,
        )
