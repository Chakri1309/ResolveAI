import html
import json
import os
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = httpx.Timeout(180.0, connect=10.0)
BASE_DIR = Path(__file__).resolve().parent.parent
EXAMPLES = [
    ("Return window", "What is the return window?"),
    ("Descale the AeroBrew Pro", "How often should I descale the AeroBrew Pro?"),
    ("PureZone P2 timer", "What are the timer options on the PureZone P2?"),
    ("Claim a warranty", "How do I claim warranty?"),
    ("Track an order", "Where is my order ORD-1002?"),
    ("Escalate to a human", "My AeroBrew Pro arrived cracked. Please open a ticket for order ORD-1001."),
    ("Unknown topic", "Does the PureZone P2 emit ozone?"),
]


def request(method: str, path: str, **kwargs: Any) -> tuple[bool, Any]:
    try:
        response = httpx.request(method, f"{API_BASE_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError as exc:
        return False, f"Cannot reach the ResolveAI API at {API_BASE_URL}: {exc}"
    try:
        payload = response.json()
    except ValueError:
        payload = response.text
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else payload
        if isinstance(detail, list):
            detail = "; ".join(str(item.get("msg", item)) for item in detail)
        return False, f"API error {response.status_code}: {detail}"
    return True, payload


def flash(kind: str, text: str) -> None:
    st.session_state.flash_message = (kind, text)


def show_flash() -> None:
    message = st.session_state.pop("flash_message", None)
    if not message:
        return
    kind, text = message
    if kind == "success":
        st.success(text)
    elif kind == "warning":
        st.warning(text)
    else:
        st.error(text)


def pct(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value) * 100:.1f}%"


def metric_ms(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.0f} ms"


def render_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        st.caption("Nothing to show yet.")
        return
    cell_style = "padding:7px 12px;text-align:left;white-space:nowrap;border-bottom:1px solid rgba(128,128,128,0.25);"
    header_style = cell_style + "font-weight:600;"
    columns = list(rows[0])
    header = "".join(f"<th style='{header_style}'>{html.escape(str(column))}</th>" for column in columns)
    body = []
    for row in rows:
        cells = "".join(
            f"<td style='{cell_style}'>{html.escape('' if row.get(column) is None else str(row.get(column)))}</td>"
            for column in columns
        )
        body.append(f"<tr>{cells}</tr>")
    table = (
        "<div style='overflow-x:auto;border:1px solid rgba(128,128,128,0.35);border-radius:8px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.86rem;'>"
        f"<thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )
    st.markdown(table, unsafe_allow_html=True)


def render_assistant(payload: dict[str, Any]) -> None:
    refused = payload.get("refused")
    status = "Refused" if refused else "Answered"
    meta = [
        status,
        f"prompt {payload.get('prompt_version', 'n/a')}",
        f"{payload.get('latency_ms', 0)} ms",
    ]
    if payload.get("draft"):
        meta.append(f"draft {payload['draft']['id']} pending approval")
    st.caption(" · ".join(meta))
    if refused:
        st.warning(payload.get("answer", ""))
    else:
        st.markdown(payload.get("answer", ""))
    citations = payload.get("citations") or []
    if citations:
        with st.expander(f"Sources ({len(citations)})"):
            for citation in citations:
                st.markdown(
                    f"**[{citation['index']}] {citation['source']}** · page {citation['page']} "
                    f"· relevance {citation['score']:.2f}"
                )
                st.caption(citation["snippet"])
    tool_calls = payload.get("tool_calls") or []
    if tool_calls:
        with st.expander(f"Tool calls ({len(tool_calls)})"):
            for call in tool_calls:
                arguments = json.dumps(call.get("arguments", {}), ensure_ascii=False)
                st.markdown(f"`{call.get('tool', 'unknown')}` · arguments `{arguments}`")
                st.json(call.get("result", {}))
    draft = payload.get("draft")
    if draft:
        st.info(
            f"Ticket draft {draft['id']} is {draft['status'].replace('_', ' ')}. "
            "A support agent must approve it in the Tickets page before a ticket exists."
        )


def send_message(question: str, prompt_version: str) -> None:
    history = st.session_state.chat_history
    history.append({"role": "user", "content": question})
    with st.spinner("ResolveAI is checking the Haven Home documents..."):
        ok, payload = request(
            "POST",
            "/api/chat",
            json={"question": question, "prompt_version": prompt_version},
        )
    if not ok:
        payload = {
            "answer": str(payload),
            "refused": True,
            "citations": [],
            "tool_calls": [],
            "draft": None,
            "provider": "unavailable",
            "prompt_version": prompt_version,
            "latency_ms": 0,
        }
    history.append({"role": "assistant", "payload": payload})


def render_chat(health: dict[str, Any] | None, prompt_version: str) -> None:
    heading, action = st.columns([4, 1])
    heading.subheader("Chat")
    if action.button("Clear conversation", width="stretch"):
        st.session_state.chat_history = []
        st.rerun()
    st.caption(
        "Ask about Haven Home products, policies or an order ID such as ORD-1002. "
        "The agent can look up orders and draft tickets, but only a human can approve a ticket."
    )
    if health:
        st.caption(
            f"Engine: `{health['provider']}` · prompt `{prompt_version}` · "
            f"{health['documents']} documents · {health['chunks']} chunks"
        )
    history = st.session_state.chat_history
    if not history:
        st.info("No messages yet. Type a question below or pick an example from the sidebar.")
    for message in history:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                render_assistant(message["payload"])
    typed = st.chat_input("Ask about a product, policy or order...")
    queued = st.session_state.pop("queued_question", None)
    prompt = typed or queued
    if prompt:
        send_message(prompt, prompt_version)
        st.rerun()


def render_documents() -> None:
    st.subheader("Documents")
    st.caption("Upload product manuals, FAQs or policy documents. Files are parsed, chunked, embedded and indexed in ChromaDB.")
    with st.form("upload_form", clear_on_submit=True):
        columns = st.columns([3, 2])
        uploaded = columns[0].file_uploader("PDF, TXT or Markdown", type=["pdf", "txt", "md"])
        title = columns[1].text_input("Title (optional)", placeholder="Uses the heading when empty")
        submitted = st.form_submit_button("Upload and index")
    if submitted:
        if uploaded is None:
            flash("warning", "Choose a PDF, TXT or Markdown file first.")
            st.rerun()
        data = {"title": title.strip()} if title.strip() else {}
        with st.spinner("Parsing, chunking and embedding the document..."):
            ok, payload = request(
                "POST",
                "/api/documents/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream")},
                data=data,
            )
        if ok:
            flash("success", f"Indexed {payload['filename']} into {payload['chunks']} chunks from {payload['pages']} pages.")
        else:
            flash("error", str(payload))
        st.rerun()
    show_flash()
    ok, documents = request("GET", "/api/documents")
    if not ok:
        st.error(str(documents))
        return
    rows = [
        {
            "Title": document["title"],
            "File": document["filename"],
            "Type": document["file_type"],
            "Pages": document["pages"],
            "Chunks": document["chunks"],
            "Size (KB)": round(document["size_bytes"] / 1024, 1),
            "Uploaded": document["uploaded_at"],
        }
        for document in documents
    ]
    render_table(rows)
    if documents:
        st.markdown("##### Remove a document")
        options = {document["id"]: f"{document['title']} ({document['filename']})" for document in documents}
        selected = st.selectbox("Document", list(options), format_func=options.get)
        if st.button("Delete selected document"):
            with st.spinner("Removing the document and its embeddings..."):
                ok, payload = request("DELETE", f"/api/documents/{selected}")
            if ok:
                flash("success", f"Deleted {options[selected]} and its vectors.")
            else:
                flash("error", str(payload))
            st.rerun()


def render_tickets(reviewer: str) -> None:
    st.subheader("Tickets")
    st.caption(
        "The agent can only create ticket drafts. Approving a draft here is the single step that creates a real ticket "
        "in the ticket store."
    )
    show_flash()
    reviewer_ok = len(reviewer.strip()) >= 2
    if not reviewer_ok:
        st.warning("Enter a reviewer name of at least 2 characters in the sidebar before approving or rejecting drafts.")
    drafts_ok, drafts = request("GET", "/api/tickets/drafts")
    tickets_ok, tickets = request("GET", "/api/tickets")
    if not drafts_ok:
        st.error(str(drafts))
        return
    if not tickets_ok:
        st.error(str(tickets))
        return
    pending = [draft for draft in drafts if draft["status"] == "pending_approval"]
    st.markdown(f"#### Pending approval ({len(pending)})")
    if not pending:
        st.info("No drafts are waiting for review. Ask the agent in Chat to open a ticket to create one.")
    for draft in pending:
        with st.container(border=True):
            top_left, top_right = st.columns([4, 1])
            top_left.markdown(f"**{draft['subject']}**")
            top_right.markdown(f"`{draft['priority'].upper()} PRIORITY`")
            st.caption(
                f"{draft['id']} · order {draft.get('order_id') or 'none'} · "
                f"customer {draft.get('customer_email') or 'not provided'} · created {draft['created_at']}"
            )
            st.text(draft["description"])
            reason = st.text_input("Rejection reason (optional)", key=f"reason_{draft['id']}")
            approve_col, reject_col = st.columns(2)
            if approve_col.button(
                "Approve and create ticket",
                key=f"approve_{draft['id']}",
                type="primary",
                width="stretch",
                disabled=not reviewer_ok,
            ):
                ok, payload = request(
                    "POST",
                    f"/api/tickets/drafts/{draft['id']}/approve",
                    json={"reviewer": reviewer.strip()},
                )
                if ok:
                    flash("success", f"Approved {draft['id']}. Ticket {payload['id']} is now open.")
                else:
                    flash("error", str(payload))
                st.rerun()
            if reject_col.button(
                "Reject draft",
                key=f"reject_{draft['id']}",
                width="stretch",
                disabled=not reviewer_ok,
            ):
                ok, payload = request(
                    "POST",
                    f"/api/tickets/drafts/{draft['id']}/reject",
                    json={"reviewer": reviewer.strip(), "reason": reason.strip() or None},
                )
                if ok:
                    flash("success", f"Rejected draft {draft['id']}. No ticket was created.")
                else:
                    flash("error", str(payload))
                st.rerun()
    st.markdown(f"#### Approved tickets ({len(tickets)})")
    if tickets:
        ticket_rows = [
            {
                "Ticket": ticket["id"],
                "Draft": ticket["draft_id"],
                "Subject": ticket["subject"],
                "Order": ticket.get("order_id") or "",
                "Priority": ticket["priority"],
                "Status": ticket["status"],
                "Approved by": ticket["approved_by"],
                "Created": ticket["created_at"],
            }
            for ticket in tickets
        ]
        render_table(ticket_rows)
    else:
        st.info("No tickets exist yet. Tickets appear here only after a human approves a draft.")
    with st.expander(f"All drafts ({len(drafts)})"):
        if drafts:
            draft_rows = [
                {
                    "Draft": draft["id"],
                    "Subject": draft["subject"],
                    "Status": draft["status"],
                    "Order": draft.get("order_id") or "",
                    "Priority": draft["priority"],
                    "Reviewed by": draft.get("reviewed_by") or "",
                    "Rejection reason": draft.get("rejection_reason") or "",
                    "Ticket": draft.get("ticket_id") or "",
                    "Created": draft["created_at"],
                }
                for draft in drafts
            ]
            render_table(draft_rows)
        else:
            st.caption("No drafts have been created yet.")


def render_evaluation() -> None:
    st.subheader("Evaluation")
    comparison_path = BASE_DIR / "data" / "eval" / "results" / "comparison.json"
    report_path = BASE_DIR / "docs" / "EVALUATION.md"
    if not comparison_path.exists():
        st.info("No evaluation results found. Run `python scripts/run_eval.py --providers offline hf --prompts v1 v2`.")
        return
    try:
        comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read {comparison_path}: {exc}")
        return
    runs = comparison.get("runs", [])
    st.caption(
        f"Generated {comparison.get('generated_at', 'n/a')} · {len(runs)} runs · "
        f"retrieval k={comparison.get('settings', {}).get('retrieval_k', 'n/a')} · "
        f"embedding {comparison.get('settings', {}).get('embedding_model', 'n/a')}"
    )
    final_rows = []
    raw_rows = []
    for run in runs:
        metrics = run["metrics"]
        final = metrics["final"]
        raw = metrics["raw"]
        final_rows.append(
            {
                "Engine": run["model"],
                "Prompt": run["prompt_version"],
                "Hit@k": pct(metrics["retrieval"]["hit_rate"]),
                "MRR": f"{metrics['retrieval']['mrr']:.3f}",
                "Answer rate": pct(final["answer_rate"]),
                "Correct refusals": pct(final["correct_refusal_rate"]),
                "Fully correct": pct(final["full_correct_rate"]),
                "Faithfulness": pct(final["faithfulness"]),
                "Hallucinations": final["hallucination_count"],
                "Fallbacks": final["fallback_count"],
                "Latency p50": metric_ms(metrics["latency_ms"]["p50"]),
                "Latency p95": metric_ms(metrics["latency_ms"]["p95"]),
            }
        )
        raw_rows.append(
            {
                "Engine": run["model"],
                "Prompt": run["prompt_version"],
                "Raw non-refusals": f"{raw['non_refusals']}/{metrics['questions']}",
                "Raw citation adherence": pct(raw["citation_adherence"]),
                "Raw supported rate": pct(raw["supported_rate"]),
                "Raw refusal accuracy": pct(raw["refusal_accuracy"]),
                "Raw false refusals": pct(raw["false_refusal_rate"]),
                "Raw fully correct": pct(raw["full_correct_rate"]),
                "Raw hallucinations": raw["hallucination_count"],
            }
        )
    st.markdown("#### Final system metrics")
    render_table(final_rows)
    st.markdown("#### Raw model diagnostics (before guardrails)")
    render_table(raw_rows)
    offline_runs = [run for run in runs if run["provider"] == "offline"]
    if offline_runs:
        st.info(
            "The offline engine is a deterministic extractive fallback. It ignores the prompt text, so its v1 and v2 "
            "results are identical by design. The Hugging Face and Gemini runs show how prompt wording changes raw "
            "model behaviour while the citation guardrail keeps final answers grounded."
        )
    if report_path.exists():
        with st.expander("Full evaluation report (docs/EVALUATION.md)"):
            st.markdown(report_path.read_text(encoding="utf-8"))


def main() -> None:
    st.set_page_config(page_title="ResolveAI | Haven Home Support", page_icon=":speech_balloon:", layout="wide")
    st.title("ResolveAI")
    st.caption("RAG customer support agent for Haven Home · cited answers · REST order lookup · human-approved tickets")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    with st.sidebar:
        st.header("Workspace")
        if "nav_page" not in st.session_state:
            st.session_state.nav_page = "Chat"
        page = st.radio("Page", ["Chat", "Documents", "Tickets", "Evaluation"], key="nav_page", label_visibility="collapsed")
        st.divider()
        st.subheader("Settings")
        reviewer = st.text_input("Reviewer name", value="support.lead")
        prompt_version = st.selectbox("Prompt version", ["v2", "v1"], index=0)
        st.divider()
        st.subheader("System status")
        health_ok, health_payload = request("GET", "/health")
        health = health_payload if health_ok else None
        if health:
            st.success(f"API online · {health['provider']} engine")
            st.caption(
                f"{health['documents']} documents · {health['chunks']} chunks · "
                f"{health['embedding_model'].split('/')[-1]}"
            )
            if health["provider"] == "offline":
                st.caption("Offline extractive fallback. Set GEMINI_API_KEY and restart the API for Gemini generation.")
        else:
            st.error("API offline")
            st.caption(str(health_payload))
            st.code("uvicorn app.main:app --port 8000", language="powershell")
        st.divider()
        st.subheader("Example questions")
        for label, question in EXAMPLES:
            if st.button(label, key=f"example_{label}", width="stretch"):
                st.session_state.queued_question = question
                st.session_state.nav_page = "Chat"
                st.rerun()
    if page == "Chat":
        render_chat(health, prompt_version)
    elif page == "Documents":
        render_documents()
    elif page == "Tickets":
        render_tickets(reviewer)
    else:
        render_evaluation()


main()
