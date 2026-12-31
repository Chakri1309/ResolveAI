import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import Settings
from app.llm import (
    FinalAnswer,
    cited_units,
    content_tokens,
    finalize_generated,
    is_refusal,
    numeric_support,
    sanitize_citations,
    support_ratio,
    unsupported_citations,
)
from app.prompts import REFUSAL_TEXT
from app.rag import RAGService


def load_questions(path: Path) -> list[dict[str, Any]]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("The evaluation questions file must contain a non-empty list")
    required = {"id", "question", "answerable", "category", "expected_sources", "keyword_groups"}
    for item in items:
        missing = required - set(item)
        if missing:
            raise ValueError(f"Question {item.get('id', '?')} is missing fields: {sorted(missing)}")
        if item["answerable"] and not item["expected_sources"]:
            raise ValueError(f"Answerable question {item['id']} has no expected_sources")
        if item["answerable"] and not item["keyword_groups"]:
            raise ValueError(f"Answerable question {item['id']} has no keyword_groups")
    return items


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[int(position)])
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def keyword_results(answer: str, groups: list[list[str]]) -> dict[str, Any]:
    normalized = " ".join((answer or "").lower().split())
    hits = []
    for group in groups:
        hits.append(any(alternative.lower() in normalized for alternative in group))
    recall = sum(hits) / len(hits) if hits else 0.0
    return {"hits": hits, "recall": round(recall, 4), "full": bool(hits) and all(hits)}


def grounding(answer: str, contexts: list[Any], threshold: float = 0.5) -> dict[str, Any]:
    total = 0
    cited = 0
    supported = 0
    details = []
    for text, index in cited_units(answer or ""):
        if not content_tokens(text):
            continue
        total += 1
        ratio = 0.0
        numbers_ok = False
        valid_index = index is not None and 1 <= index <= len(contexts)
        if valid_index:
            cited += 1
            cited_text = contexts[index - 1].text
            ratio = support_ratio(text, cited_text)
            numbers_ok = numeric_support(text, cited_text)
            if ratio >= threshold and numbers_ok:
                supported += 1
        details.append(
            {
                "citation": index,
                "valid": valid_index,
                "support": round(ratio, 4),
                "numbers_supported": numbers_ok,
                "text": text[:240],
            }
        )
    coverage = cited / total if total else 0.0
    faithfulness = supported / total if total else 0.0
    return {
        "units": total,
        "cited_units": cited,
        "supported_units": supported,
        "citation_coverage": round(coverage, 4),
        "faithfulness": round(faithfulness, 4),
        "details": details,
    }


def raw_diagnostics(raw: str, contexts: list[Any]) -> dict[str, Any]:
    refused = is_refusal(raw)
    if refused:
        return {"refused": True, "valid_citation": False, "supported": False, "problems": []}
    cleaned, indices = sanitize_citations(raw, len(contexts))
    problems = unsupported_citations(cleaned, contexts) if indices else ["uncited"]
    supported = bool(indices) and not problems
    return {
        "refused": False,
        "valid_citation": bool(indices),
        "supported": supported,
        "problems": problems,
    }


def evaluate_question(rag: RAGService, item: dict[str, Any], prompt_version: str) -> dict[str, Any]:
    question = item["question"]
    retrieval_started = datetime.now(timezone.utc)
    contexts = rag.retrieve(question)
    retrieval_ms = (datetime.now(timezone.utc) - retrieval_started).total_seconds() * 1000

    generation_started = datetime.now(timezone.utc)
    if contexts:
        raw = rag.engine.generate(question, contexts, prompt_version)
        final = finalize_generated(question, raw, contexts)
    else:
        raw = REFUSAL_TEXT
        final = FinalAnswer(answer=REFUSAL_TEXT, refused=True, citations=[], fallback_used=False)
    generation_ms = (datetime.now(timezone.utc) - generation_started).total_seconds() * 1000
    latency_ms = retrieval_ms + generation_ms

    sources = [context.source for context in contexts]
    pages = [context.page for context in contexts]
    expected = item["expected_sources"]
    if item["answerable"]:
        rank = next((position + 1 for position, source in enumerate(sources) if source in expected), None)
        retrieval = {
            "hit": rank is not None,
            "mrr": round(1.0 / rank, 4) if rank else 0.0,
            "recall": round(len(set(expected) & set(sources)) / len(expected), 4),
            "rank": rank,
        }
    else:
        retrieval = {"hit": None, "mrr": None, "recall": None, "rank": None}
    retrieval.update(
        {
            "sources": sources,
            "pages": pages,
            "context_count": len(contexts),
            "latency_ms": round(retrieval_ms, 1),
        }
    )

    answer = final.answer
    refused = final.refused
    if item["answerable"]:
        keywords = keyword_results(answer, item["keyword_groups"]) if not refused else {"hits": [], "recall": 0.0, "full": False}
        full_correct = (not refused) and keywords["full"]
        keyword_recall = keywords["recall"] if not refused else 0.0
    else:
        keywords = None
        full_correct = False
        keyword_recall = None

    ground = grounding(answer, contexts) if not refused else None
    hallucinated = False
    if not refused:
        if not item["answerable"] or ground is None or ground["units"] == 0 or ground["supported_units"] < ground["units"]:
            hallucinated = True

    final_record = {
        "answer": answer,
        "refused": refused,
        "citations": [citation.model_dump() for citation in final.citations],
        "fallback_used": final.fallback_used,
        "keywords": keywords,
        "keyword_recall": keyword_recall,
        "full_correct": full_correct,
        "grounding": ground,
        "hallucinated": hallucinated,
        "latency_ms": round(latency_ms, 1),
    }

    raw_info = raw_diagnostics(raw, contexts)
    if item["answerable"]:
        raw_keywords = (
            keyword_results(raw, item["keyword_groups"])
            if not raw_info["refused"]
            else {"hits": [], "recall": 0.0, "full": False}
        )
        raw_full_correct = (not raw_info["refused"]) and raw_info["supported"] and raw_keywords["full"]
    else:
        raw_keywords = None
        raw_full_correct = False
    raw_hallucinated = False
    if not raw_info["refused"]:
        if not item["answerable"] or not raw_info["supported"]:
            raw_hallucinated = True
    raw_record = {
        "answer": raw,
        "refused": raw_info["refused"],
        "valid_citation": raw_info["valid_citation"],
        "supported": raw_info["supported"],
        "problems": raw_info["problems"],
        "keywords": raw_keywords,
        "full_correct": raw_full_correct,
        "hallucinated": raw_hallucinated,
    }

    return {
        "id": item["id"],
        "question": question,
        "category": item["category"],
        "answerable": item["answerable"],
        "expected_sources": expected,
        "reference_answer": item.get("reference_answer", ""),
        "prompt_version": prompt_version,
        "retrieval": retrieval,
        "final": final_record,
        "raw": raw_record,
        "latency_ms": round(latency_ms, 1),
    }


def aggregate(items: list[dict[str, Any]], provider: str, model: str, prompt_version: str, retrieval_k: int) -> dict[str, Any]:
    answerable = [item for item in items if item["answerable"]]
    unanswerable = [item for item in items if not item["answerable"]]
    answered_answerable = [item for item in answerable if not item["final"]["refused"]]
    refused_unanswerable = [item for item in unanswerable if item["final"]["refused"]]
    full_correct = [item for item in answerable if item["final"]["full_correct"]]

    hits = [item["retrieval"]["hit"] for item in answerable]
    mrrs = [item["retrieval"]["mrr"] for item in answerable]
    recalls = [item["retrieval"]["recall"] for item in answerable]
    context_counts = [item["retrieval"]["context_count"] for item in items]

    units = sum(item["final"]["grounding"]["units"] for item in items if item["final"]["grounding"])
    cited_units_count = sum(item["final"]["grounding"]["cited_units"] for item in items if item["final"]["grounding"])
    supported_units = sum(item["final"]["grounding"]["supported_units"] for item in items if item["final"]["grounding"])
    hallucinated = [item for item in items if item["final"]["hallucinated"]]
    fallback_count = sum(1 for item in items if item["final"]["fallback_used"])

    raw_non_refusals = [item for item in items if not item["raw"]["refused"]]
    raw_valid_citations = sum(1 for item in raw_non_refusals if item["raw"]["valid_citation"])
    raw_supported = [item for item in raw_non_refusals if item["raw"]["supported"]]
    raw_refused_unanswerable = sum(1 for item in unanswerable if item["raw"]["refused"])
    raw_refused_answerable = sum(1 for item in answerable if item["raw"]["refused"])
    raw_full_correct = sum(1 for item in answerable if item["raw"]["full_correct"])
    raw_hallucinated = [item for item in items if item["raw"]["hallucinated"]]

    latencies = [item["latency_ms"] for item in items]
    retrieval_latencies = [item["retrieval"]["latency_ms"] for item in items]

    categories: dict[str, dict[str, Any]] = {}
    for item in items:
        bucket = categories.setdefault(
            item["category"],
            {"n": 0, "answerable": 0, "answered": 0, "full_correct": 0, "refused": 0},
        )
        bucket["n"] += 1
        if item["answerable"]:
            bucket["answerable"] += 1
            if not item["final"]["refused"]:
                bucket["answered"] += 1
            if item["final"]["full_correct"]:
                bucket["full_correct"] += 1
        if item["final"]["refused"]:
            bucket["refused"] += 1
    for bucket in categories.values():
        if bucket["answerable"]:
            bucket["full_correct_rate"] = round(bucket["full_correct"] / bucket["answerable"], 4)
            bucket["answer_rate"] = round(bucket["answered"] / bucket["answerable"], 4)
        else:
            bucket["full_correct_rate"] = None
            bucket["answer_rate"] = None
            bucket["refusal_rate"] = round(bucket["refused"] / bucket["n"], 4) if bucket["n"] else 0.0

    answerable_count = len(answerable)
    unanswerable_count = len(unanswerable)
    total = len(items)

    return {
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "questions": total,
        "answerable_questions": answerable_count,
        "unanswerable_questions": unanswerable_count,
        "retrieval_k": retrieval_k,
        "retrieval": {
            "hit_rate": round(sum(1 for value in hits if value) / answerable_count, 4) if answerable_count else 0.0,
            "mrr": round(sum(mrrs) / answerable_count, 4) if answerable_count else 0.0,
            "recall": round(sum(recalls) / answerable_count, 4) if answerable_count else 0.0,
            "mean_contexts": round(sum(context_counts) / total, 2) if total else 0.0,
        },
        "final": {
            "answered_answerable": len(answered_answerable),
            "answer_rate": round(len(answered_answerable) / answerable_count, 4) if answerable_count else 0.0,
            "false_refusal_rate": round(1 - len(answered_answerable) / answerable_count, 4) if answerable_count else 0.0,
            "correct_refusals": len(refused_unanswerable),
            "correct_refusal_rate": round(len(refused_unanswerable) / unanswerable_count, 4) if unanswerable_count else 0.0,
            "full_correct": len(full_correct),
            "full_correct_rate": round(len(full_correct) / answerable_count, 4) if answerable_count else 0.0,
            "keyword_recall": round(
                sum(item["final"]["keyword_recall"] for item in answerable) / answerable_count, 4
            ) if answerable_count else 0.0,
            "decision_accuracy": round((len(answered_answerable) + len(refused_unanswerable)) / total, 4) if total else 0.0,
            "grounding_units": units,
            "cited_units": cited_units_count,
            "supported_units": supported_units,
            "faithfulness": round(supported_units / units, 4) if units else 1.0,
            "citation_coverage": round(cited_units_count / units, 4) if units else 1.0,
            "hallucination_count": len(hallucinated),
            "hallucination_rate": round(len(hallucinated) / total, 4) if total else 0.0,
            "fallback_count": fallback_count,
            "fallback_rate": round(fallback_count / total, 4) if total else 0.0,
        },
        "raw": {
            "non_refusals": len(raw_non_refusals),
            "valid_citations": raw_valid_citations,
            "citation_adherence": round(raw_valid_citations / len(raw_non_refusals), 4) if raw_non_refusals else 0.0,
            "supported_non_refusals": len(raw_supported),
            "supported_rate": round(len(raw_supported) / len(raw_non_refusals), 4) if raw_non_refusals else 0.0,
            "full_correct": raw_full_correct,
            "full_correct_rate": round(raw_full_correct / answerable_count, 4) if answerable_count else 0.0,
            "refusal_accuracy": round(raw_refused_unanswerable / unanswerable_count, 4) if unanswerable_count else 0.0,
            "false_refusal_rate": round(raw_refused_answerable / answerable_count, 4) if answerable_count else 0.0,
            "hallucination_count": len(raw_hallucinated),
            "hallucination_rate": round(len(raw_hallucinated) / total, 4) if total else 0.0,
        },
        "latency_ms": {
            "retrieval_mean": round(sum(retrieval_latencies) / len(retrieval_latencies), 1) if retrieval_latencies else 0.0,
            "mean": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "p50": round(percentile(latencies, 0.5), 1),
            "p95": round(percentile(latencies, 0.95), 1),
            "max": round(max(latencies), 1) if latencies else 0.0,
        },
        "categories": categories,
    }


def run_prompt_evaluation(
    rag: RAGService,
    questions: list[dict[str, Any]],
    prompt_version: str,
    provider: str,
    model: str,
    progress: bool = True,
) -> dict[str, Any]:
    items = []
    rag.retrieve("warm up")
    if hasattr(rag.engine, "_load"):
        rag.engine._load()
    for index, item in enumerate(questions, start=1):
        record = evaluate_question(rag, item, prompt_version)
        items.append(record)
        if progress:
            status = "REFUSED" if record["final"]["refused"] else (
                "CORRECT" if record["final"]["full_correct"] else ("WRONG" if record["answerable"] else "HALLUCINATED")
            )
            print(
                f"[{provider}/{prompt_version}] {index:02d}/{len(questions)} {item['id']} {status} "
                f"{record['latency_ms']:.0f} ms",
                flush=True,
            )
    metrics = aggregate(items, provider, model, prompt_version, rag.settings.retrieval_k)
    return {
        "provider": provider,
        "model": model,
        "prompt_version": prompt_version,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": metrics,
        "items": items,
    }


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.0f} ms"


def fmt_delta(new: float | None, old: float | None, points: bool = True) -> str:
    if new is None or old is None:
        return "n/a"
    if points:
        delta = (new - old) * 100
        sign = "+" if delta >= 0 else ""
        return f"{sign}{delta:.1f} pts"
    delta = new - old
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.0f} ms"


def render_markdown(runs: list[dict[str, Any]], questions: list[dict[str, Any]], retrieval_k: int) -> str:
    answerable = sum(1 for item in questions if item["answerable"])
    unanswerable = len(questions) - answerable
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = []
    add = lines.append

    add("# ResolveAI Evaluation Report")
    add("")
    add(f"Generated: {generated}")
    add("")
    add(
        f"Dataset: **{len(questions)} questions** ({answerable} answerable, {unanswerable} unanswerable) "
        f"against the 6 Haven Home PDFs, retrieval `k={retrieval_k}`."
    )
    add("")

    add("## Metric definitions")
    add("")
    add("- **Retrieval hit rate / MRR / recall** are computed on answerable questions only. A retrieval counts as a hit when an expected source appears in the top-k contexts; MRR uses the rank of the first expected source.")
    add("- **Answered (answerable)** is the share of answerable questions that received a non-refusal answer. **Correct refusals** is the share of unanswerable questions answered with the standard refusal.")
    add("- **Fully correct** requires a non-refused answer that contains every expected fact group (keywords or accepted alternatives). **Keyword recall** averages fact-group coverage, counting refusals as 0.")
    add("- **Faithfulness / citation coverage** check every cited sentence against its cited context using content-token overlap (supported if at least 50% of content tokens appear in the cited chunk).")
    add("- **Hallucination rate** counts questions whose final answer is non-refused and either lacks full citation support or answers an unanswerable question.")
    add("- **Guardrail fallback rate** counts questions where an LLM answer was rejected (refusal, missing citation or unsupported citation) and replaced by the extractive guardrail answer or refusal.")
    add("- **Raw LLM diagnostics** measure the model output before guardrails: citation adherence is the share of raw non-refusal answers with at least one valid citation, supported rate is the share of raw non-refusal answers fully supported by their cited context, and raw hallucination counts ungrounded or unanswerable non-refusal answers.")
    add("- **Latency** is end-to-end retrieval plus generation per question on the evaluation machine, after a warm-up call.")
    add("")

    add("## Final system metrics")
    add("")
    add("| Engine | Prompt | Hit@k | MRR | Answer rate | False refusals | Correct refusals | Fully correct | Keyword recall | Decision accuracy |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        m = run["metrics"]
        add(
            f"| `{run['model']}` | {run['prompt_version']} | {fmt_pct(m['retrieval']['hit_rate'])} | "
            f"{m['retrieval']['mrr']:.3f} | {fmt_pct(m['final']['answer_rate'])} | {fmt_pct(m['final']['false_refusal_rate'])} | "
            f"{fmt_pct(m['final']['correct_refusal_rate'])} | {fmt_pct(m['final']['full_correct_rate'])} | "
            f"{fmt_pct(m['final']['keyword_recall'])} | {fmt_pct(m['final']['decision_accuracy'])} |"
        )
    add("")
    add("| Engine | Prompt | Faithfulness | Citation coverage | Hallucinations | Guardrail fallbacks | Latency mean | Latency p50 | Latency p95 |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        m = run["metrics"]
        add(
            f"| `{run['model']}` | {run['prompt_version']} | {fmt_pct(m['final']['faithfulness'])} | "
            f"{fmt_pct(m['final']['citation_coverage'])} | {m['final']['hallucination_count']} ({fmt_pct(m['final']['hallucination_rate'])}) | "
            f"{fmt_pct(m['final']['fallback_rate'])} | {fmt_ms(m['latency_ms']['mean'])} | {fmt_ms(m['latency_ms']['p50'])} | "
            f"{fmt_ms(m['latency_ms']['p95'])} |"
        )
    add("")

    add("## Prompt comparison (v1 vs v2)")
    add("")
    engines: list[str] = []
    for run in runs:
        if run["model"] not in engines:
            engines.append(run["model"])
    for engine in engines:
        by_prompt = {run["prompt_version"]: run["metrics"] for run in runs if run["model"] == engine}
        if "v1" not in by_prompt or "v2" not in by_prompt:
            continue
        v1 = by_prompt["v1"]
        v2 = by_prompt["v2"]
        add(f"### `{engine}`")
        add("")
        rows = [
            ("Answer rate (answerable)", v1["final"]["answer_rate"], v2["final"]["answer_rate"], True),
            ("False refusal rate (answerable)", v1["final"]["false_refusal_rate"], v2["final"]["false_refusal_rate"], True),
            ("Correct refusal rate (unanswerable)", v1["final"]["correct_refusal_rate"], v2["final"]["correct_refusal_rate"], True),
            ("Fully correct rate (answerable)", v1["final"]["full_correct_rate"], v2["final"]["full_correct_rate"], True),
            ("Faithfulness", v1["final"]["faithfulness"], v2["final"]["faithfulness"], True),
            ("Hallucination rate", v1["final"]["hallucination_rate"], v2["final"]["hallucination_rate"], True),
            ("Guardrail fallback rate", v1["final"]["fallback_rate"], v2["final"]["fallback_rate"], True),
            ("Raw refusal rate (unanswerable)", v1["raw"]["refusal_accuracy"], v2["raw"]["refusal_accuracy"], True),
            ("Raw false refusal rate (answerable)", v1["raw"]["false_refusal_rate"], v2["raw"]["false_refusal_rate"], True),
            ("Raw citation adherence", v1["raw"]["citation_adherence"], v2["raw"]["citation_adherence"], True),
            ("Raw supported answer rate", v1["raw"]["supported_rate"], v2["raw"]["supported_rate"], True),
            ("Raw full-correct rate (answerable)", v1["raw"]["full_correct_rate"], v2["raw"]["full_correct_rate"], True),
            ("Raw hallucination rate", v1["raw"]["hallucination_rate"], v2["raw"]["hallucination_rate"], True),
            ("Latency mean", v1["latency_ms"]["mean"], v2["latency_ms"]["mean"], False),
            ("Latency p95", v1["latency_ms"]["p95"], v2["latency_ms"]["p95"], False),
        ]
        add("| Metric | v1 | v2 | Change (v2 - v1) |")
        add("|---|---:|---:|---:|")
        for label, old, new, points in rows:
            left = fmt_pct(old) if points else fmt_ms(old)
            right = fmt_pct(new) if points else fmt_ms(new)
            change = fmt_delta(new, old, points)
            add(f"| {label} | {left} | {right} | {change} |")
        add("")
        if by_prompt["v1"]["provider"] == "offline":
            add("The offline engine is deterministic and extractive; it does not read the prompt, so v1 and v2 are identical by design. Raw rows mirror the final system.")
            add("")

    add("## Raw LLM diagnostics (before guardrails)")
    add("")
    add("| Engine | Prompt | Raw non-refusals | Raw citation adherence | Raw supported rate | Raw refusal accuracy | Raw false refusals | Raw fully correct | Raw hallucinations |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for run in runs:
        if run["provider"] == "offline":
            continue
        m = run["metrics"]
        add(
            f"| `{run['model']}` | {run['prompt_version']} | {m['raw']['non_refusals']}/{m['questions']} | "
            f"{fmt_pct(m['raw']['citation_adherence'])} | {fmt_pct(m['raw']['supported_rate'])} | "
            f"{fmt_pct(m['raw']['refusal_accuracy'])} | {fmt_pct(m['raw']['false_refusal_rate'])} | "
            f"{fmt_pct(m['raw']['full_correct_rate'])} | {m['raw']['hallucination_count']} ({fmt_pct(m['raw']['hallucination_rate'])}) |"
        )
    add("")

    add("## Breakdown by category")
    add("")
    add("| Engine | Prompt | Category | Questions | Answered | Fully correct | Rate | Refused |")
    add("|---|---|---|---:|---:|---:|---:|---:|")
    for run in runs:
        for category, bucket in run["metrics"]["categories"].items():
            rate_value = bucket.get("full_correct_rate") if bucket["answerable"] else bucket.get("refusal_rate")
            rate_label = "full correct" if bucket["answerable"] else "refused"
            add(
                f"| `{run['model']}` | {run['prompt_version']} | {category} | {bucket['n']} | {bucket['answered']} | "
                f"{bucket['full_correct']} | {fmt_pct(rate_value)} ({rate_label}) | {bucket['refused']} |"
            )
    add("")

    add("## Final-answer misses")
    add("")
    for run in runs:
        misses = []
        for item in run["items"]:
            if item["final"]["hallucinated"]:
                misses.append((item, "hallucinated"))
            elif item["answerable"] and item["final"]["refused"]:
                misses.append((item, "false refusal"))
            elif item["answerable"] and not item["final"]["full_correct"]:
                misses.append((item, "incomplete / incorrect"))
        add(f"### `{run['model']}` / {run['prompt_version']} ({len(misses)} misses)")
        add("")
        if not misses:
            add("No final-answer misses.")
        else:
            add("| ID | Question | Status | Answer |")
            add("|---|---|---|---|")
            for item, status in misses[:15]:
                snippet = " ".join(item["final"]["answer"].split())[:180].replace("|", "\\|")
                question = item["question"].replace("|", "\\|")
                add(f"| {item['id']} | {question} | {status} | {snippet} |")
            if len(misses) > 15:
                add(f"| ... | {len(misses) - 15} more | | |")
        add("")

    add("## Notes and limitations")
    add("")
    add("- Automatic faithfulness uses lexical support (content-token overlap), not an NLI model or human review. It is deterministic and reproducible, but paraphrases with new vocabulary can be marked unsupported.")
    add("- The offline engine is a conservative extractive fallback for environments without an LLM key. It requires every content term of the question to appear in the retrieved context, so false refusals are expected on paraphrased questions.")
    add("- Gemini results depend on the API key, model version and network latency; rerun `python scripts/run_eval.py --providers gemini --prompts v1 v2` to refresh this report.")
    add("- Latency was measured on the same machine as the evaluation run and excludes UI overhead.")
    add("")
    return "\n".join(lines)


def write_reports(
    runs: list[dict[str, Any]],
    questions: list[dict[str, Any]],
    settings: Settings,
    results_dir: Path,
    docs_path: Path | None,
) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        payload = {key: value for key, value in run.items() if key != "items"}
        payload["settings"] = {
            "embedding_model": settings.embedding_model,
            "retrieval_k": settings.retrieval_k,
            "min_relevance": settings.min_relevance,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        }
        target = results_dir / f"{run['provider']}_{run['prompt_version']}.json"
        target.write_text(json.dumps({"summary": payload, "items": run["items"]}, indent=2, ensure_ascii=False), encoding="utf-8")
    comparison_target = results_dir / "comparison.json"
    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "embedding_model": settings.embedding_model,
            "retrieval_k": settings.retrieval_k,
            "min_relevance": settings.min_relevance,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "runs": [
            {
                "provider": run["provider"],
                "model": run["model"],
                "prompt_version": run["prompt_version"],
                "generated_at": run["generated_at"],
                "metrics": run["metrics"],
            }
            for run in runs
        ],
    }
    comparison_target.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    if docs_path is not None:
        docs_path = Path(docs_path)
        docs_path.parent.mkdir(parents=True, exist_ok=True)
        docs_path.write_text(render_markdown(runs, questions, settings.retrieval_k), encoding="utf-8")
    return comparison_target


def provider_model_label(settings: Settings, provider: str) -> str:
    if provider == "offline":
        return "offline extractive"
    if provider == "hf":
        return f"hf:{settings.hf_model.split('/')[-1]}"
    if provider == "gemini":
        return f"gemini:{settings.gemini_model}"
    return provider
