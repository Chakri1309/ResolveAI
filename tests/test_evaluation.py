import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import make_settings

from app.config import BASE_DIR, Settings
from app.evaluation import (
    aggregate,
    evaluate_question,
    fmt_delta,
    fmt_ms,
    fmt_pct,
    grounding,
    keyword_results,
    load_questions,
    percentile,
    provider_model_label,
    render_markdown,
    run_prompt_evaluation,
    write_reports,
)
from app.prompts import REFUSAL_TEXT
from app.schemas import RetrievedContext

QUESTIONS_PATH = BASE_DIR / "data" / "eval" / "questions.json"
SEED_FILES = {
    "aerobrew_pro_user_manual.pdf",
    "faqs.pdf",
    "purezone_p2_user_manual.pdf",
    "returns_and_refunds_policy.pdf",
    "shipping_policy.pdf",
    "warranty_policy.pdf",
}


def make_context(index: int, text: str, source: str, page: int = 1, score: float = 0.9) -> RetrievedContext:
    return RetrievedContext(
        index=index,
        source=source,
        page=page,
        chunk_index=index - 1,
        score=score,
        text=text,
        doc_id="doc_test",
    )


RETURN_CONTEXT = make_context(
    1,
    "You may request a return within 30 calendar days of delivery. "
    "The 30-day window starts on the date the parcel is marked delivered by the courier.",
    "returns_and_refunds_policy.pdf",
)
FILTER_CONTEXT = make_context(
    2,
    "Opened or used PureZone HEPA and carbon filters cannot be returned.",
    "faqs.pdf",
    page=3,
    score=0.72,
)


def test_evaluation_dataset_is_valid():
    questions = load_questions(QUESTIONS_PATH)
    assert len(questions) == 45
    assert len({item["id"] for item in questions}) == 45
    assert [item["id"] for item in questions] == [f"Q{index:02d}" for index in range(1, 46)]
    answerable = [item for item in questions if item["answerable"]]
    unanswerable = [item for item in questions if not item["answerable"]]
    assert len(answerable) == 34
    assert len(unanswerable) == 11
    categories = {item["category"] for item in questions}
    assert categories == {"product_manual", "warranty", "policy", "unanswerable"}
    for item in answerable:
        assert item["question"].strip().endswith("?")
        assert set(item["expected_sources"]) <= SEED_FILES
        assert item["keyword_groups"]
        assert all(group and all(term.strip() for term in group) for group in item["keyword_groups"])
        assert item["reference_answer"]
    for item in unanswerable:
        assert item["category"] == "unanswerable"
        assert item["expected_sources"] == []
        assert item["keyword_groups"] == []
        assert item["question"].strip().endswith("?")
    assert len({item["question"].lower() for item in questions}) == 45


def test_load_questions_rejects_malformed_files(tmp_path):
    def write(name, payload):
        target = tmp_path / name
        target.write_text(json.dumps(payload), encoding="utf-8")
        return target

    with pytest.raises(ValueError):
        load_questions(write("empty.json", []))
    with pytest.raises(ValueError):
        load_questions(write("missing.json", [{"id": "Q1", "question": "Q?", "answerable": True}]))
    with pytest.raises(ValueError):
        load_questions(
            write(
                "no_sources.json",
                [
                    {
                        "id": "Q1",
                        "question": "Q?",
                        "answerable": True,
                        "category": "policy",
                        "expected_sources": [],
                        "keyword_groups": [["a"]],
                    }
                ],
            )
        )
    with pytest.raises(ValueError):
        load_questions(
            write(
                "no_keywords.json",
                [
                    {
                        "id": "Q1",
                        "question": "Q?",
                        "answerable": True,
                        "category": "policy",
                        "expected_sources": ["faqs.pdf"],
                        "keyword_groups": [],
                    }
                ],
            )
        )
    valid = write(
        "valid.json",
        [
            {
                "id": "Q1",
                "question": "Q?",
                "answerable": False,
                "category": "unanswerable",
                "expected_sources": [],
                "keyword_groups": [],
            }
        ],
    )
    assert len(load_questions(valid)) == 1


def test_percentile_handles_empty_single_and_interpolated_values():
    assert percentile([], 0.5) == 0.0
    assert percentile([42.0], 0.95) == 42.0
    assert percentile([10, 20, 30], 0.5) == 20.0
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert percentile([30, 10, 20], 0.0) == 10.0
    assert percentile([30, 10, 20], 1.0) == 30.0


def test_keyword_results_matches_case_insensitive_alternatives():
    full = keyword_results("Within 30 CALENDAR days you get a refund.", [["30 calendar days", "30 days"], ["refund"]])
    assert full == {"hits": [True, True], "recall": 1.0, "full": True}
    partial = keyword_results("30 days", [["30 calendar days", "30 days"], ["refund"], ["credit"]])
    assert partial["hits"] == [True, False, False]
    assert partial["recall"] == pytest.approx(0.3333, abs=1e-4)
    assert partial["full"] is False
    assert keyword_results("anything", []) == {"hits": [], "recall": 0.0, "full": False}
    assert keyword_results("", [["x"]])["full"] is False


def test_grounding_scores_supported_unsupported_and_uncited_units():
    answer = (
        "You may request a return within 30 calendar days of delivery. [1] "
        "Returns are free for loyalty members. [1] "
        "Opened or used HEPA filters cannot be returned. [2]"
    )
    result = grounding(answer, [RETURN_CONTEXT, FILTER_CONTEXT])
    assert result["units"] == 3
    assert result["cited_units"] == 3
    assert result["supported_units"] == 2
    assert result["citation_coverage"] == 1.0
    assert result["faithfulness"] == pytest.approx(0.6667, abs=1e-4)
    assert [detail["citation"] for detail in result["details"]] == [1, 1, 2]
    assert [detail["valid"] for detail in result["details"]] == [True, True, True]
    assert [detail["numbers_supported"] for detail in result["details"]] == [True, True, True]

    uncited = grounding(
        "You may request a return within 30 calendar days of delivery. [1] Returns are always free.",
        [RETURN_CONTEXT],
    )
    assert uncited["units"] == 2
    assert uncited["cited_units"] == 1
    assert uncited["supported_units"] == 1
    assert uncited["citation_coverage"] == 0.5
    assert uncited["faithfulness"] == 0.5
    assert uncited["details"][1]["citation"] is None
    assert uncited["details"][1]["valid"] is False


def test_grounding_rejects_changed_numbers_and_invalid_citations():
    answer = "You may request a return within 90 calendar days of delivery. [1] Random claim. [5]"
    result = grounding(answer, [RETURN_CONTEXT])
    assert result["units"] == 2
    assert result["cited_units"] == 1
    assert result["supported_units"] == 0
    assert result["citation_coverage"] == 0.5
    assert result["faithfulness"] == 0.0
    assert result["details"][0]["valid"] is True
    assert result["details"][0]["numbers_supported"] is False
    assert result["details"][1]["valid"] is False
    empty = grounding("", [RETURN_CONTEXT])
    assert empty["units"] == 0
    assert empty["citation_coverage"] == 0.0
    assert empty["faithfulness"] == 0.0


class StubEngine:
    provider = "stub"

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def generate(self, question, contexts, prompt_version):
        self.calls.append((question, [context.index for context in contexts], prompt_version))
        return self.answers[question]


class StubRAG:
    def __init__(self, contexts, answers, k=5):
        self.contexts = contexts
        self.engine = StubEngine(answers)
        self.settings = SimpleNamespace(retrieval_k=k)

    def retrieve(self, question):
        return list(self.contexts)


def answerable_item():
    return {
        "id": "T01",
        "question": "What is the return window?",
        "answerable": True,
        "category": "policy",
        "expected_sources": ["returns_and_refunds_policy.pdf"],
        "keyword_groups": [["30 calendar days", "30 days"]],
        "reference_answer": "30 calendar days.",
    }


def unanswerable_item():
    return {
        "id": "T02",
        "question": "What is the price of the AeroBrew Pro?",
        "answerable": False,
        "category": "unanswerable",
        "expected_sources": [],
        "keyword_groups": [],
        "reference_answer": "Refuse.",
    }


def test_evaluate_question_with_supported_raw_answer():
    item = answerable_item()
    raw = "You may request a return within 30 calendar days of delivery. [1]"
    rag = StubRAG([RETURN_CONTEXT, FILTER_CONTEXT], {item["question"]: raw})
    record = evaluate_question(rag, item, "v2")
    assert rag.engine.calls == [(item["question"], [1, 2], "v2")]
    assert record["id"] == "T01"
    assert record["prompt_version"] == "v2"
    assert record["retrieval"]["hit"] is True
    assert record["retrieval"]["rank"] == 1
    assert record["retrieval"]["mrr"] == 1.0
    assert record["retrieval"]["recall"] == 1.0
    assert record["retrieval"]["sources"] == ["returns_and_refunds_policy.pdf", "faqs.pdf"]
    assert record["retrieval"]["context_count"] == 2
    final = record["final"]
    assert final["answer"] == raw
    assert final["refused"] is False
    assert final["fallback_used"] is False
    assert final["full_correct"] is True
    assert final["keyword_recall"] == 1.0
    assert final["hallucinated"] is False
    assert [citation["source"] for citation in final["citations"]] == ["returns_and_refunds_policy.pdf"]
    assert final["grounding"]["faithfulness"] == 1.0
    raw_info = record["raw"]
    assert raw_info["refused"] is False
    assert raw_info["valid_citation"] is True
    assert raw_info["supported"] is True
    assert raw_info["problems"] == []
    assert raw_info["keywords"]["full"] is True
    assert raw_info["full_correct"] is True
    assert raw_info["hallucinated"] is False
    assert record["latency_ms"] >= 0


def test_evaluate_question_flags_raw_hallucination_and_guardrail_recovers():
    item = answerable_item()
    raw = "You may request a return within 90 calendar days of delivery. [1]"
    rag = StubRAG([RETURN_CONTEXT, FILTER_CONTEXT], {item["question"]: raw})
    record = evaluate_question(rag, item, "v2")
    raw_info = record["raw"]
    assert raw_info["valid_citation"] is True
    assert raw_info["supported"] is False
    assert raw_info["problems"] == ["unsupported:1"]
    assert raw_info["hallucinated"] is True
    assert raw_info["full_correct"] is False
    final = record["final"]
    assert final["refused"] is False
    assert final["fallback_used"] is True
    assert "90" not in final["answer"]
    assert "30 calendar days" in final["answer"]
    assert final["hallucinated"] is False
    assert final["full_correct"] is True


def test_evaluate_question_unanswerable_hallucination_becomes_guarded_refusal():
    item = unanswerable_item()
    raw = "The AeroBrew Pro costs INR 4,999. [1]"
    rag = StubRAG([RETURN_CONTEXT, FILTER_CONTEXT], {item["question"]: raw})
    record = evaluate_question(rag, item, "v2")
    assert record["retrieval"]["hit"] is None
    assert record["retrieval"]["mrr"] is None
    assert record["retrieval"]["recall"] is None
    assert record["raw"]["refused"] is False
    assert record["raw"]["supported"] is False
    assert record["raw"]["hallucinated"] is True
    final = record["final"]
    assert final["refused"] is True
    assert final["answer"] == REFUSAL_TEXT
    assert final["citations"] == []
    assert final["hallucinated"] is False
    assert final["full_correct"] is False
    assert final["keyword_recall"] is None
    assert final["grounding"] is None


def test_evaluate_question_unanswerable_refusal_is_clean():
    item = unanswerable_item()
    rag = StubRAG([RETURN_CONTEXT], {item["question"]: REFUSAL_TEXT})
    record = evaluate_question(rag, item, "v1")
    assert record["raw"]["refused"] is True
    assert record["raw"]["valid_citation"] is False
    assert record["raw"]["hallucinated"] is False
    assert record["final"]["refused"] is True
    assert record["final"]["hallucinated"] is False


def test_run_prompt_evaluation_aggregates_metrics_and_raw_diagnostics():
    first = answerable_item()
    second = unanswerable_item()
    answers = {
        first["question"]: "You may request a return within 30 calendar days of delivery. [1]",
        second["question"]: "The AeroBrew Pro costs INR 4,999. [1]",
    }
    rag = StubRAG([RETURN_CONTEXT, FILTER_CONTEXT], answers)
    run = run_prompt_evaluation(rag, [first, second], "v2", "stub", "stub:model", progress=False)
    assert run["provider"] == "stub"
    assert run["model"] == "stub:model"
    assert run["prompt_version"] == "v2"
    assert run["generated_at"]
    assert len(run["items"]) == 2
    metrics = run["metrics"]
    assert metrics["questions"] == 2
    assert metrics["answerable_questions"] == 1
    assert metrics["unanswerable_questions"] == 1
    assert metrics["retrieval_k"] == 5
    assert metrics["retrieval"] == {"hit_rate": 1.0, "mrr": 1.0, "recall": 1.0, "mean_contexts": 2.0}
    final = metrics["final"]
    assert final["answered_answerable"] == 1
    assert final["answer_rate"] == 1.0
    assert final["false_refusal_rate"] == 0.0
    assert final["correct_refusals"] == 1
    assert final["correct_refusal_rate"] == 1.0
    assert final["full_correct"] == 1
    assert final["full_correct_rate"] == 1.0
    assert final["keyword_recall"] == 1.0
    assert final["decision_accuracy"] == 1.0
    assert final["faithfulness"] == 1.0
    assert final["citation_coverage"] == 1.0
    assert final["hallucination_count"] == 0
    assert final["hallucination_rate"] == 0.0
    assert final["fallback_count"] == 1
    assert final["fallback_rate"] == 0.5
    raw = metrics["raw"]
    assert raw["non_refusals"] == 2
    assert raw["valid_citations"] == 2
    assert raw["citation_adherence"] == 1.0
    assert raw["supported_non_refusals"] == 1
    assert raw["supported_rate"] == 0.5
    assert raw["full_correct"] == 1
    assert raw["full_correct_rate"] == 1.0
    assert raw["refusal_accuracy"] == 0.0
    assert raw["false_refusal_rate"] == 0.0
    assert raw["hallucination_count"] == 1
    assert raw["hallucination_rate"] == 0.5
    assert metrics["latency_ms"]["mean"] >= 0
    assert metrics["latency_ms"]["p50"] >= 0
    assert metrics["latency_ms"]["p95"] >= 0
    assert metrics["latency_ms"]["max"] >= 0
    assert metrics["latency_ms"]["retrieval_mean"] >= 0
    assert metrics["categories"]["policy"]["n"] == 1
    assert metrics["categories"]["policy"]["full_correct_rate"] == 1.0
    assert metrics["categories"]["unanswerable"]["n"] == 1
    assert metrics["categories"]["unanswerable"]["full_correct_rate"] is None
    assert metrics["categories"]["unanswerable"]["refusal_rate"] == 1.0


def test_run_prompt_evaluation_on_offline_rag_subset(seeded_rag):
    all_questions = {item["id"]: item for item in load_questions(QUESTIONS_PATH)}
    subset = [all_questions["Q22"], all_questions["Q35"], all_questions["Q36"]]
    run = run_prompt_evaluation(seeded_rag, subset, "v2", "offline", "offline extractive", progress=False)
    metrics = run["metrics"]
    assert metrics["questions"] == 3
    assert metrics["answerable_questions"] == 1
    assert metrics["retrieval"]["hit_rate"] == 1.0
    assert metrics["final"]["full_correct"] == 1
    assert metrics["final"]["correct_refusals"] == 2
    assert metrics["final"]["correct_refusal_rate"] == 1.0
    assert metrics["final"]["hallucination_count"] == 0
    assert metrics["final"]["fallback_count"] == 0
    assert metrics["final"]["faithfulness"] == 1.0
    assert set(metrics["categories"]) == {"policy", "unanswerable"}
    assert run["provider"] == "offline"


def test_write_reports_creates_result_files_and_markdown(tmp_path):
    first = answerable_item()
    second = unanswerable_item()
    answers = {
        first["question"]: "You may request a return within 30 calendar days of delivery. [1]",
        second["question"]: REFUSAL_TEXT,
    }
    rag = StubRAG([RETURN_CONTEXT, FILTER_CONTEXT], answers)
    run_v1 = run_prompt_evaluation(rag, [first, second], "v1", "stub", "stub:model", progress=False)
    run_v2 = run_prompt_evaluation(rag, [first, second], "v2", "stub", "stub:model", progress=False)
    settings = make_settings(tmp_path / "settings", retrieval_k=5)
    results_dir = tmp_path / "results"
    docs_path = tmp_path / "docs" / "EVALUATION.md"
    comparison_path = write_reports([run_v1, run_v2], [first, second], settings, results_dir, docs_path)
    assert comparison_path == results_dir / "comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert comparison["settings"]["retrieval_k"] == 5
    assert len(comparison["runs"]) == 2
    assert {run["prompt_version"] for run in comparison["runs"]} == {"v1", "v2"}
    for name in ["stub_v1.json", "stub_v2.json", "comparison.json"]:
        assert (results_dir / name).exists(), name
    saved = json.loads((results_dir / "stub_v2.json").read_text(encoding="utf-8"))
    assert saved["summary"]["provider"] == "stub"
    assert saved["summary"]["settings"]["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert len(saved["items"]) == 2
    markdown = docs_path.read_text(encoding="utf-8")
    assert markdown.startswith("# ResolveAI Evaluation Report")
    assert "45 questions" not in markdown
    assert "2 questions" in markdown
    assert "## Final system metrics" in markdown
    assert "## Prompt comparison (v1 vs v2)" in markdown
    assert "| Metric | v1 | v2 | Change (v2 - v1) |" in markdown
    assert "## Raw LLM diagnostics (before guardrails)" in markdown
    assert "## Breakdown by category" in markdown
    assert "## Final-answer misses" in markdown
    assert "`stub:model`" in markdown
    assert "offline engine is deterministic" not in markdown


def test_render_markdown_notes_offline_prompt_insensitivity():
    questions = [answerable_item(), unanswerable_item()]
    item = {
        "id": "T01",
        "question": questions[0]["question"],
        "category": "policy",
        "answerable": True,
        "expected_sources": questions[0]["expected_sources"],
        "reference_answer": "",
        "prompt_version": "v2",
        "retrieval": {"hit": True, "mrr": 1.0, "recall": 1.0, "rank": 1, "sources": [], "pages": [], "context_count": 1, "latency_ms": 1.0},
        "final": {
            "answer": "Within 30 calendar days. [1]",
            "refused": False,
            "citations": [],
            "fallback_used": False,
            "keywords": None,
            "keyword_recall": 1.0,
            "full_correct": True,
            "grounding": {"units": 1, "cited_units": 1, "supported_units": 1, "citation_coverage": 1.0, "faithfulness": 1.0, "details": []},
            "hallucinated": False,
            "latency_ms": 5.0,
        },
        "raw": {
            "answer": "Within 30 calendar days. [1]",
            "refused": False,
            "valid_citation": True,
            "supported": True,
            "problems": [],
            "keywords": None,
            "full_correct": True,
            "hallucinated": False,
        },
        "latency_ms": 5.0,
    }
    items = [dict(item), dict(item)]
    metrics_offline = aggregate(items, "offline", "offline extractive", "v1", 5)
    run_v1 = {"provider": "offline", "model": "offline extractive", "prompt_version": "v1", "generated_at": "now", "metrics": metrics_offline, "items": items}
    metrics_offline_v2 = aggregate(items, "offline", "offline extractive", "v2", 5)
    run_v2 = {"provider": "offline", "model": "offline extractive", "prompt_version": "v2", "generated_at": "now", "metrics": metrics_offline_v2, "items": items}
    markdown = render_markdown([run_v1, run_v2], questions, 5)
    assert "The offline engine is deterministic and extractive" in markdown
    assert "Raw LLM diagnostics (before guardrails)" in markdown
    raw_section = markdown.split("## Raw LLM diagnostics (before guardrails)", 1)[1].split("## Breakdown by category", 1)[0]
    assert "| Engine | Prompt |" in raw_section
    assert "`offline extractive` | v1" not in raw_section


def test_format_helpers_and_provider_labels():
    assert fmt_pct(None) == "n/a"
    assert fmt_pct(0.5123) == "51.2%"
    assert fmt_pct(1.0) == "100.0%"
    assert fmt_ms(None) == "n/a"
    assert fmt_ms(12.6) == "13 ms"
    assert fmt_delta(0.6, 0.5) == "+10.0 pts"
    assert fmt_delta(0.4, 0.5) == "-10.0 pts"
    assert fmt_delta(0.5, 0.5) == "+0.0 pts"
    assert fmt_delta(120, 150, points=False) == "-30 ms"
    assert fmt_delta(180, 150, points=False) == "+30 ms"
    assert fmt_delta(None, 150) == "n/a"
    assert fmt_delta(150, None) == "n/a"
    settings = Settings(_env_file=None, llm_provider="offline")
    assert provider_model_label(settings, "offline") == "offline extractive"
    assert provider_model_label(settings, "hf") == "hf:Qwen2.5-0.5B-Instruct"
    assert provider_model_label(settings, "gemini") == "gemini:gemini-2.5-flash"
    assert provider_model_label(settings, "custom") == "custom"
