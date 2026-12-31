import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BASE_DIR, Settings
from app.evaluation import (
    load_questions,
    provider_model_label,
    run_prompt_evaluation,
    write_reports,
)
from app.rag import RAGService
from app.prompts import PROMPT_VERSIONS

PROVIDER_ORDER = {"offline": 0, "hf": 1, "gemini": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ResolveAI evaluation suite and write the report.")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["offline"],
        choices=["offline", "hf", "gemini"],
        help="Answer engines to evaluate. offline and hf run locally; gemini needs GEMINI_API_KEY.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=list(PROMPT_VERSIONS),
        choices=list(PROMPT_VERSIONS),
        help="Prompt versions to compare.",
    )
    parser.add_argument("--questions", type=Path, default=BASE_DIR / "data" / "eval" / "questions.json")
    parser.add_argument("--results-dir", type=Path, default=BASE_DIR / "data" / "eval" / "results")
    parser.add_argument("--docs", type=Path, default=BASE_DIR / "docs" / "EVALUATION.md")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore previously saved runs from other engines when compiling the report.",
    )
    return parser.parse_args()


def run_for_provider(
    provider: str,
    prompts: list[str],
    questions: list[dict],
    settings: Settings,
) -> list[dict]:
    workdir = Path(tempfile.mkdtemp(prefix=f"resolveai_eval_{provider}_"))
    try:
        run_settings = settings.model_copy(
            update={
                "llm_provider": provider,
                "chroma_dir": workdir / "chroma",
                "sqlite_path": workdir / "eval.db",
                "seed_documents": True,
            }
        )
        rag = RAGService(run_settings)
        rag.seed_if_empty()
        if rag.document_count() == 0:
            raise RuntimeError("No documents were seeded for the evaluation")
        label = provider_model_label(run_settings, provider)
        print(
            f"Running {provider} ({label}) on {len(questions)} questions for prompts {', '.join(prompts)}",
            flush=True,
        )
        runs = []
        for prompt_version in prompts:
            run = run_prompt_evaluation(rag, questions, prompt_version, provider, label)
            runs.append(run)
        return runs
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def load_saved_runs(results_dir: Path, skip: set[tuple[str, str]]) -> list[dict]:
    runs = []
    if not results_dir.exists():
        return runs
    for path in sorted(results_dir.glob("*.json")):
        if path.name == "comparison.json":
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summary = payload.get("summary")
        items = payload.get("items")
        if not isinstance(summary, dict) or not isinstance(items, list):
            continue
        key = (summary.get("provider", ""), summary.get("prompt_version", ""))
        if key in skip:
            continue
        runs.append(
            {
                "provider": summary.get("provider", ""),
                "model": summary.get("model", ""),
                "prompt_version": summary.get("prompt_version", ""),
                "generated_at": summary.get("generated_at", ""),
                "metrics": summary.get("metrics", {}),
                "items": items,
            }
        )
    return runs


def sort_runs(runs: list[dict]) -> list[dict]:
    def key(run: dict) -> tuple:
        prompt_index = (
            list(PROMPT_VERSIONS).index(run["prompt_version"])
            if run["prompt_version"] in PROMPT_VERSIONS
            else 99
        )
        return (PROVIDER_ORDER.get(run["provider"], 50), prompt_index)

    return sorted(runs, key=key)


def main() -> None:
    args = parse_args()
    settings = Settings()
    questions = load_questions(args.questions)
    answerable = sum(1 for item in questions if item["answerable"])
    print(
        f"Loaded {len(questions)} questions ({answerable} answerable, {len(questions) - answerable} unanswerable)",
        flush=True,
    )

    fresh_runs: list[dict] = []
    for provider in args.providers:
        fresh_runs.extend(run_for_provider(provider, args.prompts, questions, settings))

    fresh_keys = {(run["provider"], run["prompt_version"]) for run in fresh_runs}
    saved_runs = [] if args.fresh else load_saved_runs(args.results_dir, fresh_keys)
    all_runs = sort_runs(fresh_runs + saved_runs)
    comparison_path = write_reports(all_runs, questions, settings, args.results_dir, args.docs)
    print(f"Wrote {comparison_path}", flush=True)
    if args.docs:
        print(f"Wrote {args.docs}", flush=True)

    for run in fresh_runs:
        m = run["metrics"]
        print(
            f"{run['model']} / {run['prompt_version']}: "
            f"hit@k={m['retrieval']['hit_rate']:.1%} mrr={m['retrieval']['mrr']:.3f} "
            f"answer={m['final']['answer_rate']:.1%} correct_refusal={m['final']['correct_refusal_rate']:.1%} "
            f"full_correct={m['final']['full_correct_rate']:.1%} "
            f"hallucinations={m['final']['hallucination_count']} "
            f"p50={m['latency_ms']['p50']:.0f}ms",
            flush=True,
        )
        if run["provider"] != "offline":
            r = m["raw"]
            print(
                f"  raw: citation_adherence={r['citation_adherence']:.1%} "
                f"supported={r['supported_rate']:.1%} refusal_accuracy={r['refusal_accuracy']:.1%} "
                f"full_correct={r['full_correct_rate']:.1%} hallucinations={r['hallucination_count']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
