"""Run the evaluation cases end to end and write a Markdown report.

    python -m app.evaluation                       # all cases, report to eval/report.md
    python -m app.evaluation --only avg-3bhk-mumbai

Uses the real services from settings (Qdrant, Groq): it costs LLM tokens (~2 calls per case).
The answer cache is off, so every case runs fresh.
"""

import argparse
import asyncio
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app import __version__
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.evaluation.checks import (
    CHECK_VALUE,
    CaseResult,
    Truth,
    check_numbers,
    check_understanding,
    quotes,
)
from app.ingest.stats_db import connect_read_only
from app.schemas.query import AppliedFilters, SourceListing, StatsResult
from app.services.container import build_services

EVAL_DIR = Path(__file__).resolve().parents[2] / "eval"


async def run_case(case: dict[str, Any], pipeline: Any, db_path: Path) -> CaseResult:
    result = CaseResult(id=case["id"], question=case["question"])
    started = time.perf_counter()
    parts: dict[str, Any] = {}
    text: list[str] = []
    try:
        async for event in pipeline.run(case["question"]):
            if event.event == "token":
                text.append(event.data)
            else:
                parts[event.event] = event.data
    except Exception as exc:  # report, don't stop the whole run
        result.understood = False
        result.problems.append(f"pipeline error: {type(exc).__name__}: {exc}")
        return result
    result.seconds = round(time.perf_counter() - started, 2)
    answer = "".join(text)
    filters: AppliedFilters = parts["filters"]
    stats: StatsResult | None = parts.get("stats")
    sources: list[SourceListing] = parts.get("sources") or []
    result.parser = filters.parser

    problems = check_understanding(case.get("expect", {}), filters)
    result.understood = not problems
    result.problems += problems

    if case.get("truth_sql"):
        connection = connect_read_only(db_path)
        try:
            rows = connection.execute(case["truth_sql"]).fetchall()
        finally:
            connection.close()
        truth = Truth.from_rows(rows)
        number_problems = check_numbers(truth, stats)
        if "expect_groups" in case and (
            stats is None or len(stats.groups) != case["expect_groups"]
        ):
            number_problems.append(f"expected {case['expect_groups']} groups")
        if case["check"] == "min_price" and (
            not sources or sources[0].price_inr != truth.min_price
        ):
            number_problems.append("first listing is not the cheapest")
        result.numbers_exact = not number_problems
        result.problems += number_problems

        if case["check"] in CHECK_VALUE:
            attr, money = CHECK_VALUE[case["check"]]
            value = getattr(truth, attr)
            result.answer_quotes = value is not None and quotes(answer, value, money=money)
            if not result.answer_quotes:
                result.problems.append(f"answer does not state the {case['check']} ({value})")
    return result


def write_report(results: list[CaseResult], path: Path, models: str) -> None:
    passed = sum(r.passed for r in results)

    def rate(values: list[bool | None]) -> str:
        applicable = [v for v in values if v is not None]
        return f"{sum(applicable)}/{len(applicable)}" if applicable else "n/a"

    run_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    median_s = sorted(r.seconds for r in results)[len(results) // 2]
    lines = [
        "# Evaluation report",
        "",
        f"Run {run_at} · backend {__version__} · {models}",
        "",
        "| Measure | Result |",
        "|---|---|",
        f"| Cases passed | **{passed}/{len(results)}** |",
        f"| Question understood (filters, intent) | {rate([r.understood for r in results])} |",
        f"| Numbers match the SQL ground truth | {rate([r.numbers_exact for r in results])} |",
        f"| Answer text quotes the right number | {rate([r.answer_quotes for r in results])} |",
        f"| Median time per question | {median_s} s |",
        "",
        "| Case | Result | Parser | Time | Problems |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        mark = "pass" if r.passed else "**FAIL**"
        problems = "; ".join(r.problems).replace("|", "/") or ""
        lines.append(f"| `{r.id}` | {mark} | {r.parser} | {r.seconds} s | {problems} |")
    lines += [
        "",
        "Ground truth: each case has its own hand-written SQL over the stats DB "
        "(`eval/cases.json`), independent of the app's query code.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main_async(only: str | None, pause_s: float) -> int:
    settings = get_settings().model_copy(update={"answer_cache_size": 0})
    configure_logging("WARNING", json_logs=False)
    cases = json.loads((EVAL_DIR / "cases.json").read_text(encoding="utf-8"))["cases"]
    if only:
        cases = [c for c in cases if c["id"] == only]
    services = await build_services(settings)
    results = []
    try:
        for index, case in enumerate(cases):
            if index:
                await asyncio.sleep(pause_s)  # stay under the free-tier LLM rate limit
            result = await run_case(case, services.pipeline, settings.stats_db_path)
            results.append(result)
            print(f"{'PASS' if result.passed else 'FAIL'}  {result.id:<28} {result.seconds:>5}s  "
                  + "; ".join(result.problems))  # fmt: skip
    finally:
        await services.aclose()
    store = settings.vector_store + (
        f" (hybrid BM25 + vector, alpha {settings.hybrid_alpha})"
        if settings.vector_store == "weaviate"
        else " (dense vector)"
    )
    models = (
        f"parser {settings.llm_parser_model}, answer {settings.llm_answer_model}, "
        f"vector store {store}"
    )
    write_report(results, EVAL_DIR / "report.md", models)
    print(f"\n{sum(r.passed for r in results)}/{len(results)} passed; report: eval/report.md")
    return 0 if all(r.passed for r in results) else 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m app.evaluation", description=__doc__)
    parser.add_argument("--only", help="run one case by id")
    parser.add_argument("--pause", type=float, default=2.0, help="seconds between cases")
    args = parser.parse_args()
    return asyncio.run(main_async(args.only, args.pause))


if __name__ == "__main__":
    sys.exit(main())
