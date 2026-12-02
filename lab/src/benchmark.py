from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

from tabulate import tabulate

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Read JSON conversations from disk."""

    return json.loads(Path(path).read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """Return 1.0 if all expected facts appear, 0.5 for partial match, 0.0 for none or empty expected."""

    if not expected:
        return 0.0
    norm_answer = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in norm_answer)
    if hits == len(expected):
        return 1.0
    if hits > 0:
        return 0.5
    return 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Deterministic offline quality heuristic in [0.0, 5.0].

    Formula:
    - Empty/whitespace answer -> 0.0
    - Factual coverage (0.0 - 3.0): 3.0 * (matched_expected / len(expected)) if expected else 0.0
    - Substance / honesty (0.0 - 1.0): 0.5 for honest abstention ("không có thông tin" / "không biết")
      or short (<15 chars), 1.0 for informative non-abstaining answer (>=15 chars)
    - Conciseness (0.0 - 1.0): 1.0 for 20-500 chars, 0.6 for 8-19 or 501-900 chars, 0.3 otherwise
    """

    cleaned = unicodedata.normalize("NFC", answer or "").strip()
    if not cleaned:
        return 0.0

    norm_answer = cleaned.casefold()
    if expected:
        hits = sum(1 for item in expected if _norm(item) in norm_answer)
        coverage_score = 3.0 * (hits / len(expected))
    else:
        coverage_score = 0.0

    abstention_markers = ("không có thông tin", "chưa có thông tin", "không biết", "chưa nhớ")
    if any(marker in norm_answer for marker in abstention_markers):
        substance_score = 0.5
    elif len(cleaned) >= 15:
        substance_score = 1.0
    else:
        substance_score = 0.5

    length = len(cleaned)
    if 20 <= length <= 500:
        conciseness_score = 1.0
    elif (8 <= length < 20) or (500 < length <= 900):
        conciseness_score = 0.6
    else:
        conciseness_score = 0.3

    total = max(0.0, min(5.0, coverage_score + substance_score + conciseness_score))
    return round(total, 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate one agent over a list of conversations using the unified Day18 protocol.

    Protocol:
    1. Record initial memory file size across all unique users in the suite.
    2. For each conversation, replay all training turns in a dedicated thread.
    3. Immediately after each conversation, ask each recall question in its own fresh thread.
       Never pass `expected_contains` into the agent.
    4. Aggregate agent tokens, prompt tokens, and compaction counts across ALL training and recall threads.
    5. Compute average recall, average quality, and net memory growth in bytes.
    """

    unique_users: list[str] = []
    for conv in conversations:
        uid = str(conv["user_id"])
        if uid not in unique_users:
            unique_users.append(uid)

    initial_memory_bytes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}

    seen_threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_idx, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", f"conv-{conv_idx}"))
        train_thread = f"{conv_id}-train-{conv_idx}"
        seen_threads.append(train_thread)

        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, str(turn))

        for q_idx, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{conv_id}-recall-{conv_idx}-{q_idx}"
            seen_threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, str(item["question"]))
            answer = str(result.get("response", ""))
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    total_agent_tokens = sum(int(agent.token_usage(t)) for t in seen_threads)
    total_prompt_tokens = sum(int(agent.prompt_token_usage(t)) for t in seen_threads)
    total_compactions = sum(int(agent.compaction_count(t)) for t in seen_threads)

    final_memory_bytes = {uid: int(agent.memory_file_size(uid)) for uid in unique_users}
    memory_growth = sum(final_memory_bytes[uid] - initial_memory_bytes[uid] for uid in unique_users)

    avg_recall = round(sum(recall_scores) / len(recall_scores), 4) if recall_scores else 0.0
    avg_quality = round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=total_agent_tokens,
        prompt_tokens_processed=total_prompt_tokens,
        recall_score=avg_recall,
        response_quality=avg_quality,
        memory_growth_bytes=memory_growth,
        compactions=total_compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Format benchmark rows as a GitHub-flavored Markdown table with the 6 required metrics."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    table_data = [
        [
            row.agent_name,
            row.agent_tokens_only,
            row.prompt_tokens_processed,
            f"{row.recall_score:.2f}",
            f"{row.response_quality:.2f}",
            row.memory_growth_bytes,
            row.compactions,
        ]
        for row in rows
    ]
    return tabulate(table_data, headers=headers, tablefmt="github")


def run_suite(
    suite_title: str,
    conversations: list[dict[str, Any]],
    base_config,
    *,
    force_offline: bool = True,
) -> list[BenchmarkRow]:
    """Run Baseline vs Advanced on one dataset inside a fresh TemporaryDirectory."""

    rows: list[BenchmarkRow] = []
    with tempfile.TemporaryDirectory(prefix="day18_bench_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        baseline_cfg = replace(base_config, state_dir=tmp_root / "baseline")
        advanced_cfg = replace(base_config, state_dir=tmp_root / "advanced")
        baseline_cfg.state_dir.mkdir(parents=True, exist_ok=True)
        advanced_cfg.state_dir.mkdir(parents=True, exist_ok=True)

        baseline_agent = BaselineAgent(baseline_cfg, force_offline=force_offline)
        advanced_agent = AdvancedAgent(advanced_cfg, force_offline=force_offline)

        rows.append(run_agent_benchmark("Baseline", baseline_agent, conversations, baseline_cfg))
        rows.append(run_agent_benchmark("Advanced", advanced_agent, conversations, advanced_cfg))

    turns_total = sum(len(c.get("turns", [])) for c in conversations)
    questions_total = sum(len(c.get("recall_questions", [])) for c in conversations)
    conv_label = "conversation" if len(conversations) == 1 else "conversations"
    print(
        f"## {suite_title} ({len(conversations)} {conv_label}, "
        f"{turns_total} turns, {questions_total} recall questions)"
    )
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    """Run both offline benchmark suites (Standard + Long-Context Stress) with clean state."""

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)

    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    run_suite("Standard Benchmark", standard, config, force_offline=True)
    run_suite("Long-Context Stress Benchmark", stress, config, force_offline=True)


if __name__ == "__main__":
    main()
