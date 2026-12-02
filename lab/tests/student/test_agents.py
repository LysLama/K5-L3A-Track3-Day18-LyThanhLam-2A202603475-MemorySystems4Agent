from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unicodedata

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    compute_retention_score,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def make_config(tmp_path: Path):
    """Build an isolated offline LabConfig inside `tmp_path` with low compaction threshold."""

    base = load_config(Path(__file__).resolve().parents[3])
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        state_dir=state_dir,
        compact_threshold_tokens=90,
        compact_keep_messages=2,
        live_mode=False,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """Verify `User.md` CRUD, single-occurrence edit, path containment, and user isolation."""

    store = UserProfileStore(tmp_path / "profiles")

    # Initial read of non-existent profile returns empty string and size 0
    assert store.read_text("thao_vy") == ""
    assert store.file_size("thao_vy") == 0

    # Write creates parent dirs and persists exact UTF-8 markdown
    initial = "# User Profile (thao_vy)\n\n- **Nơi ở hiện tại (`location`)**: Quy Nhơn (từng ở Quy Nhơn)\n"
    path = store.write_text("thao_vy", initial)
    assert path == store.path_for("thao_vy")
    assert path.exists()
    assert store.read_text("thao_vy") == initial
    assert store.file_size("thao_vy") == len(initial.encode("utf-8"))

    # Edit replaces ONLY the first occurrence and returns True; missing substring returns False
    assert store.edit_text("thao_vy", "Quy Nhơn", "Đà Lạt") is True
    updated = store.read_text("thao_vy")
    assert "Đà Lạt (từng ở Quy Nhơn)" in updated
    assert store.edit_text("thao_vy", "chuỗi không tồn tại", "mới") is False

    # User isolation: writing another user never alters thao_vy
    store.write_text("quoc_bao", "# User Profile (quoc_bao)\n\n- **Tên (`name`)**: Quốc Bảo\n")
    assert store.read_text("thao_vy") == updated
    assert "Quốc Bảo" in store.read_text("quoc_bao")

    # Path traversal is rejected safely
    with pytest.raises(ValueError):
        store.path_for("../../etc/passwd")


def test_compact_trigger(tmp_path: Path) -> None:
    """Verify long threads trigger compaction, keep exact recent messages, and preserve pinned facts."""

    cfg = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=cfg.compact_threshold_tokens,
        keep_messages=cfg.compact_keep_messages,
    )

    manager.append("thread-long", "user", "Mình tên là Thảo Vy và đang sống ở Cần Thơ.")
    for idx in range(10):
        filler = f"Ghi chú dự án dài số {idx}: " + ("phân tích kiến trúc hệ thống phân tán và độ trễ mạng. " * 6)
        manager.append("thread-long", "user", filler)
    manager.append("thread-long", "user", "Tin nhắn gần nhất thứ nhất.")
    manager.append("thread-long", "assistant", "Tin nhắn gần nhất thứ hai.")

    ctx = manager.context("thread-long")
    assert manager.compaction_count("thread-long") >= 2
    assert ctx["compactions"] == manager.compaction_count("thread-long")
    assert isinstance(ctx["summary"], str) and len(ctx["summary"]) > 0
    assert "thảo vy" in _norm(ctx["summary"])
    assert "cần thơ" in _norm(ctx["summary"])
    assert ctx["messages"] == [
        {"role": "user", "content": "Tin nhắn gần nhất thứ nhất."},
        {"role": "assistant", "content": "Tin nhắn gần nhất thứ hai."},
    ]

    # Independent thread stays untouched with 0 compactions
    manager.append("thread-short", "user", "Xin chào.")
    assert manager.compaction_count("thread-short") == 0
    assert manager.context("thread-short")["summary"] == ""


def test_cross_session_recall(tmp_path: Path) -> None:
    """Verify Advanced recalls persisted facts across instance restart and new thread; Baseline forgets."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(replace(cfg, state_dir=tmp_path / "base_state"), force_offline=True)
    advanced = AdvancedAgent(replace(cfg, state_dir=tmp_path / "adv_state"), force_offline=True)

    intro = (
        "Chào bạn, mình tên là Thảo Vy. Mình đang sống ở Quy Nhơn và làm data engineer. "
        "Đồ uống yêu thích là trà đào. Mình nuôi một bé mèo Anh tên Miu."
    )
    baseline.reply("thao_vy", "session-1", intro)
    advanced.reply("thao_vy", "session-1", intro)

    # Baseline remembers inside the SAME thread
    base_same = _norm(baseline.reply("thao_vy", "session-1", "Mình tên gì và đang ở đâu?")["response"])
    assert "thảo vy" in base_same and "quy nhơn" in base_same

    # Baseline forgets in a FRESH thread and creates no User.md
    base_new = _norm(baseline.reply("thao_vy", "session-2", "Mình tên gì và đang ở đâu?")["response"])
    assert "thảo vy" not in base_new and "quy nhơn" not in base_new
    assert baseline.memory_file_size("thao_vy") == 0

    # Advanced persists to disk and recalls after full instance restart on a fresh thread
    assert advanced.memory_file_size("thao_vy") > 0
    restarted_advanced = AdvancedAgent(replace(cfg, state_dir=tmp_path / "adv_state"), force_offline=True)
    adv_new = _norm(
        restarted_advanced.reply(
            "thao_vy",
            "session-fresh",
            "Nhắc lại tên, nơi ở hiện tại, nghề nghiệp, đồ uống yêu thích và thú cưng của mình.",
        )["response"]
    )
    assert "thảo vy" in adv_new
    assert "quy nhơn" in adv_new
    assert "data engineer" in adv_new
    assert "trà đào" in adv_new
    assert "mèo anh tên miu" in adv_new


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Verify Advanced processes significantly fewer prompt tokens than Baseline on a long thread."""

    cfg = make_config(tmp_path)
    baseline = BaselineAgent(replace(cfg, state_dir=tmp_path / "base_long"), force_offline=True)
    advanced = AdvancedAgent(replace(cfg, state_dir=tmp_path / "adv_long"), force_offline=True)

    for idx in range(28):
        turn = (
            f"Lượt phân tích hệ thống số {idx}: "
            + ("Đánh giá chi phí băng thông, bộ nhớ đệm, chỉ số p99 và khả năng mở rộng dịch vụ AI. " * 6)
        )
        baseline.reply("stress_user", "long-thread", turn)
        advanced.reply("stress_user", "long-thread", turn)

    assert advanced.compaction_count("long-thread") > 0
    assert baseline.compaction_count("long-thread") == 0
    assert 0 < advanced.prompt_token_usage("long-thread") < baseline.prompt_token_usage("long-thread")
    # Expect meaningful savings (>35% reduction on this 28-turn thread)
    reduction_ratio = 1.0 - (advanced.prompt_token_usage("long-thread") / baseline.prompt_token_usage("long-thread"))
    assert reduction_ratio > 0.35


# ---------------------------------------------------------------------------
# Out-of-dataset generalization tests (unseen users, corrections, collisions)
# ---------------------------------------------------------------------------


def test_out_of_dataset_correction_noise_and_shared_thread_isolation(tmp_path: Path) -> None:
    """Verify unseen corrections, joke/travel noise rejection, and user isolation on identical thread IDs."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=True)

    agent.reply("user_x", "shared-room", "Mình tên là Minh Quân. Mình sống ở Cần Thơ và làm AI researcher.")
    agent.reply("user_y", "shared-room", "Mình tên là Hải Yến. Mình sống ở Vũng Tàu và làm frontend developer.")

    # Correction + travel noise + joke noise for user_x
    agent.reply("user_x", "shared-room", "Mình không còn ở Cần Thơ nữa, giờ chuyển sang sống ở Đà Lạt.")
    agent.reply("user_x", "shared-room", "Tokyo chỉ là nơi đi công tác 3 ngày, mình không sống ở đó.")
    agent.reply("user_x", "shared-room", "Designer chỉ là câu đùa với đồng nghiệp, nghề của mình vẫn là AI researcher.")
    agent.reply("user_x", "shared-room", "Mình còn ở Cần Thơ phải không?")

    restarted = AdvancedAgent(cfg, force_offline=True)
    ans_x = _norm(restarted.reply("user_x", "verify-x", "Tên, nơi ở hiện tại và nghề nghiệp của mình là gì?")["response"])
    ans_y = _norm(restarted.reply("user_y", "verify-y", "Tên, nơi ở hiện tại và nghề nghiệp của mình là gì?")["response"])

    assert "minh quân" in ans_x and "đà lạt" in ans_x and "ai researcher" in ans_x
    assert "cần thơ" not in ans_x and "tokyo" not in ans_x and "designer" not in ans_x
    assert "hải yến" not in ans_x and "vũng tàu" not in ans_x

    assert "hải yến" in ans_y and "vũng tàu" in ans_y and "frontend developer" in ans_y
    assert "minh quân" not in ans_y and "đà lạt" not in ans_y


# ---------------------------------------------------------------------------
# Bonus B1: Confidence Threshold ablation tests
# ---------------------------------------------------------------------------


def test_bonus_b1_confidence_threshold_filters_hedged_facts(tmp_path: Path) -> None:
    """Verify confidence_threshold blocks hedged statements at 0.7 while allowing them at 0.4."""

    hedged_msg = "Có lẽ mình đang cân nhắc chuyển sang sống ở Vũng Tàu. Hình như đồ uống yêu thích của mình là trà xanh."
    candidates = extract_profile_candidates(hedged_msg)
    assert len(candidates) >= 2
    assert all(c.confidence < 0.7 for c in candidates)

    # Strict threshold (default 0.7): hedged claims are NOT persisted and cannot overwrite confirmed facts.
    strict_cfg = replace(make_config(tmp_path / "strict"), confidence_threshold=0.7)
    strict_agent = AdvancedAgent(strict_cfg, force_offline=True)
    strict_agent.reply("b1_user", "t1", "Mình đang sống ở Quy Nhơn. Đồ uống yêu thích là cà phê đen.")
    strict_agent.reply("b1_user", "t1", hedged_msg)

    strict_ans = _norm(strict_agent.reply("b1_user", "t2", "Mình đang ở đâu và đồ uống yêu thích là gì?")["response"])
    assert "quy nhơn" in strict_ans and "cà phê đen" in strict_ans
    assert "vũng tàu" not in strict_ans and "trà xanh" not in strict_ans

    # Permissive threshold (0.4): hedged claims DO get persisted, proving threshold has causal effect.
    loose_cfg = replace(make_config(tmp_path / "loose"), confidence_threshold=0.4)
    loose_agent = AdvancedAgent(loose_cfg, force_offline=True)
    loose_agent.reply("b1_user", "t1", "Mình đang sống ở Quy Nhơn. Đồ uống yêu thích là cà phê đen.")
    loose_agent.reply("b1_user", "t1", hedged_msg)

    loose_ans = _norm(loose_agent.reply("b1_user", "t2", "Mình đang ở đâu và đồ uống yêu thích là gì?")["response"])
    assert "vũng tàu" in loose_ans and "trà xanh" in loose_ans


# ---------------------------------------------------------------------------
# Bonus B2: Controlled Memory Decay deterministic tests
# ---------------------------------------------------------------------------


def test_bonus_b2_controlled_memory_decay_and_forgetting_risk(tmp_path: Path) -> None:
    """Verify deterministic decay retains reinforced/pinned facts and reveals forgetting risk for unpinned facts."""

    store = UserProfileStore(tmp_path / "decay_profiles")
    t0 = 1_700_000_000.0
    day = 86400.0

    initial_facts = {
        "name": "Lý Thanh Lâm",
        "location": "Huế",
        "favorite_drink": "cà phê sữa đá",
        "pet": "corgi tên Bơ",
    }
    store.upsert_facts("decay_user", initial_facts)
    store.record_fact_metadata(
        "decay_user",
        initial_facts,
        confidences={k: 0.92 for k in initial_facts},
        now_epoch=t0,
        pinned_keys={"name"},  # Only `name` is pinned; `pet` is unpinned to test forgetting risk
    )
    size_before = store.file_size("decay_user")

    # Reinforce `location` at day 30 and day 55 (frequently accessed)
    store.touch_fact("decay_user", "location", now_epoch=t0 + 30 * day)
    store.touch_fact("decay_user", "location", now_epoch=t0 + 55 * day)

    # Evaluate decay at day 90 (half_life=30d, min_retention=0.25)
    report = store.apply_memory_decay(
        "decay_user",
        now_epoch=t0 + 90 * day,
        half_life_days=30.0,
        min_retention=0.25,
    )

    # Pinned `name` and recently reinforced `location` are retained
    assert "name" in report["retained"]
    assert "location" in report["retained"]
    # Unvisited 90-day-old `favorite_drink` and unpinned `pet` decay below threshold (forgetting risk!)
    assert "favorite_drink" in report["decayed"]
    assert "pet" in report["decayed"]
    assert report["scores"]["location"] > report["scores"]["pet"]
    assert store.file_size("decay_user") < size_before

    # Verify persisted User.md reflects only retained facts
    remaining = store.facts("decay_user")
    assert set(remaining.keys()) == {"name", "location"}
    assert compute_retention_score(store.load_decay_records("decay_user")["name"], now_epoch=t0 + 365 * day) >= 0.9


# ---------------------------------------------------------------------------
# Bonus B3: Live Mode wiring & fallback verification (strictly offline in pytest)
# ---------------------------------------------------------------------------


def test_bonus_b3_live_path_uses_provider_usage_and_syncs_profile(tmp_path: Path) -> None:
    """Verify `_reply_live` plumbing with a local stub (no network) tracks usage_metadata and User.md."""

    cfg = make_config(tmp_path)
    agent = AdvancedAgent(cfg, force_offline=False)

    class StubLiveGraph:
        def __init__(self):
            self.calls = []

        def invoke(self, payload, config):
            self.calls.append((payload, config))
            user_text = payload["messages"][-1]["content"]
            human_msg = SimpleNamespace(type="human", content=user_text)
            ai_msg = SimpleNamespace(
                type="ai",
                content="Theo hồ sơ hiện tại, tên bạn là Minh Châu và bạn sống ở Nha Trang.",
                usage_metadata={"input_tokens": 123, "output_tokens": 18},
            )
            return {"messages": [human_msg, ai_msg]}

    stub = StubLiveGraph()
    agent.langchain_agent = stub
    res = agent.reply("live_u", "live_t1", "Mình tên là Minh Châu. Mình sống ở Nha Trang.")

    assert res["mode"] == "live"
    assert res["prompt_tokens"] == 123
    assert agent.prompt_token_usage("live_t1") == 123
    assert agent.token_usage("live_t1") == (
        estimate_tokens("Mình tên là Minh Châu. Mình sống ở Nha Trang.")
        + estimate_tokens(res["response"])
    )
    assert "Minh Châu" in agent.profile_store.read_text("live_u")
    assert "Nha Trang" in stub.calls[0][0]["messages"][0]["content"]
