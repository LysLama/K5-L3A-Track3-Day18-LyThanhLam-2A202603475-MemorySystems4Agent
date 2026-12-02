from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    PROFILE_FIELDS,
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_candidates,
    extract_profile_updates,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages
from vi_text import normalize_text

_RECALL_FIELD_TRIGGERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("name", re.compile(r"\b(?:tên|là ai|mình là ai)\b", re.IGNORECASE)),
    ("location", re.compile(r"\b(?:ở đâu|nơi ở|đang ở|còn ở|sống ở|đang sống|nơi\s+\w+\s+(?:đang\s+)?sống|chỗ ở|thành phố)\b", re.IGNORECASE)),
    ("profession", re.compile(r"\b(?:nghề|công việc|làm gì|làm nghề)\b", re.IGNORECASE)),
    ("response_style", re.compile(r"\b(?:style|kiểu trả lời|phong cách|cách trả lời)\b", re.IGNORECASE)),
    ("interests", re.compile(r"\b(?:quan tâm|sở thích|kỹ thuật)\b", re.IGNORECASE)),
    ("favorite_drink", re.compile(r"\b(?:đồ uống|thức uống|uống gì)\b", re.IGNORECASE)),
    ("favorite_food", re.compile(r"\b(?:món ăn|ăn gì)\b", re.IGNORECASE)),
    ("pet", re.compile(r"\b(?:nuôi|thú cưng|con gì)\b", re.IGNORECASE)),
)

_QUESTION_INTENT_RE = re.compile(
    r"(?:\?|\b(?:nhắc lại|hãy nhắc|tóm tắt ngắn về mình|mô tả ngắn gọn mình|tên gì|ở đâu|làm nghề gì|là gì|nuôi con gì|đâu mới là|như thế nào|phải không|đúng không|(?:có\s+)?biết\b.+\bkhông|còn ở\b.+\bkhông|có sống ở\b.+\bkhông|thử nhớ lại xem)\b)",
    re.IGNORECASE,
)


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B (CP3): three-layer memory (within-session + persistent `User.md` + compact memory)."""

    def __init__(
        self,
        config: LabConfig | None = None,
        force_offline: bool = False,
        *,
        track_decay_metadata: bool = False,
    ) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.track_decay_metadata = track_decay_metadata
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # Map public thread_id -> user-scoped internal keys to isolate users sharing a thread name.
        self._scoped_threads_by_id: dict[str, list[str]] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def _scoped_thread_id(self, user_id: str, thread_id: str) -> str:
        scoped = f"{user_id}::{thread_id}"
        known = self._scoped_threads_by_id.setdefault(thread_id, [])
        if scoped not in known:
            known.append(scoped)
        return scoped

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between optional live mode (Bonus B3) and deterministic offline mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        scoped_keys = self._scoped_threads_by_id.get(thread_id, [])
        if not scoped_keys:
            return self.compact_memory.compaction_count(thread_id)
        return sum(self.compact_memory.compaction_count(key) for key in scoped_keys)

    def _persist_extracted_facts(self, user_id: str, message: str) -> dict[str, str]:
        candidates = extract_profile_candidates(message)
        threshold = self.config.confidence_threshold
        updates = extract_profile_updates(message, confidence_threshold=threshold)
        if updates:
            conf_map = {
                c.key: c.confidence
                for c in candidates
                if c.confidence >= threshold and c.key in updates
            }
            self.profile_store.upsert_facts(
                user_id,
                updates,
                confidences=conf_map,
                track_decay_metadata=self.track_decay_metadata,
            )
        return updates

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        cleaned_message = normalize_text(message)
        scoped_thread = self._scoped_thread_id(user_id, thread_id)

        # 1-2. Extract stable facts (respecting confidence threshold) and persist to User.md
        updates = self._persist_extracted_facts(user_id, cleaned_message)

        # 3. Append user message to compact memory (which compacts older history if over threshold)
        self.compact_memory.append(scoped_thread, "user", cleaned_message)

        # 4. Estimate prompt context load: User.md + summary + recent kept messages (current user msg once)
        turn_prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Generate deterministic response using persisted profile + compact context
        response_text = self._offline_response(user_id, thread_id, cleaned_message, updates=updates)

        # 6. Append assistant reply and update counters
        self.compact_memory.append(scoped_thread, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(cleaned_message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        scoped_thread = self._scoped_thread_id(user_id, thread_id)
        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx.get("summary", ""))
        recent_messages: list[dict[str, str]] = ctx.get("messages", [])  # type: ignore[assignment]

        total = estimate_tokens(profile_text) + estimate_tokens(summary_text)
        for msg in recent_messages:
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def _requested_fields(self, message: str) -> list[str]:
        fields: list[str] = []
        for key, pattern in _RECALL_FIELD_TRIGGERS:
            if pattern.search(message):
                fields.append(key)
        if not fields and re.search(r"\b(?:tóm tắt|mô tả|nhắc lại)\b", message, re.IGNORECASE):
            fields = ["name", "location", "profession", "interests", "response_style"]
        return fields

    def _offline_response(
        self,
        user_id: str,
        thread_id: str,
        message: str,
        *,
        updates: dict[str, str] | None = None,
    ) -> str:
        # Always read from persistent disk storage (User.md) so instance restarts work cleanly.
        persisted_facts = self.profile_store.facts(user_id)

        if _QUESTION_INTENT_RE.search(message):
            requested = self._requested_fields(message)
            # If question asks about general user profile and we have facts, summarize cleanly.
            if not requested and persisted_facts:
                requested = list(persisted_facts.keys())

            items: list[tuple[str, str]] = []
            for key in requested:
                val = persisted_facts.get(key)
                if val:
                    label = PROFILE_FIELDS.get(key, key)
                    items.append((label, val))
                    if self.track_decay_metadata:
                        self.profile_store.touch_fact(user_id, key)

            if items:
                style = persisted_facts.get("response_style", "").casefold()
                if "bullet" in style and len(items) >= 2:
                    bullets = [f"- {label}: {val}" for label, val in items[:3]]
                    if len(items) > 3:
                        extra = "; ".join(f"{label}: {val}" for label, val in items[3:])
                        bullets[-1] = f"{bullets[-1]}; {extra}"
                    return "Theo hồ sơ hiện tại của bạn:\n" + "\n".join(bullets)
                summary_line = "; ".join(f"{label}: {val}" for label, val in items)
                return f"Theo hồ sơ hiện tại của bạn, {summary_line}."

            return "Mình chưa có thông tin phù hợp trong hồ sơ hiện tại của bạn."

        if updates:
            updated_labels = ", ".join(PROFILE_FIELDS.get(k, k) for k in updates)
            return f"Đã ghi nhận và cập nhật hồ sơ ({updated_labels})."
        return "Đã ghi nhận thông tin trong phiên hiện tại."

    def _maybe_build_langchain_agent(self, *, enable_tools: bool = True):
        """Bonus B3 (live mode): LangChain v1 `create_agent` + `InMemorySaver` + `SummarizationMiddleware`."""

        from langchain.agents import create_agent
        from langchain.agents.middleware import SummarizationMiddleware
        from langchain_core.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        store = self.profile_store

        tools_list = []
        if enable_tools:
            @tool
            def read_user_profile(user_id: str) -> str:
                """Đọc nội dung hồ sơ bền vững User.md của người dùng."""
                return store.read_text(user_id) or "(Chưa có hồ sơ)"

            @tool
            def edit_user_profile(user_id: str, old_text: str, new_text: str) -> str:
                """Sửa một đoạn nội dung trong User.md khi người dùng đính chính thông tin."""
                changed = store.edit_text(user_id, old_text, new_text)
                return "Đã cập nhật hồ sơ." if changed else "Không tìm thấy đoạn văn bản cần sửa."

            tools_list = [read_user_profile, edit_user_profile]

        summarizer = SummarizationMiddleware(
            model=model,
            trigger=[("tokens", self.config.compact_threshold_tokens)],
            keep=("messages", max(2, self.config.compact_keep_messages)),
        )

        return create_agent(
            model=model,
            tools=tools_list,
            checkpointer=InMemorySaver(),
            middleware=[summarizer],
            system_prompt=(
                "Bạn là trợ lý AI cá nhân hóa có bộ nhớ 3 lớp (trong phiên, hồ sơ User.md bền vững và tóm tắt nén). "
                "Luôn ưu tiên thông tin hiện tại mới nhất trong hồ sơ User.md được cung cấp; không lặp lại giá trị cũ "
                "đã bị đính chính hoặc thông tin nhiễu/câu đùa. Trả lời ngắn gọn bằng tiếng Việt theo đúng style người dùng."
            ),
        )

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        cleaned_message = normalize_text(message)
        scoped_thread = self._scoped_thread_id(user_id, thread_id)

        # Keep User.md deterministically synchronized before invoking the live LLM.
        self._persist_extracted_facts(user_id, cleaned_message)
        self.compact_memory.append(scoped_thread, "user", cleaned_message)

        profile_text = self.profile_store.read_text(user_id)
        ctx = self.compact_memory.context(scoped_thread)
        summary_text = str(ctx.get("summary", ""))

        injected_user_prompt = cleaned_message
        context_blocks: list[str] = []
        if profile_text.strip():
            context_blocks.append(f"[Hồ sơ User.md bền vững của {user_id}]\n{profile_text.strip()}")
        if summary_text.strip():
            context_blocks.append(f"[Tóm tắt lịch sử phiên trước đó]\n{summary_text.strip()}")
        if context_blocks:
            injected_user_prompt = "\n\n".join(context_blocks) + f"\n\n[Tin nhắn người dùng]\n{cleaned_message}"

        invoke_payload = {"messages": [{"role": "user", "content": injected_user_prompt}]}
        invoke_config = {"configurable": {"thread_id": f"advanced::{scoped_thread}"}}
        try:
            result = self.langchain_agent.invoke(invoke_payload, config=invoke_config)
        except Exception as exc:
            # Fallback for OpenAI-compatible endpoints that reject tool-calling schemas (HTTP 400).
            if "400" in str(exc) or "BadRequest" in type(exc).__name__ or "InvalidRequest" in type(exc).__name__:
                self.langchain_agent = self._maybe_build_langchain_agent(enable_tools=False)
                result = self.langchain_agent.invoke(invoke_payload, config=invoke_config)
            else:
                raise
        new_msgs = turn_messages(result.get("messages", []))
        response_text = normalize_text(message_text(new_msgs[-1]) if new_msgs else "")

        provider_input_tokens = input_tokens_from_usage(new_msgs)
        turn_prompt_tokens = (
            provider_input_tokens
            if provider_input_tokens is not None
            else self._estimate_prompt_context_tokens(user_id, thread_id)
        )

        self.compact_memory.append(scoped_thread, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(cleaned_message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + turn_prompt_tokens
        )

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
            "provider": self.config.model.provider,
            "model": self.config.model.model_name,
        }
