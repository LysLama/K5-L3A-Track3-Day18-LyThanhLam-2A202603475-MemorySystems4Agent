from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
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
    r"(?:\?|\b(?:nhắc lại|hãy nhắc|tóm tắt ngắn về mình|mô tả ngắn gọn mình|tên gì|ở đâu|làm nghề gì|là gì|nuôi con gì|đâu mới là|như thế nào|phải không|đúng không|(?:có\s+)?biết\b.+\bkhông|còn ở\b.+\bkhông|có sống ở\b.+\bkhông)\b)",
    re.IGNORECASE,
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


def _requested_fields(question: str) -> list[str]:
    fields: list[str] = []
    for key, pattern in _RECALL_FIELD_TRIGGERS:
        if pattern.search(question):
            fields.append(key)
    if not fields and re.search(r"\b(?:tóm tắt|mô tả|nhắc lại)\b", question, re.IGNORECASE):
        fields = ["name", "location", "profession", "interests", "response_style"]
    return fields


class BaselineAgent:
    """Agent A (CP2): within-session memory only, no persistent `User.md`, no compaction."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        self.langchain_agent = None
        if not force_offline and self.config.live_mode:
            self.langchain_agent = self._maybe_build_langchain_agent()

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Route between optional live mode (Bonus B3) and deterministic offline mode."""

        if not self.force_offline and self.langchain_agent is not None:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _facts_from_thread(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Extract facts strictly from prior turns inside this single thread only."""

        facts: dict[str, str] = {}
        for msg in messages:
            if msg.get("role") != "user":
                continue
            updates = extract_profile_updates(
                msg.get("content", ""),
                confidence_threshold=self.config.confidence_threshold,
            )
            facts.update(updates)
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        cleaned_message = normalize_text(message)

        # Append current user message once, then measure full thread prompt context.
        session.messages.append({"role": "user", "content": cleaned_message})
        turn_prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        if _QUESTION_INTENT_RE.search(cleaned_message):
            thread_facts = self._facts_from_thread(session.messages[:-1])
            requested = _requested_fields(cleaned_message)
            found_parts: list[str] = []
            for key in requested:
                if key in thread_facts:
                    label = PROFILE_FIELDS.get(key, key)
                    found_parts.append(f"{label}: {thread_facts[key]}")
            if found_parts:
                response_text = "Trong phiên hiện tại, mình ghi nhận: " + "; ".join(found_parts) + "."
            else:
                response_text = (
                    "Mình chưa có thông tin đó trong phiên trò chuyện hiện tại "
                    "vì Baseline không lưu bộ nhớ giữa các phiên."
                )
        else:
            response_text = "Mình đã ghi nhận nội dung trong phiên hiện tại."

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(cleaned_message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "offline",
        }

    def _maybe_build_langchain_agent(self):
        """Bonus B3 (live mode): LangChain v1 `create_agent` + `InMemorySaver` (no persistent profile)."""

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        return create_agent(
            model=model,
            tools=[],
            checkpointer=InMemorySaver(),
            system_prompt=(
                "Bạn là trợ lý AI hữu ích (Baseline). Chỉ sử dụng thông tin có trong phiên trò chuyện hiện tại. "
                "Nếu người dùng hỏi thông tin cá nhân chưa từng được nói trong phiên này, hãy nói rõ là bạn không có "
                "thông tin đó vì không lưu bộ nhớ qua phiên. Trả lời ngắn gọn bằng tiếng Việt."
            ),
        )

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        cleaned_message = normalize_text(message)
        session.messages.append({"role": "user", "content": cleaned_message})

        result = self.langchain_agent.invoke(
            {"messages": [{"role": "user", "content": cleaned_message}]},
            config={"configurable": {"thread_id": f"baseline::{user_id}::{thread_id}"}},
        )
        new_msgs = turn_messages(result.get("messages", []))
        response_text = message_text(new_msgs[-1]) if new_msgs else ""
        response_text = normalize_text(response_text)

        provider_input_tokens = input_tokens_from_usage(new_msgs)
        turn_prompt_tokens = (
            provider_input_tokens
            if provider_input_tokens is not None
            else sum(estimate_tokens(m["content"]) for m in session.messages)
        )

        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(cleaned_message) + estimate_tokens(response_text)
        session.prompt_tokens_processed += turn_prompt_tokens

        return {
            "response": response_text,
            "prompt_tokens": turn_prompt_tokens,
            "mode": "live",
            "provider": self.config.model.provider,
            "model": self.config.model.model_name,
        }
