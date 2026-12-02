from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
import unicodedata

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

_LABEL_TO_FIELD = {normalize_text(label).casefold(): key for key, label in PROFILE_FIELDS.items()}

# Multi-value fields that accumulate distinct preferences instead of overwriting everything.
_MULTI_VALUE_FIELDS = {"interests", "response_style"}

# Hedging / speculative phrases lower extraction confidence (Bonus B1).
_HEDGING_PATTERNS = (
    r"\bcó lẽ\b",
    r"\bhình như\b",
    r"\bchắc là\b",
    r"\bcó thể\b",
    r"\bnghe nói\b",
    r"\bđang cân nhắc\b",
    r"\bđang phân vân\b",
    r"\bbiết đâu\b",
    r"\bchưa chắc\b",
    r"\btạm đoán\b",
    r"\bnghĩ thử\b",
    r"\bmaybe\b",
    r"\bprobably\b",
)
_HEDGING_RE = re.compile("|".join(_HEDGING_PATTERNS), re.IGNORECASE)

# Question detection markers (used to avoid persisting questions as profile facts).
_QUESTION_END_RE = re.compile(r"\?\s*$")
_QUESTION_PHRASE_RE = re.compile(
    r"(?:"
    r"\b(?:phải không|đúng không|hay không|có không)\b"
    r"|\b(?:tên gì|ở đâu|làm nghề gì|nuôi con gì|là gì|như thế nào|đâu mới là)\b"
    r"|\bcó biết\b.+\bkhông\b"
    r"|\bcó sống ở\b.+\bkhông\b"
    r"|\bcòn ở\b.+\bkhông\b"
    r"|\bnhắc lại giúp\b"
    r"|\bnhắc lại\b.+\b(?:mình thích|của mình|tên mình)\b"
    r"|\bthử nhớ lại xem\b"
    r"|\btóm tắt ngắn về mình\b"
    r")",
    re.IGNORECASE,
)

# Noise / joke / non-residence / old-example filters.
_JOKE_OR_NOISE_RE = re.compile(
    r"(?:chỉ là câu đùa|đùa với|nói đùa|đùa thôi|đừng nói\b.+nữa|thông tin cũ|ví dụ cũ|đừng lấy\b)",
    re.IGNORECASE,
)
_NON_RESIDENCE_LOCATION_RE = re.compile(
    r"(?:chỉ là nơi|đi họp|công tác|du lịch|ghé thăm|bay ra|bay vào|không sống ở|không phải nơi ở|không còn ở|trước đó có nhắc|lúc đầu\b.+\bnói|ví dụ cũ|đừng lấy)",
    re.IGNORECASE,
)
_RESIDENCE_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:mình|tôi|em|tớ)\s+(?:đang\s+)?(?:sống\s+ở|ở)\b"
    r"|\b(?:đang\s+)?sống\s+ở\b"
    r"|\bhiện(?:\s+tại)?\s+(?:mình\s+)?(?:đang\s+)?(?:sống\s+)?ở\b"
    r"|\bvẫn\s+(?:đang\s+)?(?:sống\s+)?ở\b"
    r"|\bchuyển\s+(?:sang|về|tới|đến|ra|vào)(?:\s+sống)?(?:\s+ở)?\b"
    r"|\bnơi ở(?:\s+hiện tại)?\s+(?:là|đã cập nhật)\b"
    r"|\bđang làm việc ở\b"
    r"|\bcập nhật\s+từ\b.+\bsang\b"
    r")",
    re.IGNORECASE,
)

_NON_PROFESSION_PREFIXES = (
    "việc",
    "sạch",
    "bài",
    "đúng",
    "sai",
    "thử",
    "quen",
    "rõ",
    "mẫu",
    "gì",
    "sao",
    "được",
    "lại",
    "hơn",
    "thêm",
    "cho",
    "người",
    "chuyện",
    "lỗi",
    "memory",
    "user.md",
    "một",
    "nghiệp",
    "cũ",
    "mới",
    "hiện",
)

_STYLE_KEYWORDS: tuple[tuple[str, str], ...] = (
    (r"\b3\s*bullet(?:\s+ngắn)?\b", "3 bullet ngắn"),
    (r"\bbullet\s+ngắn\b", "bullet ngắn"),
    (r"\bcó\s+bullet\b", "có bullet"),
    (r"\bngắn\s+gọn\b", "ngắn gọn"),
    (r"\btrả\s+lời\s+ngắn\b|\bcâu\s+trả\s+lời\s+ngắn\b|\bgiữ\s+câu\s+trả\s+lời\s+gọn\b", "ngắn gọn"),
    (r"\brõ\s+ý\b", "rõ ý"),
    (r"\bcó\s+cấu\s+trúc\b", "có cấu trúc"),
    (r"\bví\s+dụ\s+thực\s+tế\b", "có ví dụ thực tế"),
    (r"\bví\s+dụ\s+thực\s+chiến\b", "có ví dụ thực chiến"),
    (r"\b(?:nhấn|so sánh|bám)\s+(?:vào\s+)?trade-off\b|\btrade-off\b", "so sánh trade-off"),
    (r"\bphần\s+định\s+lượng\b", "có phần định lượng"),
    (r"\bví\s+dụ\s+số\s+liệu\b", "có ví dụ số liệu"),
)

_KNOWN_DRINKS_RE = re.compile(
    r"\b(cà phê sữa đá|cà phê đen|cà phê trứng|cà phê muối|cà phê|trà sữa|trà đào|trà xanh|trà ô long|matcha|nước cam|sinh tố|trà chanh)\b",
    re.IGNORECASE,
)

_NAME_STOP_WORDS = {
    "và",
    "hiện",
    "đang",
    "ở",
    "làm",
    "nghề",
    "nơi",
    "nhé",
    "nha",
    "ạ",
    "thích",
    "sống",
    "là",
    "có",
    "muốn",
    "nhưng",
    "còn",
    "với",
    "cho",
    "từ",
    "mình",
}

_SAFE_USER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_UNSAFE_USER_CHARS_RE = re.compile(r"(?:\.\.|[/\\:\x00])")


@dataclass
class ProfileFactCandidate:
    """Candidate fact extracted from user text with confidence metadata (Bonus B1)."""

    key: str
    value: str
    confidence: float
    source_sentence: str
    reason: str = "explicit_assertion"


@dataclass
class FactDecayRecord:
    """Deterministic timestamp/frequency record for controlled memory decay (Bonus B2)."""

    key: str
    value: str
    confidence: float
    updated_at: float
    last_accessed_at: float
    access_count: int = 1
    pinned: bool = False


def estimate_tokens(text: str) -> int:
    """Deterministic token estimator shared by Baseline, Advanced, and CompactMemoryManager.

    - Empty or whitespace-only text returns 0.
    - Non-empty text approximates tokens at ~4 characters per token (rounded up, min 1).
    """

    cleaned = normalize_text(text)
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def _norm_key(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").strip().casefold()


def _clean_value(text: str) -> str:
    cleaned = normalize_text(text).strip(" .,:;!?\"'()[]")
    return cleaned


def _merge_multi_value(existing: str, incoming: str, max_items: int = 8) -> str:
    """Merge comma-separated preference items without duplicates."""

    parts: list[str] = []
    seen: set[str] = set()
    for raw in (existing, incoming):
        for item in re.split(r"\s*,\s*", raw or ""):
            cleaned = _clean_value(item)
            if not cleaned:
                continue
            key = _norm_key(cleaned)
            if key in seen:
                continue
            # Avoid redundant shorter phrase if a more specific variant is already present
            if any(key in s and len(s) > len(key) for s in seen):
                continue
            # Replace an older less-specific item if the new one subsumes it (e.g. "bullet ngắn" -> "3 bullet ngắn")
            parts = [p for p in parts if not (_norm_key(p) in key and len(key) > len(_norm_key(p)))]
            seen = {_norm_key(p) for p in parts}
            parts.append(cleaned)
            seen.add(key)
    return ", ".join(parts[:max_items])


def compute_retention_score(
    record: FactDecayRecord,
    now_epoch: float,
    half_life_days: float = 30.0,
    reinforcement_alpha: float = 0.25,
) -> float:
    """Compute Ebbinghaus-style retention score in [0.0, 1.0] for Bonus B2.

    R(t) = min(1.0, confidence * 2^(-delta_days / half_life_days) * (1 + alpha * ln(1 + access_count)))
    Pinned facts never decay below their base confidence.
    """

    if record.pinned:
        return min(1.0, max(0.0, record.confidence))
    if half_life_days <= 0:
        raise ValueError("half_life_days must be positive")
    reference_ts = max(record.updated_at, record.last_accessed_at)
    delta_days = max(0.0, (now_epoch - reference_ts) / 86400.0)
    decay_factor = math.pow(2.0, -delta_days / half_life_days)
    frequency_boost = 1.0 + reinforcement_alpha * math.log1p(max(0, record.access_count))
    return min(1.0, max(0.0, record.confidence * decay_factor * frequency_boost))


@dataclass
class UserProfileStore:
    """Persistent markdown storage for per-user `User.md` profiles."""

    root_dir: Path

    def _safe_user_folder(self, user_id: str) -> str:
        raw = unicodedata.normalize("NFC", user_id or "").strip()
        if not raw or _UNSAFE_USER_CHARS_RE.search(raw):
            raise ValueError(f"Unsafe or empty user_id: {user_id!r}")
        if _SAFE_USER_RE.match(raw):
            return raw
        # Distinct valid IDs with Unicode or punctuation get a deterministic hash suffix to prevent collisions.
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", raw).strip("_") or "user"
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        return f"{slug[:40]}_{digest}"

    def path_for(self, user_id: str) -> Path:
        folder = self._safe_user_folder(user_id)
        root_resolved = self.root_dir.resolve()
        candidate = (self.root_dir / folder / "User.md").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ValueError(f"Profile path escapes root_dir for user_id={user_id!r}")
        return self.root_dir / folder / "User.md"

    def _meta_path_for(self, user_id: str) -> Path:
        return self.path_for(user_id).with_name(".memory_meta.json")

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        path = self.path_for(user_id)
        if not path.exists():
            return False
        current = path.read_text(encoding="utf-8")
        if search_text not in current:
            return False
        updated = current.replace(search_text, replacement, 1)
        self.write_text(user_id, updated)
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        if not path.exists():
            return 0
        return path.stat().st_size

    def facts(self, user_id: str) -> dict[str, str]:
        """Parse structured key -> value facts stored in `User.md`."""

        content = self.read_text(user_id)
        if not content.strip():
            return {}
        parsed: dict[str, str] = {}
        for line in content.splitlines():
            stripped = line.strip()
            # Format: - **<Label> (`<key>`)**: <value>  OR  - **<Label>**: <value>  OR  - <key>: <value>
            match = re.match(r"^-\s+\*\*([^*]+?)\*\*:\s*(.+)$", stripped)
            if match:
                raw_label = match.group(1).strip()
                value = _clean_value(match.group(2))
                key_match = re.search(r"`([a-z0-9_]+)`", raw_label)
                if key_match:
                    key = key_match.group(1)
                else:
                    key = _LABEL_TO_FIELD.get(_norm_key(raw_label), _norm_key(raw_label))
                if key and value:
                    parsed[key] = value
                continue
            simple = re.match(r"^-\s+([a-zA-Z0-9_]+):\s*(.+)$", stripped)
            if simple:
                key = simple.group(1).strip().casefold()
                value = _clean_value(simple.group(2))
                if key and value:
                    parsed[key] = value
        return parsed

    def render_profile(self, user_id: str, facts_map: dict[str, str]) -> str:
        """Render a compact, readable Markdown representation for `User.md`."""

        if not facts_map:
            return ""
        lines = [f"# User Profile ({user_id})", ""]
        ordered_keys = [k for k in PROFILE_FIELDS if k in facts_map] + [
            k for k in facts_map if k not in PROFILE_FIELDS
        ]
        for key in ordered_keys:
            value = _clean_value(facts_map[key])
            if not value:
                continue
            label = PROFILE_FIELDS.get(key, key)
            lines.append(f"- **{label} (`{key}`)**: {value}")
        return "\n".join(lines) + "\n"

    def upsert_facts(
        self,
        user_id: str,
        updates: dict[str, str],
        *,
        confidences: dict[str, float] | None = None,
        now_epoch: float | None = None,
        track_decay_metadata: bool = False,
    ) -> Path:
        """Merge or update structured facts in `User.md` (with correction replacement)."""

        current = self.facts(user_id)
        changed = False
        for key, raw_value in updates.items():
            value = _clean_value(raw_value)
            if not value:
                continue
            if key in _MULTI_VALUE_FIELDS and key in current:
                merged = _merge_multi_value(current[key], value)
                if merged != current[key]:
                    current[key] = merged
                    changed = True
            elif key == "pet" and key in current:
                # Avoid degrading a rich pet description ("corgi tên Bơ") into just a nickname ("Bơ").
                if _norm_key(value) in _norm_key(current[key]) and len(current[key]) > len(value):
                    continue
                if current[key] != value:
                    current[key] = value
                    changed = True
            else:
                if current.get(key) != value:
                    current[key] = value
                    changed = True

        path = self.path_for(user_id)
        if changed or (updates and not path.exists()):
            self.write_text(user_id, self.render_profile(user_id, current))

        if track_decay_metadata and updates:
            self.record_fact_metadata(
                user_id,
                updates=updates,
                confidences=confidences or {},
                now_epoch=now_epoch,
            )
        return path

    # ------------------------------------------------------------------
    # Bonus B2: Controlled Memory Decay metadata helpers (opt-in)
    # ------------------------------------------------------------------

    def load_decay_records(self, user_id: str) -> dict[str, FactDecayRecord]:
        meta_path = self._meta_path_for(user_id)
        if not meta_path.exists():
            return {}
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        records: dict[str, FactDecayRecord] = {}
        for key, item in raw.items():
            records[key] = FactDecayRecord(
                key=key,
                value=str(item["value"]),
                confidence=float(item.get("confidence", 0.9)),
                updated_at=float(item.get("updated_at", 0.0)),
                last_accessed_at=float(item.get("last_accessed_at", item.get("updated_at", 0.0))),
                access_count=int(item.get("access_count", 1)),
                pinned=bool(item.get("pinned", False)),
            )
        return records

    def save_decay_records(self, user_id: str, records: dict[str, FactDecayRecord]) -> Path:
        meta_path = self._meta_path_for(user_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            key: {
                "value": rec.value,
                "confidence": rec.confidence,
                "updated_at": rec.updated_at,
                "last_accessed_at": rec.last_accessed_at,
                "access_count": rec.access_count,
                "pinned": rec.pinned,
            }
            for key, rec in records.items()
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta_path

    def record_fact_metadata(
        self,
        user_id: str,
        updates: dict[str, str],
        confidences: dict[str, float] | None = None,
        now_epoch: float | None = None,
        pinned_keys: set[str] | None = None,
    ) -> dict[str, FactDecayRecord]:
        ts = float(time.time() if now_epoch is None else now_epoch)
        records = self.load_decay_records(user_id)
        conf_map = confidences or {}
        pins = pinned_keys or set()
        current_facts = self.facts(user_id)
        for key, value in updates.items():
            effective_val = current_facts.get(key, _clean_value(value))
            conf = float(conf_map.get(key, 0.92))
            if key in records:
                rec = records[key]
                rec.value = effective_val
                rec.confidence = max(rec.confidence, conf) if rec.value == effective_val else conf
                rec.updated_at = ts
                rec.last_accessed_at = ts
                rec.access_count += 1
                if key in pins:
                    rec.pinned = True
            else:
                records[key] = FactDecayRecord(
                    key=key,
                    value=effective_val,
                    confidence=conf,
                    updated_at=ts,
                    last_accessed_at=ts,
                    access_count=1,
                    pinned=key in pins,
                )
        self.save_decay_records(user_id, records)
        return records

    def touch_fact(self, user_id: str, key: str, now_epoch: float | None = None) -> None:
        """Record a recall/access event to reinforce a fact against decay."""

        ts = float(time.time() if now_epoch is None else now_epoch)
        records = self.load_decay_records(user_id)
        if key in records:
            records[key].last_accessed_at = ts
            records[key].access_count += 1
            self.save_decay_records(user_id, records)

    def apply_memory_decay(
        self,
        user_id: str,
        now_epoch: float,
        *,
        half_life_days: float = 30.0,
        min_retention: float = 0.25,
        reinforcement_alpha: float = 0.25,
    ) -> dict[str, object]:
        """Prune stale facts whose retention falls below `min_retention` and rewrite `User.md`.

        Returns a report dict with `retained`, `decayed`, and `scores` for transparent auditing.
        """

        records = self.load_decay_records(user_id)
        current_facts = self.facts(user_id)
        scores: dict[str, float] = {}
        retained: dict[str, str] = {}
        decayed: dict[str, str] = {}

        for key, value in current_facts.items():
            rec = records.get(key)
            if rec is None:
                scores[key] = 1.0
                retained[key] = value
                continue
            score = round(
                compute_retention_score(
                    rec,
                    now_epoch=now_epoch,
                    half_life_days=half_life_days,
                    reinforcement_alpha=reinforcement_alpha,
                ),
                4,
            )
            scores[key] = score
            if score >= min_retention:
                retained[key] = value
            else:
                decayed[key] = value

        if decayed:
            self.write_text(user_id, self.render_profile(user_id, retained))
            for key in decayed:
                records.pop(key, None)
            self.save_decay_records(user_id, records)

        return {"retained": retained, "decayed": decayed, "scores": scores}


# ---------------------------------------------------------------------------
# Fact Extraction Helpers (CP1 + Bonus B1 Confidence Scoring)
# ---------------------------------------------------------------------------


def _is_question(sentence: str) -> bool:
    s = normalize_text(sentence)
    if not s:
        return True
    if _QUESTION_END_RE.search(s):
        return True
    if _QUESTION_PHRASE_RE.search(s):
        return True
    return False


def _sentence_confidence(sentence: str, *, is_correction: bool = False) -> float:
    if _HEDGING_RE.search(sentence):
        return 0.45
    if is_correction:
        return 0.97
    return 0.92


def _extract_name(sentence: str) -> tuple[str, float] | None:
    # Avoid matching pet names like "một bé corgi tên Bơ" or "con mèo tên Miu".
    if re.search(r"\b(?:bé|con|chú)\s+[\wÀ-ỹ]+\s+tên\b", sentence, re.IGNORECASE):
        return None
    patterns = (
        r"(?:mình|tôi|em|tớ)\s+tên(?:\s+là)?\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        r"\btên(?:\s+(?:của\s+)?(?:mình|tôi|em|tớ))?\s+là\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        r"(?:nhắc lại[^:]*:|thứ\s+\w+,)\s*tên\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence)
        if not match:
            continue
        raw_tokens = match.group(1).strip().split()
        kept: list[str] = []
        for token in raw_tokens:
            if _norm_key(token) in _NAME_STOP_WORDS:
                break
            kept.append(token)
        name = _clean_value(" ".join(kept))
        if name and len(name) >= 2:
            return name, _sentence_confidence(sentence)
    return None


def _extract_location(sentence: str) -> tuple[str, float, bool] | None:
    """Extract current residence location, filtering meetings/jokes/old locations."""

    low = _norm_key(sentence)
    # Explicit warning not to update location from an example
    if re.search(r"(?:đừng lấy|ví dụ cũ|chỉ là nơi|không phải nơi ở|không sống ở đó)", low):
        # Check if there is still a positive correction clause in the same sentence? Usually those sentences are pure warnings.
        if not re.search(r"(?:chuyển sang|đang sống ở|đang ở|hiện ở|cập nhật từ)", low):
            return None

    locations = find_known_locations(sentence)

    # 1. Explicit correction pattern: "từ <Old> sang <New>" / "chuyển sang (sống ở) <New>"
    corr_from_to = re.search(
        r"(?:từ\s+.+?\s+sang|chuyển\s+(?:sang|về|tới|đến|ra|vào)(?:\s+sống)?(?:\s+ở)?)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
        sentence,
    )
    if corr_from_to:
        cand_text = corr_from_to.group(1)
        known_in_cand = find_known_locations(cand_text)
        if known_in_cand:
            return known_in_cand[0][0], _sentence_confidence(sentence, is_correction=True), True
        # Allow an unlisted proper-noun city when preceded by an explicit residence transfer verb
        if re.search(r"chuyển\s+(?:sang|về|tới|đến|ra|vào)\s+sống\s+ở", low):
            cleaned = _clean_value(cand_text)
            if cleaned:
                return cleaned, _sentence_confidence(sentence, is_correction=True), True

    # 2. Split into clauses so negation/noise on one clause does not poison the positive clause.
    clauses = re.split(r"(?:\s*[,;]\s*|\s+(?:nhưng|chứ|còn|dù)\s+)", sentence)
    positive_candidates: list[tuple[str, bool]] = []
    negated_locations: set[str] = set()

    for clause in clauses:
        clause_locs = [loc for loc, _ in find_known_locations(clause)]
        if not clause_locs:
            # Check unknown city after explicit "đang sống ở <City>"
            m_city = re.search(
                r"(?:đang\s+sống\s+ở|mình\s+sống\s+ở|nơi\s+ở\s+hiện\s+tại\s+là)\s+([A-ZÀ-Ỹ][\wÀ-ỹ]*(?:\s+[A-ZÀ-Ỹ][\wÀ-ỹ]*){0,3})",
                clause,
            )
            if m_city and not _NON_RESIDENCE_LOCATION_RE.search(clause):
                city = _clean_value(m_city.group(1))
                if city:
                    positive_candidates.append((city, "hiện tại" in _norm_key(clause)))
            continue

        if _NON_RESIDENCE_LOCATION_RE.search(clause):
            for loc in clause_locs:
                negated_locations.add(_norm_key(loc))
            continue

        if _RESIDENCE_CUE_RE.search(clause):
            is_corr = bool(re.search(r"\b(?:giờ|hiện tại|từ tuần này|chuyển sang|đã cập nhật)\b", clause, re.IGNORECASE))
            for loc in clause_locs:
                if _norm_key(loc) not in negated_locations:
                    positive_candidates.append((loc, is_corr))

    # Filter out any location that was explicitly negated elsewhere in the same sentence.
    valid = [(loc, is_corr) for loc, is_corr in positive_candidates if _norm_key(loc) not in negated_locations]
    if valid:
        chosen, is_corr = valid[-1]
        return chosen, _sentence_confidence(sentence, is_correction=is_corr), is_corr

    # Fallback when known locations exist and sentence has residence cue without non-residence noise
    if locations and _RESIDENCE_CUE_RE.search(sentence) and not _NON_RESIDENCE_LOCATION_RE.search(sentence):
        chosen = locations[-1][0]
        return chosen, _sentence_confidence(sentence, is_correction=False), False

    return None


def _clean_profession_phrase(raw: str) -> str:
    text = normalize_text(raw)
    # Trim trailing modifiers/clauses
    text = re.split(
        r"\b(?:cho|tại|ở|với|vì|để|nữa|nhé|nha|ạ|không đổi|chứ không|mà|nên|khi|trong)\b|[,;:.!?]",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    cleaned = _clean_value(text)
    if not cleaned:
        return ""
    low = _norm_key(cleaned)
    first_word = low.split()[0]
    if first_word in _NON_PROFESSION_PREFIXES:
        return ""
    if len(cleaned) < 3 or len(cleaned.split()) > 5:
        return ""
    return cleaned


def _extract_profession(sentence: str) -> tuple[str, float, bool] | None:
    """Extract current profession while rejecting jokes, old roles, and non-job phrases."""

    low = _norm_key(sentence)
    if re.search(r"\b(?:đừng nói|thông tin cũ|giống case)\b", low):
        return None

    clauses = re.split(r"(?:\s*[,;]\s*|\s+(?:nhưng|chứ|còn|dù)\s+)", sentence)
    negated_roles: set[str] = set()
    positive_roles: list[tuple[str, bool]] = []

    for clause in clauses:
        clow = _norm_key(clause)
        if re.search(r"(?:chỉ là câu đùa|đùa với|nói đùa|không còn làm|không phải|hay là chuyển sang)", clow):
            for m in re.finditer(
                r"(?:làm|chuyển sang|là)\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,40})",
                clause,
                re.IGNORECASE,
            ):
                role = _clean_profession_phrase(m.group(1))
                if role:
                    negated_roles.add(_norm_key(role))
            # Also catch "<role> chỉ là câu đùa"
            m_joke = re.match(r"^\s*([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,35}?)\s+chỉ là câu đùa", clause, re.IGNORECASE)
            if m_joke:
                role = _clean_profession_phrase(m_joke.group(1))
                if role:
                    negated_roles.add(_norm_key(role))
            continue

        # Positive patterns in clause
        patterns = (
            (r"\b(?:giờ|nay|hiện)?\s*chuyển\s+sang(?:\s+làm)?\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,45})", True),
            (r"\bnghề(?:\s+nghiệp)?(?:\s+hiện\s+tại)?(?:\s+của\s+mình)?(?:\s+thì)?(?:\s+vẫn)?\s+là\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,45})", True),
            (r"(?:^|[:,;]\s*)nghề\s+(?!nghiệp\b)([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,45})", False),
            (r"\b(?:mình|tôi|em|tớ)\s+(?:vẫn\s+)?(?:đang\s+)?làm(?:\s+nghề)?\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,45})", False),
            (r"\bvà\s+(?:đang\s+)?làm(?:\s+nghề)?\s+([A-Za-zÀ-ỹ0-9][A-Za-zÀ-ỹ0-9\s/+-]{2,45})", False),
        )
        for pattern, is_corr in patterns:
            match = re.search(pattern, clause, re.IGNORECASE)
            if not match:
                continue
            role = _clean_profession_phrase(match.group(1))
            if role and _norm_key(role) not in negated_roles:
                # Ignore locations accidentally matched after "chuyển sang" (e.g. "chuyển sang sống ở Huế")
                if find_known_locations(role):
                    continue
                if role.casefold().startswith(("sống", "ở ")):
                    continue
                positive_roles.append((role, is_corr))
                break

    valid = [(r, c) for r, c in positive_roles if _norm_key(r) not in negated_roles]
    if valid:
        chosen, is_corr = valid[-1]
        return chosen, _sentence_confidence(sentence, is_correction=is_corr), is_corr
    return None


def _extract_response_style(sentence: str) -> tuple[str, float] | None:
    low = _norm_key(sentence)
    has_style_context = bool(
        re.search(
            r"\b(?:trả lời|style trả lời|kiểu trả lời|cách giải thích|cách trình bày|giải thích kỹ thuật|câu trả lời|bullet|trade-off)\b",
            low,
        )
    )
    if not has_style_context:
        return None
    # Skip sentences that merely mention asking about style later without specifying one
    if re.search(r"\b(?:hỏi lại về style|nhớ luôn style|gồm tên, nghề)\b", low):
        return None

    matched_styles: list[str] = []
    for pattern, canonical in _STYLE_KEYWORDS:
        if re.search(pattern, sentence, re.IGNORECASE):
            if canonical not in matched_styles:
                matched_styles.append(canonical)

    if matched_styles:
        return _merge_multi_value("", ", ".join(matched_styles)), _sentence_confidence(sentence)

    # Generic fallback for arbitrary unseen style preferences (e.g. "Mình thích style trả lời bằng tiếng Anh.")
    generic = re.search(
        r"(?:style trả lời|trả lời)\s+(?:mình thích\s+)?(?:là|theo kiểu|theo dạng|bằng)\s+([^.,;!?]{3,60})",
        sentence,
        re.IGNORECASE,
    )
    if generic:
        style_val = _clean_value(generic.group(1))
        if style_val:
            return style_val, _sentence_confidence(sentence)
    return None


def _extract_favorite_drink(sentence: str) -> tuple[str, float] | None:
    low = _norm_key(sentence)
    m_explicit = re.search(r"đồ uống yêu thích(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)", sentence, re.IGNORECASE)
    if m_explicit:
        val = _clean_value(m_explicit.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    if re.search(r"\b(?:thích|vẫn uống|hay uống|yêu thích)\b", low):
        m_drink = _KNOWN_DRINKS_RE.search(sentence)
        if m_drink:
            return _clean_value(m_drink.group(1)), _sentence_confidence(sentence)
    return None


def _extract_favorite_food(sentence: str) -> tuple[str, float] | None:
    m_explicit = re.search(r"món ăn yêu thích(?:\s+của\s+mình)?\s+là\s+([^.,;!?]+)", sentence, re.IGNORECASE)
    if m_explicit:
        val = _clean_value(m_explicit.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    m_ruot = re.search(r"ăn\s+([^.,;!?]{2,40}?)\s+và\s+thấy\s+đúng\s+là\s+món\s+ruột", sentence, re.IGNORECASE)
    if m_ruot:
        val = _clean_value(m_ruot.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    m_like_food = re.search(r"(?:mình\s+)?thích\s+ăn\s+([^.,;!?]{2,40})", sentence, re.IGNORECASE)
    if m_like_food:
        val = _clean_value(m_like_food.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    return None


def _extract_pet(sentence: str) -> tuple[str, float] | None:
    m_nuoi = re.search(
        r"(?:mình\s+)?(?:có\s+)?nuôi\s+(?:một\s+)?(?:bé|con|chú|em)?\s*([^.,;!?]{2,50})",
        sentence,
        re.IGNORECASE,
    )
    if m_nuoi:
        val = _clean_value(m_nuoi.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    m_pet = re.search(r"thú cưng(?:\s+của\s+mình)?\s+là\s+([^.,;!?]{2,50})", sentence, re.IGNORECASE)
    if m_pet:
        val = _clean_value(m_pet.group(1))
        if val:
            return val, _sentence_confidence(sentence)
    return None


def _extract_interests(sentence: str) -> tuple[str, float] | None:
    low = _norm_key(sentence)
    # Skip meta/style-only or non-interest sentences
    if re.search(r"\b(?:không thích|style trả lời|kiểu trả lời|món ăn yêu thích|đồ uống yêu thích)\b", low):
        return None
    patterns = (
        r"(?:mình\s+)?(?:vẫn\s+)?(?:đang\s+)?quan tâm(?:\s+nhiều)?\s+(?:đến|tới)\s+([^.!?]+)",
        r"(?:mình|tôi|em|tớ)\s+(?:còn\s+|vẫn\s+)?(?<!giải\s)\bthích\s+([^.!?]+)",
    )
    for pattern in patterns:
        match = re.search(pattern, sentence, re.IGNORECASE)
        if not match:
            continue
        raw = match.group(1)
        # Skip clauses that are about style/formatting/news rather than interests
        raw_low = _norm_key(raw)
        if re.match(r"^(?:cách giải thích|kiểu khái quát|tin này|so sánh giữa|trả lời|câu trả lời|ăn\b|hơn là)", raw_low):
            continue
        # Split into individual interest tokens
        raw = re.split(r"\b(?:vì|nên|khi|để|nhưng|hơn là)\b", raw, maxsplit=1, flags=re.IGNORECASE)[0]
        chunks = re.split(r"\s*(?:,|và)\s*", raw)
        kept: list[str] = []
        for chunk in chunks:
            cleaned = _clean_value(chunk)
            if not cleaned:
                continue
            clow = _norm_key(cleaned)
            # Exclude drink names, style phrases, and generic filler
            if _KNOWN_DRINKS_RE.fullmatch(cleaned):
                continue
            if clow in {"kỹ thuật", "công nghệ", "nhiều"}:
                continue
            if any(marker in clow for marker in ("cách giải thích", "cách trình bày", "ngắn gọn", "bullet", "ví dụ thực", "bạn thử")):
                continue
            if len(cleaned) <= 45:
                kept.append(cleaned)
        if kept:
            return _merge_multi_value("", ", ".join(kept)), _sentence_confidence(sentence)
    return None


def extract_profile_candidates(message: str) -> list[ProfileFactCandidate]:
    """Extract candidate profile facts with per-fact confidence scores (Bonus B1)."""

    if not message or not message.strip():
        return []
    candidates: list[ProfileFactCandidate] = []
    for sentence in split_sentences(message):
        if _is_question(sentence):
            continue

        name_hit = _extract_name(sentence)
        if name_hit:
            candidates.append(ProfileFactCandidate("name", name_hit[0], name_hit[1], sentence, "name_pattern"))

        loc_hit = _extract_location(sentence)
        if loc_hit:
            candidates.append(
                ProfileFactCandidate(
                    "location",
                    loc_hit[0],
                    loc_hit[1],
                    sentence,
                    "location_correction" if loc_hit[2] else "location_assertion",
                )
            )

        prof_hit = _extract_profession(sentence)
        if prof_hit:
            candidates.append(
                ProfileFactCandidate(
                    "profession",
                    prof_hit[0],
                    prof_hit[1],
                    sentence,
                    "profession_correction" if prof_hit[2] else "profession_assertion",
                )
            )

        style_hit = _extract_response_style(sentence)
        if style_hit:
            candidates.append(ProfileFactCandidate("response_style", style_hit[0], style_hit[1], sentence, "style_pref"))

        drink_hit = _extract_favorite_drink(sentence)
        if drink_hit:
            candidates.append(ProfileFactCandidate("favorite_drink", drink_hit[0], drink_hit[1], sentence, "drink_pref"))

        food_hit = _extract_favorite_food(sentence)
        if food_hit:
            candidates.append(ProfileFactCandidate("favorite_food", food_hit[0], food_hit[1], sentence, "food_pref"))

        pet_hit = _extract_pet(sentence)
        if pet_hit:
            candidates.append(ProfileFactCandidate("pet", pet_hit[0], pet_hit[1], sentence, "pet_fact"))

        interest_hit = _extract_interests(sentence)
        if interest_hit:
            candidates.append(ProfileFactCandidate("interests", interest_hit[0], interest_hit[1], sentence, "interests"))

    return candidates


def extract_profile_updates(message: str, confidence_threshold: float = 0.7) -> dict[str, str]:
    """Convert raw user text into stable profile facts passing `confidence_threshold`.

    Questions, jokes, temporary meeting locations, negated old facts, and low-confidence
    hedged statements below `confidence_threshold` are excluded.
    """

    updates: dict[str, str] = {}
    for cand in extract_profile_candidates(message):
        if cand.confidence < confidence_threshold:
            continue
        if cand.key in _MULTI_VALUE_FIELDS and cand.key in updates:
            updates[cand.key] = _merge_multi_value(updates[cand.key], cand.value)
        else:
            updates[cand.key] = cand.value
    return updates


# ---------------------------------------------------------------------------
# Compact Memory Summarizer & Manager (CP1)
# ---------------------------------------------------------------------------


def _compress_snippet(text: str, max_chars: int = 96) -> str:
    cleaned = normalize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_summary_sections(summary: str) -> tuple[dict[str, str], list[str]]:
    """Split an existing summary into (pinned_facts, rolling_notes)."""

    pinned: dict[str, str] = {}
    notes: list[str] = []
    if not summary or not summary.strip():
        return pinned, notes
    for line in summary.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Facts:"):
            body = stripped[len("Facts:") :].strip()
            for part in body.split(" | "):
                if "=" in part:
                    k, v = part.split("=", 1)
                    k, v = k.strip(), v.strip()
                    if k and v:
                        pinned[k] = v
            continue
        if stripped.startswith("- "):
            notes.append(stripped[2:].strip())
        elif not stripped.startswith("Tóm tắt"):
            notes.append(stripped)
    return pinned, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Create a bounded, fact-preserving compact summary of older messages."""

    if not messages:
        return ""

    pinned_facts: dict[str, str] = {}
    notes: list[str] = []
    seen_notes: set[str] = set()

    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        content = normalize_text(str(msg.get("content", "")))
        if not content:
            continue

        if role == "user":
            facts = extract_profile_updates(content)
            for key, value in facts.items():
                if key in _MULTI_VALUE_FIELDS and key in pinned_facts:
                    pinned_facts[key] = _merge_multi_value(pinned_facts[key], value)
                else:
                    pinned_facts[key] = value

        # Keep concise, deduplicated highlight lines (favoring user turns over repetitive acks)
        if role == "user" or len(notes) < max_items:
            snippet = f"{role}: {_compress_snippet(content, max_chars=84)}"
            norm_snip = _norm_key(snippet)
            if norm_snip not in seen_notes:
                seen_notes.add(norm_snip)
                notes.append(snippet)

    # Cap rolling notes to keep summary strictly shorter than long histories
    kept_notes = notes[-max(1, max_items) :] if notes else []

    lines: list[str] = []
    if pinned_facts:
        fact_items = [f"{k}={v}" for k, v in pinned_facts.items()]
        lines.append("Facts: " + " | ".join(fact_items))
    for note in kept_notes:
        lines.append(f"- {note}")
    return "\n".join(lines).strip()


def _merge_summaries(existing_summary: str, older_messages: list[dict[str, str]], max_items: int = 4) -> str:
    """Merge existing summary with newly evicted messages while keeping size bounded."""

    prev_facts, prev_notes = _parse_summary_sections(existing_summary)
    new_summary = summarize_messages(older_messages, max_items=max_items)
    new_facts, new_notes = _parse_summary_sections(new_summary)

    merged_facts = dict(prev_facts)
    for key, value in new_facts.items():
        if key in _MULTI_VALUE_FIELDS and key in merged_facts:
            merged_facts[key] = _merge_multi_value(merged_facts[key], value)
        else:
            merged_facts[key] = value

    combined_notes: list[str] = []
    seen: set[str] = set()
    for note in [*prev_notes, *new_notes]:
        key = _norm_key(note)
        if key and key not in seen:
            seen.add(key)
            combined_notes.append(note)

    # Keep rolling notes strictly bounded so repeated compactions never bloat prompt size.
    bounded_notes = combined_notes[-max(1, max_items) :]

    lines: list[str] = []
    if merged_facts:
        lines.append("Facts: " + " | ".join(f"{k}={v}" for k, v in merged_facts.items()))
    for note in bounded_notes:
        lines.append(f"- {note}")
    return "\n".join(lines).strip()


@dataclass
class CompactMemoryManager:
    """Manage per-thread recent messages and bounded summaries for long threads."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _ensure_thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {
                "messages": [],
                "summary": "",
                "compactions": 0,
            }
        return self.state[thread_id]

    def _context_tokens(self, thread_state: dict[str, object]) -> int:
        summary = str(thread_state["summary"])
        messages = thread_state["messages"]
        total = estimate_tokens(summary)
        for msg in messages:  # type: ignore[union-attr]
            total += estimate_tokens(str(msg.get("content", "")))
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread_state = self._ensure_thread(thread_id)
        messages: list[dict[str, str]] = thread_state["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        if self._context_tokens(thread_state) > self.threshold_tokens and len(messages) > self.keep_messages:
            keep = max(0, self.keep_messages)
            older = messages[:-keep] if keep > 0 else list(messages)
            recent = messages[-keep:] if keep > 0 else []
            if older:
                thread_state["summary"] = _merge_summaries(
                    str(thread_state["summary"]),
                    older,
                    max_items=4,
                )
                thread_state["messages"] = recent
                thread_state["compactions"] = int(thread_state["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            return {"messages": [], "summary": "", "compactions": 0}
        thread_state = self.state[thread_id]
        return {
            "messages": [dict(m) for m in thread_state["messages"]],  # type: ignore[union-attr]
            "summary": str(thread_state["summary"]),
            "compactions": int(thread_state["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        if thread_id not in self.state:
            return 0
        return int(self.state[thread_id]["compactions"])  # type: ignore[arg-type]
