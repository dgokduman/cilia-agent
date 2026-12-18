"""Small lesson memory for the reflection variant.

Each decision starts a fresh conversation, so experience carries over between decisions only through the
numeric HISTORY table (shown to both variants) and, in ``llm_reflection`` only, these lessons. The memory is
therefore the reflection variant's one extra channel and must stay short and readable. One fresh instance
per search: lessons never carry over between repeats or methods.
"""

from __future__ import annotations


class LessonMemory:
    def __init__(self, max_lessons: int = 8, max_chars: int = 280):
        if max_lessons < 1 or max_chars < 10:
            raise ValueError("max_lessons must be >= 1 and max_chars >= 10")
        self.max_lessons = max_lessons
        self.max_chars = max_chars
        self._items: list[tuple[str, str]] = []  # (trial_id, lesson), oldest first

    def add(self, trial_id: str, lesson: str) -> str:
        """Store a cleaned lesson (one line, at most max_chars) and keep only the most recent N."""
        clean = " ".join(str(lesson).split())  # removes newlines and repeated whitespace
        if len(clean) > self.max_chars:
            clean = clean[: self.max_chars - 3].rstrip() + "..."
        self._items.append((trial_id, clean))
        del self._items[: -self.max_lessons]
        return clean

    @property
    def lessons(self) -> list[tuple[str, str]]:
        return list(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def render(self) -> str:
        if not self._items:
            return "(no lessons yet)"
        return "\n".join(f"- after {tid}: {text}" for tid, text in self._items)
