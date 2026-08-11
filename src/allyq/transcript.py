# src/allyq/transcript.py
from __future__ import annotations

from typing import Any


def normalize(content: Any) -> list[dict[str, Any]]:          # 1
    """SDK content blocks to plain JSON, exactly once."""
    blocks: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, dict):
            blocks.append(block)
        else:
            blocks.append(block.model_dump(mode="json", exclude_none=True))
    return blocks


class Transcript:
    def __init__(self) -> None:
        self._messages: list[dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._messages)

    @property
    def messages(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._messages)

    def append_user(self, text: str) -> None:
        self._messages.append(
            {"role": "user", "content": [{"type": "text", "text": text}]}
        )

    def append_assistant(self, content: Any) -> None:
        self._messages.append({"role": "assistant", "content": normalize(content)})

    def append_tool_results(self, blocks: list[dict[str, Any]]) -> None:
        self._messages.append({"role": "user", "content": blocks})

    def api_messages(self) -> list[dict[str, Any]]:
        return list(self._messages)
