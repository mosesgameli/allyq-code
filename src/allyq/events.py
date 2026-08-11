from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class Usage:
    """Token counts for one request, plus what they cost."""

    input: int = 0
    output: int = 0
    cached: int = 0
    cache_write: int = 0
    cost_usd: float = 0.0


@dataclass(frozen=True, slots=True)
class ThinkingText:
    text: str


@dataclass(frozen=True, slots=True)
class AssistantText:
    text: str


@dataclass(frozen=True, slots=True)
class ToolStarted:
    id: str
    name: str
    args: dict[str, Any]
    block_index: int = 0


@dataclass(frozen=True, slots=True)
class ToolFinished:
    id: str
    name: str
    output: str
    is_error: bool = False
    seconds: float = 0.0
    block_index: int = 0


@dataclass(frozen=True, slots=True)
class Notice:
    level: str
    text: str


@dataclass(frozen=True, slots=True)
class TurnFinished:
    stop_reason: str | None = None
    usage: Usage = field(default_factory=Usage)


@dataclass(frozen=True, slots=True)
class SessionFinished:
    turns: int = 0
    usage: Usage = field(default_factory=Usage)
    stopped_by: str = "end_turn"


Event = (                                                   # 1
    ThinkingText
    | AssistantText
    | ToolStarted
    | ToolFinished
    | Notice
    | TurnFinished
    | SessionFinished
)


@runtime_checkable
class Renderer(Protocol):                                   # 2
    async def handle(self, event: Event) -> None: ...


def to_record(event: Event) -> dict[str, Any]:              # 3
    record: dict[str, Any] = {"kind": type(event).__name__}
    record.update(asdict(event))
    return record
