from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Any

import anthropic

from . import context as request_builder
from .events import (
    AssistantText,
    Event,
    Notice,
    SessionFinished,
    ThinkingText,
    ToolFinished,
    ToolStarted,
    TurnFinished,
    Usage,
)
from .transcript import Transcript


class Session:
    """One conversation, about one workspace."""

    def __init__(
        self,
        *,
        client: anthropic.AsyncAnthropic,                     # 1
        tools: list[dict[str, Any]],
        run_tool: Callable[[str, Mapping[str, Any]], str],
        transcript: Transcript,
        model: str = "claude-opus-5",
        max_tokens: int = 32_000,
    ) -> None:
        self.client = client
        self.tools = tools
        self.run_tool = run_tool
        self.transcript = transcript
        self.model = model
        self.max_tokens = max_tokens
        self._final: Any = None

    async def run(self, prompt: str) -> AsyncIterator[Event]:      # 2
        """Run one user turn to completion, yielding events as they happen."""
        self.transcript.append_user(prompt)
        turns = 0

        while True:
            turns += 1
            async for event in self._stream_turn():                # 3
                yield event
            message = self._final

            self.transcript.append_assistant(message.content)      # 4
            usage = Usage(
                input=message.usage.input_tokens,
                output=message.usage.output_tokens,
            )

            if message.stop_reason != "tool_use":
                yield TurnFinished(stop_reason=message.stop_reason, usage=usage)
                if message.stop_reason == "max_tokens":            # 5
                    yield Notice("warning", "the reply hit max_tokens and is incomplete.")
                yield SessionFinished(
                    turns=turns, usage=usage,
                    stopped_by=message.stop_reason or "end_turn",
                )
                return

            yield TurnFinished(stop_reason="tool_use", usage=usage)

            blocks = [b for b in message.content if b.type == "tool_use"]
            results = []
            for block in blocks:
                async for event in self._invoke(block, results):
                    yield event
            self.transcript.append_tool_results(results)           # 6

    async def _stream_turn(self) -> AsyncIterator[Event]:
        """Stream one request, yielding text as it arrives."""
        request = request_builder.build_request(
            model=self.model,
            max_tokens=self.max_tokens,
            tools=self.tools,
            transcript=self.transcript,
        )
        async with self.client.messages.stream(**request) as stream:   # 7
            async for chunk in stream:
                if chunk.type != "content_block_delta":
                    continue
                delta = chunk.delta
                if delta.type == "text_delta":
                    yield AssistantText(delta.text)
                elif delta.type == "thinking_delta":
                    yield ThinkingText(delta.thinking)
            self._final = await stream.get_final_message()             # 8

    async def _invoke(self, block: Any, results: list) -> AsyncIterator[Event]:
        args = dict(block.input)
        yield ToolStarted(id=block.id, name=block.name, args=args)
        started = time.monotonic()
        try:
            output = self.run_tool(block.name, args)
            is_error = False
        except Exception as exc:  # noqa: BLE001
            output = f"{type(exc).__name__}: {exc}"
            is_error = True
        results.append(
            {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
                "is_error": is_error,
            }
        )
        yield ToolFinished(
            block.id, block.name, output, is_error=is_error,
            seconds=time.monotonic() - started,
        )
