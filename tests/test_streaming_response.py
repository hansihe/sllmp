import json
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import patch

import httpx
from any_llm.types.completion import ChatCompletionChunk
from helpers import create_stream_chunks

from sllmp import SimpleProxyServer
from sllmp.context import NCompletionParams, Pipeline, RequestContext
from sllmp.error import NetworkError
from sllmp.middleware.limit import (
    BudgetLimit,
    Constraint,
    InMemoryLimitBackend,
    limit_enforcement_middleware,
)
from sllmp.middleware.retry import retry_middleware
from sllmp.pipeline import create_request_context, execute_pipeline

MODEL = "openai:gpt-4"


def usage_chunk(prompt_tokens: int = 1000, completion_tokens: int = 500):
    return ChatCompletionChunk(
        id="chatcmpl-test123",
        object="chat.completion.chunk",
        created=1234567890,
        model=MODEL,
        choices=[],
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


def stream_of(chunks: list[Any], then_raise: Exception | None = None):
    async def _stream() -> AsyncIterator[Any]:
        for chunk in chunks:
            yield chunk
        if then_raise is not None:
            raise then_raise

    return _stream()


def streaming_params(**extra: Any) -> NCompletionParams:
    return NCompletionParams(
        model_id=MODEL,
        messages=[{"role": "user", "content": "Hello"}],
        metadata={"user_id": "test_user"},
        stream=True,
        **extra,
    )


async def run_pipeline(ctx: RequestContext) -> list[Any]:
    return [item async for item in execute_pipeline(ctx)]


def sse_events(body: str) -> list[Any]:
    payloads = [
        line.removeprefix("data: ")
        for line in body.splitlines()
        if line.startswith("data: ")
    ]
    return [p if p == "[DONE]" else json.loads(p) for p in payloads]


async def post_stream(
    pipeline_factory: Callable[..., Any], body: dict[str, Any] | None = None
) -> list[Any]:
    server = SimpleProxyServer(pipeline_factory=pipeline_factory)
    app = server.create_asgi_app(debug=True)
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "metadata": {"user_id": "test_user"},
        "stream": True,
        **(body or {}),
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post("/v1/chat/completions", json=request)
    assert response.status_code == 200
    return sse_events(response.text)


class TestStreamedResponseAssembly:
    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_sets_response_with_content_and_usage(self, mock_completion):
        chunks = create_stream_chunks(model=MODEL, content_parts=['{"a"', ": 1}"])
        mock_completion.return_value = stream_of([*chunks, usage_chunk()])
        ctx = create_request_context(streaming_params())

        await run_pipeline(ctx)

        assert ctx.response is not None
        assert ctx.response.choices[0].message.content == '{"a": 1}'
        assert ctx.response.choices[0].finish_reason == "stop"
        assert ctx.response.usage is not None
        assert ctx.response.usage.prompt_tokens == 1000
        assert ctx.response.usage.completion_tokens == 500

    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_post_hooks_see_the_assembled_response(self, mock_completion):
        mock_completion.return_value = stream_of(
            [*create_stream_chunks(model=MODEL), usage_chunk()]
        )
        seen: list[Any] = []

        def record(ctx: RequestContext) -> None:
            seen.append(ctx.response)

        ctx = create_request_context(streaming_params())
        ctx.pipeline.post.connect(record)

        await run_pipeline(ctx)

        assert len(seen) == 1
        assert seen[0] is not None

    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_asks_the_provider_for_usage(self, mock_completion):
        mock_completion.return_value = stream_of(create_stream_chunks(model=MODEL))
        ctx = create_request_context(streaming_params())

        await run_pipeline(ctx)

        assert mock_completion.call_args.kwargs["stream_options"] == {
            "include_usage": True
        }

    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_forwards_usage_chunk_when_client_asked(self, mock_completion):
        mock_completion.return_value = stream_of(
            [*create_stream_chunks(model=MODEL), usage_chunk()]
        )
        ctx = create_request_context(
            streaming_params(stream_options={"include_usage": True})
        )

        items = await run_pipeline(ctx)

        assert any(getattr(item, "usage", None) is not None for item in items)

    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_withholds_usage_chunk_client_did_not_ask_for(self, mock_completion):
        mock_completion.return_value = stream_of(
            [*create_stream_chunks(model=MODEL), usage_chunk()]
        )
        ctx = create_request_context(streaming_params())

        items = await run_pipeline(ctx)

        assert all(getattr(item, "usage", None) is None for item in items)
        assert ctx.response is not None
        assert ctx.response.usage is not None


class RecordingBackend(InMemoryLimitBackend):
    def __init__(self) -> None:
        super().__init__()
        self.increments: list[float] = []

    async def increment_usage(
        self, constraint_key: str, amount: float, window: str
    ) -> None:
        self.increments.append(amount)
        await super().increment_usage(constraint_key, amount, window)


class TestStreamedBudgetAccounting:
    @patch("sllmp.pipeline.any_llm.acompletion")
    async def test_streamed_call_counts_against_budget(self, mock_completion):
        backend = RecordingBackend()
        constraint = Constraint(
            name="Daily Budget",
            dimensions=["user_id"],
            budget_limit=BudgetLimit(limit=20.0, window="1d"),
            rate_limit=None,
        )
        mock_completion.return_value = stream_of(
            [*create_stream_chunks(model=MODEL), usage_chunk()]
        )
        ctx = create_request_context(streaming_params())
        limit_enforcement_middleware(constraints=[constraint], backend=backend)(ctx)

        await run_pipeline(ctx)

        assert len(backend.increments) == 1
        assert backend.increments[0] > 0


class TestStreamedErrors:
    async def test_pre_stage_rejection_reaches_the_client(self, mock_llm_completion):
        def create_pipeline():
            pipeline = Pipeline()
            pipeline.setup.connect(
                limit_enforcement_middleware(
                    constraints=[
                        Constraint(
                            name="Tiny Budget",
                            dimensions=["user_id"],
                            budget_limit=BudgetLimit(limit=0.0001, window="1d"),
                            rate_limit=None,
                        )
                    ],
                    backend=InMemoryLimitBackend(),
                )
            )
            return pipeline

        events = await post_stream(create_pipeline)

        assert events[-1] == "[DONE]"
        errors = [e for e in events if isinstance(e, dict) and "error" in e]
        assert len(errors) == 1
        assert errors[0]["error"]["type"] == "budget_limit_exceeded"

    async def test_provider_failure_mid_stream_reaches_the_client(self):
        partial = create_stream_chunks(model=MODEL, content_parts=['{"a"'])[:2]

        async def acompletion(**kwargs: Any):
            return stream_of(partial, then_raise=RuntimeError("connection reset"))

        with patch("sllmp.pipeline.any_llm.acompletion", side_effect=acompletion):
            events = await post_stream(Pipeline)

        assert events[-1] == "[DONE]"
        assert any(isinstance(e, dict) and "error" in e for e in events)


class TestStreamedRetries:
    async def test_does_not_retry_after_output_was_sent(self):
        calls = 0

        async def acompletion(**kwargs: Any):
            nonlocal calls
            calls += 1
            partial = create_stream_chunks(model=MODEL, content_parts=['{"a"'])[:2]
            return stream_of(
                partial, then_raise=NetworkError("reset", "req", provider="openai")
            )

        def create_pipeline():
            pipeline = Pipeline()
            pipeline.setup.connect(retry_middleware(max_attempts=3, base_delay=0))
            return pipeline

        with patch("sllmp.pipeline.any_llm.acompletion", side_effect=acompletion):
            events = await post_stream(create_pipeline)

        assert calls == 1
        assert any(isinstance(e, dict) and "error" in e for e in events)

    async def test_still_retries_when_nothing_was_sent(self):
        calls = 0

        async def acompletion(**kwargs: Any):
            nonlocal calls
            calls += 1
            if calls == 1:
                return stream_of(
                    [], then_raise=NetworkError("reset", "req", provider="openai")
                )
            return stream_of(
                create_stream_chunks(model=MODEL, content_parts=['{"a": 1}'])
            )

        def create_pipeline():
            pipeline = Pipeline()
            pipeline.setup.connect(retry_middleware(max_attempts=3, base_delay=0))
            return pipeline

        with patch("sllmp.pipeline.any_llm.acompletion", side_effect=acompletion):
            events = await post_stream(create_pipeline)

        assert calls == 2
        content = "".join(
            choice["delta"].get("content") or ""
            for e in events
            if isinstance(e, dict) and "choices" in e
            for choice in e["choices"]
        )
        assert content == '{"a": 1}'
        assert not any(isinstance(e, dict) and "error" in e for e in events)
