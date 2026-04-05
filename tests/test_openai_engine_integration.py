import asyncio

import pytest

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from acty import ActyEngine, EngineConfig
from acty_openai import OpenAIExecutor


class TelemetryModel:
    def __init__(self, cache_read: int) -> None:
        self._cache_read = cache_read

    def invoke(self, call_input, **kwargs):
        _ = call_input
        _ = kwargs
        return DummyOutput(self._cache_read)


class DummyOutput:
    def __init__(self, cache_read: int) -> None:
        self.llm_output = {"token_usage": {"precached_prompt_tokens": cache_read}}


def _install_exporter() -> tuple[InMemorySpanExporter, SDKTracerProvider]:
    exporter = InMemorySpanExporter()
    provider = otel_trace.get_tracer_provider()
    if not isinstance(provider, SDKTracerProvider):
        provider = SDKTracerProvider()
        otel_trace.set_tracer_provider(provider)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


@pytest.mark.asyncio
async def test_openai_engine_emits_shared_telemetry_attributes() -> None:
    exporter, provider = _install_exporter()
    model = TelemetryModel(cache_read=7)
    executor = OpenAIExecutor(model=model)
    engine = ActyEngine(
        executor=executor,
        config=EngineConfig(primer_workers=1, follower_workers=1),
    )
    try:
        payload = {
            "messages": [{"role": "user", "content": "hello"}],
            "invoke_kwargs": {"config": {"run_name": "telemetry-run"}},
        }
        submission = await engine.submit_group("g-telemetry", payload, [])
        assert submission.primer is not None
        result = await asyncio.wait_for(submission.primer, timeout=2.0)
        assert result.ok is True
    finally:
        await engine.close()

    provider.force_flush()
    spans = exporter.get_finished_spans()
    assert spans
    job_id = str(result.job_id)
    job_spans = [span for span in spans if span.attributes.get("acty.job_id") == job_id]
    assert job_spans
    attrs = job_spans[0].attributes
    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == "hello"
    assert attrs["llm.token_count.prompt_details.cache_read"] == 7
    assert attrs["acty.run_name"] == "telemetry-run"
