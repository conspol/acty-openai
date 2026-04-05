from dataclasses import dataclass

import pytest

from acty_core.core.types import GroupId, Job, JobId
from acty_openai import OpenAIExecutor
import acty_openai.executor as executor_module


class DummyModel:
    def __init__(self) -> None:
        self.calls = []

    async def ainvoke(self, call_input, **kwargs):
        self.calls.append((call_input, kwargs))
        return "ok"


@dataclass
class DummyMessage:
    role: str
    content: str
    name: str | None = None
    additional_kwargs: dict | None = None


@pytest.mark.asyncio
async def test_executor_invokes_model_with_input() -> None:
    model = DummyModel()
    executor = OpenAIExecutor(model=model, span_enrichment=False)
    job = Job(
        id=JobId("job-1"),
        kind="task",
        payload={"input": "hi", "invoke_kwargs": {"temperature": 0}},
        group_id=GroupId("g1"),
    )

    result = await executor.execute(job, pool="p1")
    assert result.ok is True
    assert result.output == {"result": "ok"}
    assert model.calls == [("hi", {"temperature": 0})]


@pytest.mark.asyncio
async def test_executor_unwraps_acty_payload_wrapper() -> None:
    model = DummyModel()
    executor = OpenAIExecutor(model=model, span_enrichment=False)
    job = Job(
        id=JobId("job-2"),
        kind="task",
        payload={"payload": {"messages": [{"role": "user", "content": "hi"}]}},
        group_id=GroupId("g2"),
    )

    result = await executor.execute(job, pool="p1")
    assert result.ok is True
    assert model.calls == [([{"role": "user", "content": "hi"}], {})]


def test_extract_input_messages_batch_selection() -> None:
    payload = {
        "messages": [
            [{"role": "user", "content": "hi"}],
            [{"role": "user", "content": "bye"}],
        ]
    }
    messages, batch_selected = executor_module._extract_input_messages(
        payload,
        payload["messages"],
        emit_batched_messages=False,
    )
    assert messages == [{"role": "user", "content": "hi"}]
    assert batch_selected == 0

    messages, batch_selected = executor_module._extract_input_messages(
        payload,
        payload["messages"],
        emit_batched_messages=True,
    )
    assert messages == payload["messages"]
    assert batch_selected is None


def test_flatten_messages_handles_mapping_and_object() -> None:
    messages = [
        {"role": "user", "content": "hi", "additional_kwargs": {"tool_call_id": "tool-1"}},
        DummyMessage(role="assistant", content="ok", name="helper"),
    ]
    attrs = executor_module._flatten_messages(messages, max_messages=10, max_message_chars=100)

    assert attrs["llm.input_messages.0.message.role"] == "user"
    assert attrs["llm.input_messages.0.message.content"] == "hi"
    assert attrs["llm.input_messages.0.message.tool_call_id"] == "tool-1"
    assert attrs["llm.input_messages.1.message.role"] == "assistant"
    assert attrs["llm.input_messages.1.message.content"] == "ok"
    assert attrs["llm.input_messages.1.message.name"] == "helper"
