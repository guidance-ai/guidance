from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guidance import Tool
from guidance.models._openai_base import BaseOpenAIInterpreter
from guidance.trace import TextOutput


def _tool_chunk(call):
    delta = SimpleNamespace(content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])


@pytest.mark.parametrize("kind, payload", [("function", '{"city":"Paris"}'), ("custom", "Paris")])
@pytest.mark.parametrize("split", [None, 0, 3])
def test_tool_trace_includes_input_from_the_first_delta(kind, payload, split):
    calls = []

    def lookup(city: str):
        calls.append(city)
        return "sunny"

    first = SimpleNamespace(index=0, id="call_1", type=kind)
    rest = SimpleNamespace(index=0)
    if kind == "function":
        tool = Tool.from_callable(lookup)
        first.function = SimpleNamespace(name="lookup", arguments=payload[:split])
        rest.function = SimpleNamespace(arguments=payload[split:])
    else:
        tool = Tool.from_regex("[a-zA-Z]+", lookup)
        first.custom = {"name": "lookup", "input": payload[:split]}
        rest.custom = {"input": payload[split:]}

    chunks = [_tool_chunk(first)]
    if split is not None:
        chunks.append(_tool_chunk(rest))
    interpreter = BaseOpenAIInterpreter("test", client=Mock())
    outputs = interpreter._handle_stream(iter(chunks), {"lookup": tool})
    trace = "".join(output.value for output in outputs if isinstance(output, TextOutput))

    assert calls == ["Paris"]
    assert f"<tool=lookup>{payload}</tool>" in trace
