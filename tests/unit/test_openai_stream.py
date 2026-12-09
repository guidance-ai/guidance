from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guidance._tools import Tool
from guidance.models._openai_base import BaseOpenAIClientWrapper, BaseOpenAIInterpreter, ToolCallMessage, ToolCallResult


@pytest.mark.parametrize("content", [None, ""])
def test_tool_call_with_empty_content(content):
    def double(number: int):
        return 2 * number

    interpreter = BaseOpenAIInterpreter("local", Mock(spec=BaseOpenAIClientWrapper))
    call = SimpleNamespace(index=0, id="call_1", type="function", function=SimpleNamespace(name="double", arguments=""))
    args = SimpleNamespace(index=0, function=SimpleNamespace(arguments='{"number": 3}'))
    chunks = (
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content=content, tool_calls=[part]), finish_reason=None)]
        )
        for part in (call, args)
    )

    list(interpreter._handle_stream(chunks, {"double": Tool.from_callable(double)}))

    messages = interpreter.state.messages
    assert len(messages) == 2
    assert isinstance(messages[0], ToolCallMessage)
    assert messages[1] == ToolCallResult(tool_call_id="call_1", content="6")


def test_empty_text_only_delta_does_not_start_token_timer():
    interpreter = BaseOpenAIInterpreter("local", Mock(spec=BaseOpenAIClientWrapper))
    chunk = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=""), finish_reason=None)])

    assert list(interpreter._handle_stream(iter([chunk]), tools=None)) == []
    assert interpreter.state.get_usage().ttft_ms == 0
