from types import SimpleNamespace

import pytest

from guidance.models._openai_base import BaseOpenAIInterpreter


def _chunk(content, finish_reason=None):
    delta = SimpleNamespace(
        content=content, audio=None, tool_calls=None, function_call=None, refusal=None
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason, logprobs=None)
    return SimpleNamespace(choices=[choice], usage=None)


def _run(chunks):
    interp = BaseOpenAIInterpreter(model="deepseek-chat", client=None)
    interp.logprobs = False
    return list(interp._handle_stream(iter(chunks), tools=None))


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_bad_finish_reason_raises(finish_reason):
    with pytest.raises(ValueError, match=finish_reason):
        _run([_chunk("partial", finish_reason)])


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
def test_bad_finish_reason_empty_final_chunk_raises(finish_reason):
    # Some providers send the terminating chunk with empty content.
    with pytest.raises(ValueError, match=finish_reason):
        _run([_chunk("partial"), _chunk("", finish_reason)])


def test_stop_finish_reason_ok():
    out = _run([_chunk("full answer", "stop")])
    assert [o.value for o in out] == ["full answer"]
