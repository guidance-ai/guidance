from functools import partial

from guidance import Tool


def test_named_partial_tool_has_schema_for_unbound_arguments():
    def multiply(factor: int, value: int) -> int:
        return factor * value

    tool = Tool.from_callable(partial(multiply, 2), name="double")

    function = tool.to_openai_style()["function"]
    assert function["name"] == "double"
    assert function["parameters"]["title"] == "double"
    assert function["parameters"]["required"] == ["value"]
    assert function["parameters"]["properties"]["value"]["type"] == "integer"
    assert tool.call(value=3) == 6


def test_tool_alias_keeps_original_function_title():
    def identity(value: int) -> int:
        return value

    tool = Tool.from_callable(identity, name="aliased")

    function = tool.to_openai_style()["function"]
    assert function["name"] == "aliased"
    assert function["parameters"]["title"] == "identity"
