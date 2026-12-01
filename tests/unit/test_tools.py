import types

from pydantic import BaseModel

from guidance import Tool


class Point(BaseModel):
    x: int
    y: int


def move_to(point: Point) -> str:
    """Move the robot to a point."""
    return f"moved to {point.x},{point.y}"


# Same function as above, but defined in a module that uses postponed (PEP 563)
# annotations, so `move_to`'s annotations are the raw strings "Point" and "str"
# at runtime and must be resolved in that module's namespace.
_POSTPONED_MODULE_SRC = """\
from __future__ import annotations

from pydantic import BaseModel


class Point(BaseModel):
    x: int
    y: int


def move_to(point: Point) -> str:
    \"\"\"Move the robot to a point.\"\"\"
    return f"moved to {point.x},{point.y}"
"""


def test_from_callable():
    tool = Tool.from_callable(move_to)
    schema = tool.to_openai_style()["function"]["parameters"]
    assert schema["properties"]["point"] == {"$ref": "#/$defs/Point"}
    assert "Point" in schema["$defs"]


def test_from_callable_postponed_annotations():
    module = types.ModuleType("postponed_tools")
    exec(_POSTPONED_MODULE_SRC, module.__dict__)
    tool = Tool.from_callable(module.move_to)
    schema = tool.to_openai_style()["function"]["parameters"]
    assert schema["properties"]["point"] == {"$ref": "#/$defs/Point"}
    assert "Point" in schema["$defs"]


# A return type may be imported under TYPE_CHECKING only, because it never
# reaches the model-facing schema. Resolving the callable's return annotation
# would fail on it and must not discard the resolved parameter types.
_POSTPONED_TYPE_CHECKING_RETURN_SRC = """\
from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from my_app.results import Result


class City(BaseModel):
    name: str


def weather(city: City, days: Annotated[int, Field(ge=1)]) -> Result:
    \"\"\"Look up the weather.\"\"\"
    return "ok"
"""


def test_from_callable_postponed_annotations_ignores_unresolvable_return_type():
    module = types.ModuleType("postponed_tools_with_type_checking_return")
    exec(_POSTPONED_TYPE_CHECKING_RETURN_SRC, module.__dict__)
    tool = Tool.from_callable(module.weather)
    schema = tool.to_openai_style()["function"]["parameters"]
    assert schema["properties"]["city"] == {"$ref": "#/$defs/City"}
    assert schema["properties"]["days"]["minimum"] == 1
    assert "Result" not in str(schema)


# A decorator defined in another module (functools.wraps) keeps its own
# __globals__, while the wrapped function's annotations belong to the tool's
# module. Resolution must follow __wrapped__, as typing.get_type_hints does.
_DECORATOR_MODULE_SRC = """\
import functools


def retry(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper
"""


def test_from_callable_postponed_annotations_through_cross_module_decorator():
    module = types.ModuleType("postponed_tools_with_decorator")
    exec(_POSTPONED_MODULE_SRC, module.__dict__)
    decorator_module = types.ModuleType("retry_decorator")
    exec(_DECORATOR_MODULE_SRC, decorator_module.__dict__)
    decorated = decorator_module.retry(module.move_to)
    tool = Tool.from_callable(decorated)
    schema = tool.to_openai_style()["function"]["parameters"]
    assert schema["properties"]["point"] == {"$ref": "#/$defs/Point"}
    assert "Point" in schema["$defs"]
