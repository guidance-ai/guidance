import base64
import json
import time
import wave
from abc import ABC, abstractmethod
from copy import deepcopy
from io import BytesIO
from typing import TYPE_CHECKING, Any, ContextManager, Iterator, Literal, TypeAlias, cast

from pydantic import BaseModel, Discriminator, Field, TypeAdapter
from typing_extensions import Annotated, assert_never

from .._ast import (
    ASTNode,
    AudioBlob,
    GenAudio,
    ImageBlob,
    ImageUrl,
    JsonNode,
    LiteralNode,
    RegexNode,
    RoleEnd,
    RoleStart,
    RuleNode,
    ToolCallNode,
)
from .._schema import TokenUsage
from .._tools import Tool
from .._utils import bytes_from
from ..trace import AudioOutput, ImageOutput, OutputAttr, TextOutput, Token, TokenOutput
from ._base import Interpreter, State

if TYPE_CHECKING:
    import openai
    from openai.types.chat import ChatCompletionChunk


def get_role_start(role: str) -> str:
    # ChatML is as good as anything
    return "<|im_start|>" + role + "\n"


def get_role_end(role: str) -> str:
    # ChatML is as good as anything
    return "\n<|im_end|>\n"


class AssistantAudio(BaseModel):
    id: str
    expires_at: int = Field(exclude=True)
    data: str = Field(exclude=True)
    transcript: str = Field(exclude=True)


class AssistantAudioMessage(BaseModel):
    role: Literal["assistant"]
    audio: AssistantAudio


class TextContent(BaseModel):
    type: Literal["text"]
    text: str


class InputAudio(BaseModel):
    data: str
    format: str


class AudioContent(BaseModel):
    type: Literal["input_audio"]
    input_audio: InputAudio


class ImageUrlContentInner(BaseModel):
    url: str


class ImageUrlContent(BaseModel):
    type: Literal["image_url"]
    image_url: ImageUrlContentInner


Content: TypeAlias = Annotated[TextContent | AudioContent | ImageUrlContent, Discriminator("type")]


class ContentMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: list[Content]


class Function(BaseModel):
    name: str
    arguments: str


class Custom(BaseModel):
    name: str
    input: str


class FunctionCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: Function


class CustomCall(BaseModel):
    id: str
    type: Literal["custom"] = "custom"
    custom: Custom


ToolCall = Annotated[FunctionCall | CustomCall, Discriminator("type")]


class ToolCallMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    tool_calls: list[ToolCall]


class ToolCallResult(BaseModel):
    role: Literal["tool"] = "tool"
    tool_call_id: str
    content: str


Message: TypeAlias = ContentMessage | AssistantAudioMessage | ToolCallMessage | ToolCallResult


class OpenAIState(State):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[Message] = []
        self.content: list[Content] = []
        self.audio: AssistantAudio | None = None

    def apply_text(self, text: str) -> None:
        if len(self.content) > 0 and isinstance(self.content[-1], TextContent):
            self.content[-1].text += text
        else:
            self.content.append(TextContent(type="text", text=text))

    def get_active_message(self) -> Message | None:
        if self.active_role is None:
            return None
        if self.active_role not in ["system", "user", "assistant"]:
            raise ValueError(f"Invalid active role: {self.active_role}")
        active_role = cast(Literal["system", "user", "assistant"], self.active_role)

        if self.content and self.audio:
            raise ValueError("Cannot have both content and audio")
        if self.audio:
            if active_role != "assistant":
                raise ValueError("Audio messages can only be sent by the assistant")
            return AssistantAudioMessage(
                role=active_role,
                audio=self.audio,
            )
        elif self.content:
            return ContentMessage(
                role=active_role,
                content=self.content,
            )
        else:
            return None

    def __str__(self) -> str:
        messages = self.messages
        active_message = self.get_active_message()
        if active_message is not None:
            messages = messages + [active_message]
        s = ""
        for i, message in enumerate(messages):
            s += get_role_start(message.role)
            if isinstance(message, AssistantAudioMessage):
                s += "[AUDIO]"
            elif isinstance(message, ContentMessage):
                for content in message.content:
                    if isinstance(content, TextContent):
                        s += content.text
                    elif isinstance(content, ImageUrlContent):
                        s += "[IMAGE]"  # Arbitrary stringification
                    elif isinstance(content, AudioContent):
                        s += "[AUDIO]"  # transcript?
                    else:
                        if TYPE_CHECKING:
                            assert_never(content)
                        raise TypeError(f"Unknown content type: {content}")
            elif isinstance(message, ToolCallMessage):
                for tool_call in message.tool_calls:
                    if isinstance(tool_call, CustomCall):
                        s += f"<tool={tool_call.custom.name}>"
                        s += tool_call.custom.input
                    elif isinstance(tool_call, FunctionCall):
                        s += f"<tool={tool_call.function.name}>"
                        s += tool_call.function.arguments
                    else:
                        raise TypeError(f"Unknown tool call type: {tool_call}")
                    s += "</tool>"
            elif isinstance(message, ToolCallResult):
                s += f"\n<tool_result={message.tool_call_id}>"
                s += message.content
                s += "</tool_result>"
            else:
                if TYPE_CHECKING:
                    assert_never(message)
                raise TypeError(f"Unknown message type: {message}")
            if active_message is None or i != len(messages) - 1:
                # For the sake of consistency, don't add role end for the active message
                s += get_role_end(message.role)
        return s


class BaseOpenAIClientWrapper(ABC):
    @abstractmethod
    def streaming_chat_completions(
        self,
        model: str,
        messages: list[dict[str, Any]],
        logprobs: bool,
        **kwargs,
    ) -> ContextManager[Iterator["ChatCompletionChunk"]]:
        """Streaming chat completions."""
        raise NotImplementedError("This method should be implemented by subclasses.")


class OpenAIClientWrapper(BaseOpenAIClientWrapper):
    def __init__(self, client: "openai.OpenAI"):
        self.client = client

    def streaming_chat_completions(
        self,
        model: str,
        messages: list[dict[str, Any]],
        logprobs: bool,
        **kwargs,
    ) -> ContextManager[Iterator["ChatCompletionChunk"]]:
        """Streaming chat completions."""

        return self.client.chat.completions.create(
            model=model,
            messages=messages,
            logprobs=logprobs,
            stream=True,
            stream_options={"include_usage": True},
            **kwargs,
        )


class BaseOpenAIInterpreter(Interpreter[OpenAIState]):
    """Base class for interacting with OpenAI models."""

    logprobs: bool = True
    # TODO: have top-k be passed programmatically and only if echo=True
    top_k: int | None = 5

    def __init__(self, model: str, client: BaseOpenAIClientWrapper, *, reasoning_effort: str | None = None):
        super().__init__(state=OpenAIState())
        self.model = model
        self.client = client
        self.reasoning_effort = reasoning_effort

        if "gpt-5" in model:
            # logprobs are not allowed for gpt-5...
            self.logprobs = False

    def run(self, node: ASTNode, **kwargs) -> Iterator[OutputAttr]:
        if not isinstance(node, RoleStart) and self.state.active_role is None:
            raise ValueError("OpenAI models require an active role (e.g. use `with assistant(): ...`)")
        return super().run(node, **kwargs)

    def role_start(self, node: RoleStart, **kwargs) -> Iterator[OutputAttr]:
        if node.role not in ["system", "user", "assistant"]:
            raise ValueError(f"OpenAI models only support roles 'system', 'user', and 'assistant', got {node.role}")
        self.state.active_role = cast(Literal["system", "user", "assistant"], node.role)
        # TODO: drop this and yield nothing. We need to add this for now as a workaround for the
        # fact that current vis code assumes that there is actually a role start message
        yield TextOutput(value=get_role_start(node.role), is_input=True)

    def role_end(self, node: RoleEnd, **kwargs) -> Iterator[OutputAttr]:
        active_message = self.state.get_active_message()
        if active_message is not None:
            self.state.messages.append(active_message)
        self.state.audio = None
        self.state.content = []
        self.state.active_role = None
        yield from ()

    def text(self, node: LiteralNode, **kwargs) -> Iterator[OutputAttr]:
        self.state.apply_text(node.value)
        yield TextOutput(value=node.value, is_input=True)

    def _run(self, tools: dict[str, Tool] | None = None, **kwargs) -> Iterator[OutputAttr]:
        if self.state.active_role is None:
            # Should never happen?
            raise ValueError("OpenAI models require chat blocks (e.g. use `with assistant(): ...`)")
        if self.state.active_role != "assistant":
            raise ValueError(
                "OpenAI models can only generate as the assistant (i.e. inside of `with assistant(): ...`)"
            )
        if self.state.content:
            raise ValueError(
                f"OpenAI models do not support pre-filled assistant messages: got data {self.state.content}."
            )

        sampling_params = kwargs.pop("sampling_params", None)
        if sampling_params:
            # only process kwargs that are supported by the OpenAI API
            if "top_p" not in kwargs:
                kwargs["top_p"] = sampling_params.get("top_p", None)

            if sampling_params.get("top_k", None) is not None:
                raise ValueError("OpenAI models do not support top_k sampling.")

            if sampling_params.get("min_p", None) is not None:
                raise ValueError("OpenAI models do not support min_p sampling.")

            if sampling_params.get("repetition_penalty", None) is not None:
                raise ValueError("OpenAI models do not support repetition_penalty sampling.")

        # Set default kwargs
        if "reasoning_effort" not in kwargs and self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort

        with self.client.streaming_chat_completions(
            model=self.model,
            messages=cast(list[dict[str, Any]], TypeAdapter(list[Message]).dump_python(self.state.messages)),
            logprobs=self.logprobs,
            top_logprobs=self.top_k if self.logprobs else None,
            tools=[tool.with_name(name).to_openai_style() for name, tool in tools.items()] if tools else None,
            **kwargs,
        ) as chunks:
            yield from self._handle_stream(chunks, tools)

    def _handle_stream(
        self,
        chunks: Iterator["ChatCompletionChunk"],
        tools: dict[str, Tool] | None,
    ) -> Iterator[OutputAttr]:
        _t0 = time.time()
        t0 = _t0
        audio: AssistantAudio | None = None
        final_tool_calls: dict[int, ToolCall] = {}
        # We made another call to the OpenAI API, so we count it as a round trip.
        usage = TokenUsage(round_trips=1)
        for chunk in chunks:
            t1 = time.time()
            latency_ms = (t1 - t0) * 1000
            t0 = t1

            # NOTE: use getattr here as litellm does not return usage
            if getattr(chunk, "usage", None) is not None:
                # Update token usage
                usage.input_tokens += chunk.usage.prompt_tokens
                # Estimate forward passes as number of completion tokens
                usage.forward_passes += chunk.usage.completion_tokens
                if getattr(chunk.usage, "prompt_tokens_details", None) is not None:
                    if chunk.usage.prompt_tokens_details.cached_tokens is not None:
                        usage.cached_input_tokens += chunk.usage.prompt_tokens_details.cached_tokens
            if chunk.choices is None or len(chunk.choices) == 0:
                # Azure seems to return empty choices sometimes (on first chunk?)
                # OpenAI seems to return None choices sometimes (after giving usage?) (for audio only?)
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if delta.content is not None:
                assert audio is None
                content = delta.content
                if len(content) == 0:
                    # Don't skip the finish_reason check below: some providers
                    # (e.g. DeepSeek) send the terminating chunk with empty content.
                    if choice.finish_reason in ("length", "content_filter"):
                        raise ValueError(
                            f"OpenAI stream ended with finish_reason={choice.finish_reason!r}: "
                            "the generated text is incomplete"
                        )
                    continue
                self.state.apply_text(content)
                # Rather paranoid check, as we have a few slightly different
                # apis which are "almost" openai compatible...
                if (
                    hasattr(choice, "logprobs")
                    and choice.logprobs is not None
                    and hasattr(choice.logprobs, "content")
                    and choice.logprobs.content is not None
                    and len(choice.logprobs.content) > 0
                ):
                    tokens = choice.logprobs.content
                    for token in tokens:
                        yield TokenOutput(
                            value=content if len(tokens) == 1 else token.token,
                            # amortized latency
                            latency_ms=latency_ms / len(tokens),
                            token=Token(
                                token=token.token,
                                bytes=b"" if token.bytes is None else base64.b64encode(bytes(token.bytes)),
                                prob=2.718**token.logprob,
                            ),
                            top_k=[
                                Token(
                                    token=tok.token,
                                    bytes=b"" if tok.bytes is None else base64.b64encode(bytes(tok.bytes)),
                                    prob=2.718**tok.logprob,
                                )
                                for tok in token.top_logprobs
                            ],
                            is_generated=True,
                        )
                else:
                    yield TextOutput(value=delta.content, is_generated=True, latency_ms=latency_ms)
            elif (delta_audio := cast(dict | None, getattr(delta, "audio", None))) is not None:
                transcript_chunk: str | None = None
                if audio is None:
                    assert delta_audio.get("id") is not None
                    audio = AssistantAudio(
                        id=delta_audio["id"],
                        expires_at=delta_audio.get("expires_at", 0),  # ?
                        transcript=delta_audio.get("transcript", ""),
                        data=delta_audio.get("data", ""),
                    )
                    transcript_chunk = delta_audio.get("transcript")
                else:
                    assert delta_audio.get("id") is None or delta_audio["id"] == audio.id
                    if delta_audio.get("data") is not None:
                        audio.data += delta_audio["data"]
                    if delta_audio.get("transcript") is not None:
                        audio.transcript += delta_audio["transcript"]
                        transcript_chunk = delta_audio["transcript"]
                    if delta_audio.get("expires_at") is not None:
                        assert audio.expires_at == 0
                        audio.expires_at = delta_audio["expires_at"]
                if transcript_chunk is not None:
                    # Why not give the users some transcript? :)
                    yield TextOutput(
                        value=delta_audio["transcript"],
                        is_generated=True,
                        latency_ms=latency_ms,
                    )
            elif (tool_calls := delta.tool_calls) is not None:
                for tool_call_delta in tool_calls:
                    index = tool_call_delta.index
                    if index not in final_tool_calls:
                        if final_tool_calls:
                            # Close previous one
                            yield TextOutput(
                                value="</tool>",
                            )
                        tool_call = TypeAdapter[ToolCall](ToolCall).validate_python(
                            tool_call_delta, from_attributes=True
                        )
                        if isinstance(tool_call, FunctionCall):
                            yield TextOutput(
                                value=f"<tool={tool_call.function.name}>",
                            )
                        elif isinstance(tool_call, CustomCall):
                            yield TextOutput(
                                value=f"<tool={tool_call.custom.name}>",
                            )
                        else:
                            raise TypeError(f"Unknown tool call type: {tool_call}")
                        final_tool_calls[index] = tool_call
                    else:
                        tool_call = final_tool_calls[index]
                        if isinstance(tool_call, FunctionCall):
                            yield TextOutput(value=tool_call_delta.function.arguments)
                            final_tool_calls[index].function.arguments += tool_call_delta.function.arguments
                        elif isinstance(tool_call, CustomCall):
                            yield TextOutput(value=tool_call_delta.custom["input"])
                            final_tool_calls[index].custom.input += tool_call_delta.custom["input"]
                        else:
                            raise ValueError(f"Unknown tool call type: {type(tool_call)}")
            elif delta.function_call is not None:
                # Deprecated?
                raise NotImplementedError("Function calling not yet supported for OpenAI")

            # there are cases where vllm does not return refusal field in delta, using None as default value here
            elif getattr(delta, "refusal", None) is not None:
                raise ValueError(f"OpenAI refused the request: {delta.refusal}")

            if choice.finish_reason in ("length", "content_filter"):
                # Truncated or filtered output must not look like a normal
                # completion. "stop" and "tool_calls" are normal terminations.
                raise ValueError(
                    f"OpenAI stream ended with finish_reason={choice.finish_reason!r}: "
                    "the generated text is incomplete"
                )

            if usage.ttft_ms == 0:
                usage.ttft_ms = (time.time() - _t0) * 1000

        if audio is not None:
            assert self.state.audio is None
            self.state.audio = audio
            # Create an in-memory WAV file
            wav_buffer = BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)  # PCM16 = 2 bytes per sample
                wav_file.setframerate(22050)  # A guess
                wav_file.writeframes(base64.b64decode(audio.data))

            # Get WAV bytes
            wav_bytes = wav_buffer.getvalue()
            yield AudioOutput(value=base64.b64encode(wav_bytes), is_input=False)

        if final_tool_calls:
            if tools is None:
                raise ValueError(f"No tools provided, but tool calls were made: {final_tool_calls}")
            # Close last one
            yield TextOutput(
                value="</tool>",
            )
            self.state.messages.append(
                ToolCallMessage(
                    tool_calls=[
                        TypeAdapter(ToolCall).validate_python(tc, from_attributes=True)
                        for tc in final_tool_calls.values()
                    ]
                )
            )
            for tool_call in final_tool_calls.values():
                if isinstance(tool_call, FunctionCall):
                    name = tool_call.function.name
                    tool = tools[name]
                    args = json.loads(tool_call.function.arguments)
                    result = tool.call(**args)
                elif isinstance(tool_call, CustomCall):
                    name = tool_call.custom.name
                    tool = tools[name]
                    result = tool.call(tool_call.custom.input)
                else:
                    raise TypeError(f"Unknown tool call type: {tool_call}")
                result_str = json.dumps(result)
                self.state.messages.append(
                    ToolCallResult(
                        tool_call_id=tool_call.id,
                        content=result_str,
                    )
                )
                yield TextOutput(
                    value=f"\n<tool_result={name}>{result_str}</tool_result>",
                )

        usage.total_latency_ms += (time.time() - _t0) * 1000
        self.state.add_usage(usage)

    def tool_call(self, node: ToolCallNode, **kwargs) -> Iterator[OutputAttr]:
        yield from self._run(
            tools=node.tools,
            tool_choice=node.tool_choice,
            parallel_tool_calls=node.parallel_tool_calls,
            **kwargs,
        )

    def __deepcopy__(self, memo):
        """Custom deepcopy to ensure client is not copied."""
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            if k == "client":
                # Don't copy the client
                setattr(result, k, v)
            else:
                setattr(result, k, deepcopy(v, memo))
        return result


class OpenAIRuleMixin(BaseOpenAIInterpreter):
    def rule(self, node: RuleNode, **kwargs) -> Iterator[OutputAttr]:
        if node.stop:
            raise ValueError("Stop condition not yet supported for OpenAI")
        if node.suffix:
            raise ValueError("Suffix not yet supported for OpenAI")
        if node.stop_capture:
            raise ValueError("Save stop text not yet supported for OpenAI")

        kwargs = kwargs.copy()
        if node.temperature:
            kwargs["temperature"] = node.temperature
        if node.max_tokens:
            kwargs["max_completion_tokens"] = node.max_tokens

        chunks = self.run(node.value, **kwargs)
        if node.capture:
            buffered_text = ""
            for chunk in chunks:
                # TODO: this isinstance check is pretty darn fragile.
                # ~there must be a better way~
                if isinstance(chunk, TextOutput):
                    buffered_text += chunk.value
                yield chunk
            yield self.state.apply_capture(
                name=node.capture,
                value=buffered_text,
                log_prob=1,  # TODO
                is_append=node.list_append,
            )
        else:
            yield from chunks


class OpenAIRegexMixin(BaseOpenAIInterpreter):
    def regex(self, node: RegexNode, **kwargs) -> Iterator[OutputAttr]:
        if node.regex is not None:
            raise ValueError("Regex not yet supported for OpenAI")
        # We're in unconstrained mode now.
        return self._run(**kwargs)


class OpenAIJSONMixin(BaseOpenAIInterpreter):
    def json(self, node: JsonNode, **kwargs) -> Iterator[OutputAttr]:
        if node.schema is None:
            response_format = {"type": "json_object"}
        else:
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "json_schema",  # TODO?
                    "schema": node.schema,
                    "strict": True,
                },
            }
        return self._run(
            response_format=response_format,
            **kwargs,
        )


class OpenAIImageMixin(BaseOpenAIInterpreter):
    def image_blob(self, node: ImageBlob, **kwargs) -> Iterator[OutputAttr]:
        try:
            import PIL.Image
        except ImportError as ie:
            raise Exception(
                "Please install the Pillow package `pip install Pillow` in order to use images with OpenAI!"
            ) from ie

        image_bytes = base64.b64decode(node.data)
        with PIL.Image.open(BytesIO(image_bytes)) as pil_image:
            # Use PIL to infer file format
            # TODO: just store format on ImageOutput type
            format = pil_image.format
            if format is None:
                raise ValueError("Cannot upload image with unknown format")

        mime_type = f"image/{format.lower()}"
        self.state.content.append(
            ImageUrlContent(
                type="image_url",
                image_url=ImageUrlContentInner(url=f"data:{mime_type};base64,{node.data.decode()}"),
            )
        )
        yield ImageOutput(value=node.data, is_input=True)

    def image_url(self, node: ImageUrl, **kwargs) -> Iterator[OutputAttr]:
        self.state.content.append(ImageUrlContent(type="image_url", image_url=ImageUrlContentInner(url=node.url)))
        image_bytes = bytes_from(node.url, allow_local=False)
        yield ImageOutput(value=base64.b64encode(image_bytes), is_input=True)


class OpenAIAudioMixin(BaseOpenAIInterpreter):
    # Audio models don't support logprobs
    logprobs: bool = False

    def audio_blob(self, node: AudioBlob, **kwargs) -> Iterator[OutputAttr]:
        format = "wav"  # TODO: infer from node
        self.state.content.append(
            AudioContent(
                type="input_audio",
                input_audio=InputAudio(
                    data=node.data.decode("utf-8"),  # Base64 encoded string
                    format=format,
                ),
            )
        )
        yield AudioOutput(value=node.data, format=format, is_input=True)

    def gen_audio(self, node: GenAudio, **kwargs) -> Iterator[OutputAttr]:
        yield from self._run(
            modalities=["text", "audio"],  # Has to be both?
            audio={
                "voice": node.kwargs.get("voice", "alloy"),
                "format": "pcm16",  # Has to be pcm16 for streaming
            },
        )
