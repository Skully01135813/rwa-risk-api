"""Provider-independent contracts for conversational intelligence."""

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


MAX_MESSAGE_LENGTH = 32000
MAX_TOOL_CALLS = 8
MAX_IDENTIFIER_LENGTH = 128


class ProviderContractModel(BaseModel):
    """Strict base model for provider communication."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class ProviderError(Exception):
    """Controlled failure originating from an AI provider."""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class ToolCall(ProviderContractModel):
    """A proposed financial tool request."""

    call_id: str = Field(
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
    )

    name: str = Field(
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
    )

    arguments: dict[str, Any]

    @field_validator("call_id", "name")
    @classmethod
    def validate_identifier(cls, value: str) -> str:

        if not value.strip():
            raise ValueError(
                "Tool identifiers cannot be blank."
            )

        if value != value.strip():
            raise ValueError(
                "Tool identifiers cannot contain surrounding whitespace."
            )

        return value


class ConversationMessage(ProviderContractModel):
    """A provider-independent conversation message."""

    role: Literal[
        "system",
        "user",
        "assistant",
        "tool",
    ]

    content: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE_LENGTH,
    )

    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        max_length=MAX_TOOL_CALLS,
    )

    tool_call_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
    )

    @model_validator(mode="after")
    def validate_message(self):

        has_content = (
            self.content is not None
            and bool(self.content.strip())
        )

        if self.content is not None and not has_content:
            raise ValueError(
                "Message content cannot be blank."
            )

        if self.role == "tool":

            if not self.tool_call_id:
                raise ValueError(
                    "Tool messages require a tool call identifier."
                )

            if not self.tool_call_id.strip():
                raise ValueError(
                    "Tool call identifier cannot be blank."
                )

            if self.tool_call_id != self.tool_call_id.strip():
                raise ValueError(
                    "Tool call identifier contains surrounding whitespace."
                )

            if not has_content:
                raise ValueError(
                    "Tool messages require content."
                )

            if self.tool_calls:
                raise ValueError(
                    "Tool messages cannot request tools."
                )

        elif self.tool_call_id is not None:

            raise ValueError(
                "Only tool messages may reference a tool call identifier."
            )

        if self.role != "assistant" and self.tool_calls:

            raise ValueError(
                "Only assistant messages may request tools."
            )

        if not has_content and not self.tool_calls:

            raise ValueError(
                "Messages require content or tool calls."
            )

        identifiers = [
            tool.call_id for tool in self.tool_calls
        ]

        if len(identifiers) != len(set(identifiers)):

            raise ValueError(
                "Duplicate tool call identifiers are not permitted."
            )

        return self


class ProviderResponse(ProviderContractModel):
    """A structured response from an AI provider."""

    response_type: Literal[
        "FINAL_ANSWER",
        "TOOL_CALLS",
        "CLARIFICATION",
    ]

    content: str | None = Field(
        default=None,
        max_length=MAX_MESSAGE_LENGTH,
    )

    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        max_length=MAX_TOOL_CALLS,
    )

    @model_validator(mode="after")
    def validate_response(self):

        if self.content is not None and not self.content.strip():

            raise ValueError(
                "Response content cannot be blank."
            )

        if self.response_type == "TOOL_CALLS":

            if not self.tool_calls:
                raise ValueError(
                    "Tool call responses require at least one tool call."
                )

            if self.content is not None:
                raise ValueError(
                    "Tool call responses cannot contain final answer content."
                )

        else:

            if self.content is None:
                raise ValueError(
                    "Final answers and clarification responses require content."
                )

            if self.tool_calls:
                raise ValueError(
                    "Only tool call responses may contain tool requests."
                )

        identifiers = [
            tool.call_id for tool in self.tool_calls
        ]

        if len(identifiers) != len(set(identifiers)):

            raise ValueError(
                "Duplicate tool call identifiers are not permitted."
            )

        return self


class AIProvider(ABC):
    """Abstract interface implemented by individual AI providers."""

    @abstractmethod
    def generate_response(
        self,
        messages: list[ConversationMessage],
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        """Return a structured response without executing financial tools."""

        raise NotImplementedError
