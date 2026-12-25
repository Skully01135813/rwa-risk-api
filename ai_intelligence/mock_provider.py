"""Deterministic simulated AI provider for development and testing."""

from collections import deque
from copy import deepcopy
from typing import Any

from pydantic import ValidationError

from ai_intelligence.provider import (
    AIProvider,
    ConversationMessage,
    ProviderError,
    ProviderResponse,
)


class MockAIProvider(AIProvider):
    """Return scripted responses without external AI requests."""

    def __init__(
        self,
        responses: list[ProviderResponse | ProviderError],
    ):

        if type(responses) is not list:
            raise TypeError(
                "Scripted responses must be supplied as a list."
            )

        self._responses = deque()
        self._requests = []

        for response in responses:

            if isinstance(response, ProviderResponse):

                validated = ProviderResponse.model_validate(
                    response.model_dump()
                )

                self._responses.append(
                    validated.model_copy(deep=True)
                )

            elif isinstance(response, ProviderError):

                self._responses.append(
                    ProviderError(
                        code=response.code,
                        message=response.message,
                        retryable=response.retryable,
                    )
                )

            else:

                raise TypeError(
                    "Unsupported scripted response type."
                )

    @property
    def call_count(self) -> int:
        """Return the number of accepted provider requests."""

        return len(self._requests)

    @property
    def remaining_responses(self) -> int:
        """Return the number of unused scripted responses."""

        return len(self._responses)

    @property
    def requests(self) -> list[dict[str, Any]]:
        """Return an independent copy of recorded requests."""

        return deepcopy(self._requests)

    def generate_response(
        self,
        messages: list[ConversationMessage],
        tools: list[dict[str, Any]],
    ) -> ProviderResponse:
        """Return the next scripted response."""

        if type(messages) is not list or not messages:

            raise ProviderError(
                code="INVALID_PROVIDER_REQUEST",
                message="At least one conversation message is required.",
            )

        if type(tools) is not list or any(
            type(tool) is not dict for tool in tools
        ):

            raise ProviderError(
                code="INVALID_PROVIDER_REQUEST",
                message="Tool definitions must be supplied as a list of dictionaries.",
            )

        try:

            validated_messages = [
                ConversationMessage.model_validate(
                    message.model_dump()
                )
                for message in messages
                if isinstance(message, ConversationMessage)
            ]

            if len(validated_messages) != len(messages):

                raise TypeError(
                    "Invalid conversation message type."
                )

        except (ValidationError, TypeError) as exc:

            raise ProviderError(
                code="INVALID_PROVIDER_REQUEST",
                message="Conversation message validation failed.",
            ) from exc

        self._requests.append({
            "messages": [
                message.model_dump()
                for message in validated_messages
            ],
            "tools": deepcopy(tools),
        })

        if not self._responses:

            raise ProviderError(
                code="MOCK_RESPONSES_EXHAUSTED",
                message="No scripted AI responses remain.",
            )

        response = self._responses.popleft()

        if isinstance(response, ProviderError):
            raise response

        return response.model_copy(deep=True)
