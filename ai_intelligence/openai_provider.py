"""Controlled OpenAI provider for financial intent interpretation."""

import json
import os

from copy import deepcopy

from openai import (
    OpenAI,
    APIConnectionError,
    APITimeoutError,
    APIStatusError,
    AuthenticationError,
    RateLimitError,
    OpenAIError,
)

from ai_intelligence.provider import (
    AIProvider,
    ConversationMessage,
    ProviderResponse,
    ProviderError,
    ToolCall,
)


REQUEST_TIMEOUT = 30.0
MAX_OUTPUT_TOKENS = 1024
MAX_ARGUMENT_LENGTH = 4096
MAX_INPUT_LENGTH = 36000

OPENAI_BASE_URL = "https://api.openai.com/v1"

APPROVED_PARAMETERS = {
    "assess_portfolio": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "assess_property": {
        "type": "object",
        "properties": {
            "property_reference": {
                "type": "string",
            },
        },
        "required": ["property_reference"],
        "additionalProperties": False,
    },
}


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                "Duplicate JSON argument keys."
            )

        result[key] = value

    return result


def reject_nonfinite_constant(value):

    raise ValueError(
        "Non-finite JSON values are not permitted."
    )


def parse_tool_arguments(raw_arguments):

    if (
        type(raw_arguments) is not str
        or not raw_arguments.strip()
        or len(raw_arguments) > MAX_ARGUMENT_LENGTH
    ):

        raise ValueError(
            "Invalid tool argument payload."
        )

    arguments = json.loads(
        raw_arguments,
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_nonfinite_constant,
    )

    if type(arguments) is not dict:

        raise ValueError(
            "Tool arguments must be a JSON object."
        )

    return arguments


def validate_assessment_arguments(name, arguments):

    if name == "assess_portfolio":

        if arguments != {}:

            raise ValueError(
                "Portfolio assessment does not accept arguments."
            )

    elif name == "assess_property":

        if set(arguments) != {"property_reference"}:

            raise ValueError(
                "Invalid property assessment arguments."
            )

        reference = arguments["property_reference"]

        if (
            type(reference) is not str
            or not reference.strip()
            or len(reference) > 256
        ):

            raise ValueError(
                "Invalid property reference."
            )

    else:

        raise ValueError(
            "Unapproved assessment operation."
        )


def build_openai_messages(messages):

    if type(messages) is not list or len(messages) != 2:

        raise ValueError(
            "Exactly one system and one user message are required."
        )

    validated = []

    for message in messages:

        if not isinstance(message, ConversationMessage):

            raise ValueError(
                "Invalid conversation message."
            )

        validated.append(
            ConversationMessage.model_validate(
                message.model_dump()
            )
        )

    if [message.role for message in validated] != [
        "system",
        "user",
    ]:

        raise ValueError(
            "Unsupported conversation sequence."
        )

    if sum(
        len(message.content or "")
        for message in validated
    ) > MAX_INPUT_LENGTH:

        raise ValueError(
            "Conversation input limit exceeded."
        )

    return [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in validated
    ]


def build_openai_tools(tools):

    if type(tools) is not list or len(tools) != 2:

        raise ValueError(
            "Exactly two approved assessment tools are required."
        )

    converted = []
    names = set()

    for tool in tools:

        if type(tool) is not dict:

            raise ValueError(
                "Invalid tool definition."
            )

        if set(tool) != {
            "name",
            "description",
            "parameters",
            "strict",
        }:

            raise ValueError(
                "Unexpected tool definition fields."
            )

        name = tool["name"]

        if (
            type(name) is not str
            or name not in APPROVED_PARAMETERS
            or name in names
        ):

            raise ValueError(
                "Unapproved or duplicate tool definition."
            )

        if tool["strict"] is not True:

            raise ValueError(
                "Strict function calling is required."
            )

        if tool["parameters"] != APPROVED_PARAMETERS[name]:

            raise ValueError(
                "Tool parameter schema does not match."
            )

        description = tool["description"]

        if (
            type(description) is not str
            or not description.strip()
            or len(description) > 1000
        ):

            raise ValueError(
                "Invalid tool description."
            )

        names.add(name)

        converted.append(
            {
                "type": "function",
                "name": name,
                "description": description,
                "parameters": deepcopy(
                    APPROVED_PARAMETERS[name]
                ),
                "strict": True,
            }
        )

    return converted


def parse_openai_response(response):

    if getattr(response, "status", None) != "completed":

        raise ValueError(
            "OpenAI response was not completed."
        )

    output = getattr(response, "output", None)

    if type(output) is not list or not output:

        raise ValueError(
            "Missing OpenAI response output."
        )

    calls = []
    text_parts = []
    refused = False

    for item in output:

        item_type = getattr(item, "type", None)

        if item_type == "reasoning":

            continue

        if item_type == "function_call":

            if getattr(item, "status", None) not in (
                None,
                "completed",
            ):

                raise ValueError(
                    "Incomplete function call."
                )

            name = item.name

            arguments = parse_tool_arguments(
                item.arguments
            )

            validate_assessment_arguments(
                name,
                arguments,
            )

            calls.append(
                ToolCall(
                    call_id=item.call_id,
                    name=name,
                    arguments=arguments,
                )
            )

        elif item_type == "message":

            if getattr(item, "role", None) != "assistant":

                raise ValueError(
                    "Unexpected output message role."
                )

            if getattr(item, "status", None) != "completed":

                raise ValueError(
                    "Incomplete output message."
                )

            for content in item.content:

                content_type = getattr(
                    content,
                    "type",
                    None,
                )

                if content_type == "output_text":

                    if type(content.text) is not str:

                        raise ValueError(
                            "Invalid output text."
                        )

                    if content.text.strip():

                        text_parts.append(content.text)

                elif content_type == "refusal":

                    refused = True

                else:

                    raise ValueError(
                        "Unexpected message content type."
                    )

        else:

            raise ValueError(
                "Unexpected OpenAI output type."
            )

    if len(calls) > 1:

        raise ValueError(
            "Multiple assessment operations are not permitted."
        )

    if refused:

        if calls:

            raise ValueError(
                "Refusal cannot include assessment operations."
            )

        return ProviderResponse(
            response_type="FINAL_ANSWER",
            content="The AI provider declined the request.",
        )

    if calls:

        if text_parts:

            raise ValueError(
                "Mixed text and assessment operations are not permitted."
            )

        return ProviderResponse(
            response_type="TOOL_CALLS",
            tool_calls=calls,
        )

    if text_parts:

        return ProviderResponse(
            response_type="CLARIFICATION",
            content=(
                "No assessment operation was selected. "
                "Please clarify the requested assessment."
            ),
        )

    raise ValueError(
        "No usable assessment operation or message."
    )


class OpenAIProvider(AIProvider):
    """Interpret financial questions using the OpenAI Responses API."""

    def __init__(self, model=None, *, client=None):

        if model is None:

            model = os.environ.get("OPENAI_MODEL")

        if (
            type(model) is not str
            or not model.strip()
            or model != model.strip()
            or len(model) > 128
        ):

            raise ProviderError(
                "INVALID_OPENAI_MODEL",
                "A valid OpenAI model must be configured.",
            )

        self.model = model
        self._owns_client = client is None

        if client is None:

            api_key = os.environ.get("OPENAI_API_KEY")

            if not api_key or not api_key.strip():

                raise ProviderError(
                    "OPENAI_CONFIGURATION_ERROR",
                    "OpenAI API credentials are not configured.",
                )

            try:

                client = OpenAI(
                    api_key=api_key,
                    base_url=OPENAI_BASE_URL,
                    timeout=REQUEST_TIMEOUT,
                    max_retries=0,
                )

            except Exception:

                raise ProviderError(
                    "OPENAI_CONFIGURATION_ERROR",
                    "The OpenAI client could not be configured.",
                ) from None

        self._client = client

    def close(self):

        if self._owns_client:

            self._client.close()

    def generate_response(self, messages, tools):

        try:

            input_messages = build_openai_messages(
                messages
            )

            openai_tools = build_openai_tools(
                tools
            )

        except Exception:

            raise ProviderError(
                "INVALID_PROVIDER_REQUEST",
                "The OpenAI provider request was rejected.",
            ) from None

        try:

            response = self._client.responses.create(
                model=self.model,
                input=input_messages,
                tools=openai_tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                store=False,
                background=False,
                stream=False,
                timeout=REQUEST_TIMEOUT,
            )

        except AuthenticationError:

            raise ProviderError(
                "OPENAI_AUTHENTICATION_FAILED",
                "OpenAI authentication failed.",
            ) from None

        except RateLimitError:

            raise ProviderError(
                "OPENAI_RATE_LIMITED",
                "OpenAI request capacity is unavailable.",
                retryable=True,
            ) from None

        except APITimeoutError:

            raise ProviderError(
                "OPENAI_TIMEOUT",
                "The OpenAI request timed out.",
                retryable=True,
            ) from None

        except APIConnectionError:

            raise ProviderError(
                "OPENAI_CONNECTION_FAILED",
                "The OpenAI service could not be reached.",
                retryable=True,
            ) from None

        except APIStatusError as error:

            status = error.status_code

            raise ProviderError(
                "OPENAI_API_ERROR",
                "The OpenAI service rejected the request.",
                retryable=(
                    status in (408, 409, 429)
                    or 500 <= status <= 599
                ),
            ) from None

        except OpenAIError:

            raise ProviderError(
                "OPENAI_PROVIDER_ERROR",
                "The OpenAI provider could not complete the request.",
            ) from None

        except Exception:

            raise ProviderError(
                "OPENAI_UNEXPECTED_ERROR",
                "An unexpected OpenAI provider error occurred.",
            ) from None

        try:

            return parse_openai_response(response)

        except Exception:

            raise ProviderError(
                "INVALID_OPENAI_RESPONSE",
                "The OpenAI response could not be safely validated.",
            ) from None