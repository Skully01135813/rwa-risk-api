"""Offline safety tests for the OpenAI provider adapter."""

import json
import os
import unittest

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_intelligence.assistant import INTENT_TOOLS

from ai_intelligence.provider import (
    AIProvider,
    ConversationMessage,
    ProviderError,
)

from ai_intelligence.openai_provider import (
    OpenAIProvider,
    REQUEST_TIMEOUT,
    MAX_OUTPUT_TOKENS,
    OPENAI_BASE_URL,
    build_openai_messages,
    build_openai_tools,
    parse_tool_arguments,
    parse_openai_response,
)


def make_call(
    name="assess_portfolio",
    arguments="{}",
    call_id="call_001",
    status="completed",
):

    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=arguments,
        call_id=call_id,
        status=status,
    )


def make_response(*items, status="completed"):

    return SimpleNamespace(
        status=status,
        output=list(items),
    )


def make_message(text):

    return SimpleNamespace(
        type="message",
        role="assistant",
        status="completed",
        content=[
            SimpleNamespace(
                type="output_text",
                text=text,
            )
        ],
    )


def make_refusal():

    return SimpleNamespace(
        type="message",
        role="assistant",
        status="completed",
        content=[
            SimpleNamespace(
                type="refusal",
                refusal="Request declined.",
            )
        ],
    )


class OpenAIConfigurationTests(unittest.TestCase):

    def test_implements_provider_interface(self):

        self.assertTrue(
            issubclass(OpenAIProvider, AIProvider)
        )

    def test_explicit_model(self):

        provider = OpenAIProvider(
            model="test-model",
            client=Mock(),
        )

        self.assertEqual(
            provider.model,
            "test-model",
        )

    def test_environment_model(self):

        with patch.dict(
            os.environ,
            {"OPENAI_MODEL": "environment-model"},
            clear=True,
        ):

            provider = OpenAIProvider(
                client=Mock()
            )

        self.assertEqual(
            provider.model,
            "environment-model",
        )

    def test_missing_model_rejected(self):

        with patch.dict(
            os.environ,
            {},
            clear=True,
        ):

            with self.assertRaises(ProviderError) as caught:

                OpenAIProvider(client=Mock())

        self.assertEqual(
            caught.exception.code,
            "INVALID_OPENAI_MODEL",
        )

    def test_invalid_models_rejected(self):

        for model in (
            "",
            " ",
            " model",
            "model ",
            123,
            "x" * 129,
        ):

            with self.subTest(model=model):

                with self.assertRaises(ProviderError):

                    OpenAIProvider(
                        model=model,
                        client=Mock(),
                    )

    def test_missing_credentials_rejected(self):

        with patch.dict(
            os.environ,
            {},
            clear=True,
        ):

            with self.assertRaises(ProviderError) as caught:

                OpenAIProvider(model="test-model")

        self.assertEqual(
            caught.exception.code,
            "OPENAI_CONFIGURATION_ERROR",
        )

    def test_controlled_client_configuration(self):

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "fake-test-key"},
            clear=True,
        ):

            with patch(
                "ai_intelligence.openai_provider.OpenAI"
            ) as factory:

                OpenAIProvider(model="test-model")

        factory.assert_called_once_with(
            api_key="fake-test-key",
            base_url=OPENAI_BASE_URL,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
        )

    def test_configuration_error_sanitised(self):

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "fake-test-key"},
            clear=True,
        ):

            with patch(
                "ai_intelligence.openai_provider.OpenAI",
                side_effect=RuntimeError(
                    "Sensitive credential information"
                ),
            ):

                with self.assertRaises(ProviderError) as caught:

                    OpenAIProvider(model="test-model")

        self.assertNotIn(
            "Sensitive credential",
            str(caught.exception),
        )

    def test_injected_client_not_closed(self):

        client = Mock()

        provider = OpenAIProvider(
            model="test-model",
            client=client,
        )

        provider.close()

        client.close.assert_not_called()

    def test_owned_client_closed(self):

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "fake-test-key"},
            clear=True,
        ):

            with patch(
                "ai_intelligence.openai_provider.OpenAI"
            ) as factory:

                provider = OpenAIProvider(
                    model="test-model"
                )

                provider.close()

                factory.return_value.close.assert_called_once()


class OpenAIRequestValidationTests(unittest.TestCase):

    def setUp(self):

        self.messages = [
            ConversationMessage(
                role="system",
                content="Interpret financial assessment requests.",
            ),
            ConversationMessage(
                role="user",
                content="How is my portfolio today?",
            ),
        ]

        self.tools = deepcopy(INTENT_TOOLS)

    def test_valid_message_conversion(self):

        result = build_openai_messages(self.messages)

        self.assertEqual(
            result,
            [
                {
                    "role": "system",
                    "content": self.messages[0].content,
                },
                {
                    "role": "user",
                    "content": self.messages[1].content,
                },
            ],
        )

    def test_empty_messages_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_messages([])

    def test_reversed_messages_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_messages(
                list(reversed(self.messages))
            )

    def test_additional_message_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_messages(
                self.messages + [self.messages[1]]
            )

    def test_raw_dictionary_message_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_messages(
                [
                    message.model_dump()
                    for message in self.messages
                ]
            )

    def test_combined_input_limit(self):

        messages = [
            ConversationMessage(
                role="system",
                content="x" * 32000,
            ),
            ConversationMessage(
                role="user",
                content="x" * 4001,
            ),
        ]

        with self.assertRaises(ValueError):

            build_openai_messages(messages)

    def test_valid_tool_conversion(self):

        result = build_openai_tools(self.tools)

        self.assertEqual(len(result), 2)

        self.assertEqual(
            {tool["name"] for tool in result},
            {
                "assess_portfolio",
                "assess_property",
            },
        )

        for tool in result:

            self.assertEqual(
                tool["type"],
                "function",
            )

            self.assertIs(tool["strict"], True)

    def test_tool_conversion_does_not_mutate_input(self):

        original = deepcopy(self.tools)

        converted = build_openai_tools(self.tools)

        converted[0]["parameters"]["type"] = "array"

        self.assertEqual(self.tools, original)

    def test_missing_tool_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools[:1])

    def test_extra_tool_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_tools(
                self.tools + [self.tools[0]]
            )

    def test_unapproved_tool_rejected(self):

        self.tools[0]["name"] = "transfer_funds"

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools)

    def test_duplicate_tool_rejected(self):

        with self.assertRaises(ValueError):

            build_openai_tools(
                [self.tools[0], self.tools[0]]
            )

    def test_non_strict_tool_rejected(self):

        self.tools[0]["strict"] = False

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools)

    def test_modified_schema_rejected(self):

        self.tools[0]["parameters"][
            "additionalProperties"
        ] = True

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools)

    def test_unexpected_tool_field_rejected(self):

        self.tools[0]["execute"] = True

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools)

    def test_blank_description_rejected(self):

        self.tools[0]["description"] = " "

        with self.assertRaises(ValueError):

            build_openai_tools(self.tools)


class OpenAIArgumentTests(unittest.TestCase):

    def test_empty_object_accepted(self):

        self.assertEqual(
            parse_tool_arguments("{}"),
            {},
        )

    def test_property_reference_accepted(self):

        self.assertEqual(
            parse_tool_arguments(
                '{"property_reference":"22 Hedges Avenue"}'
            ),
            {
                "property_reference": "22 Hedges Avenue"
            },
        )

    def test_malformed_json_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments('{"broken":')

    def test_duplicate_keys_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments(
                '{"property_reference":"A",'
                '"property_reference":"B"}'
            )

    def test_nested_duplicate_keys_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments(
                '{"nested":{"a":1,"a":2}}'
            )

    def test_nonfinite_values_rejected(self):

        for value in ("NaN", "Infinity", "-Infinity"):

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    parse_tool_arguments(
                        '{"value":' + value + '}'
                    )

    def test_non_object_arguments_rejected(self):

        for arguments in (
            "[]",
            "null",
            "true",
            "123",
            '"text"',
        ):

            with self.subTest(arguments=arguments):

                with self.assertRaises(ValueError):

                    parse_tool_arguments(arguments)

    def test_non_string_arguments_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments({})

    def test_blank_arguments_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments(" ")

    def test_oversized_arguments_rejected(self):

        with self.assertRaises(ValueError):

            parse_tool_arguments(
                json.dumps({"value": "x" * 4096})
            )


class OpenAIResponseValidationTests(unittest.TestCase):

    def test_portfolio_assessment(self):

        result = parse_openai_response(
            make_response(make_call())
        )

        self.assertEqual(
            result.response_type,
            "TOOL_CALLS",
        )

        self.assertEqual(
            result.tool_calls[0].name,
            "assess_portfolio",
        )

        self.assertEqual(
            result.tool_calls[0].arguments,
            {},
        )

    def test_property_assessment(self):

        result = parse_openai_response(
            make_response(
                make_call(
                    name="assess_property",
                    arguments=(
                        '{"property_reference":'
                        '"22 Hedges Avenue"}'
                    ),
                )
            )
        )

        self.assertEqual(
            result.tool_calls[0].arguments,
            {
                "property_reference": "22 Hedges Avenue"
            },
        )

    def test_reasoning_with_valid_call(self):

        result = parse_openai_response(
            make_response(
                SimpleNamespace(type="reasoning"),
                make_call(),
            )
        )

        self.assertEqual(
            result.response_type,
            "TOOL_CALLS",
        )

    def test_incomplete_response_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(),
                    status="incomplete",
                )
            )

    def test_failed_response_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(),
                    status="failed",
                )
            )

    def test_empty_output_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(make_response())

    def test_unknown_output_type_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    SimpleNamespace(
                        type="unexpected_output"
                    )
                )
            )

    def test_reasoning_only_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    SimpleNamespace(type="reasoning")
                )
            )

    def test_unauthorised_operation_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(name="transfer_funds")
                )
            )

    def test_portfolio_override_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(
                        arguments=(
                            '{"portfolio_id":"other-fund"}'
                        )
                    )
                )
            )

    def test_missing_property_reference_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(name="assess_property")
                )
            )

    def test_extra_property_arguments_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(
                        name="assess_property",
                        arguments=json.dumps(
                            {
                                "property_reference": "22 Hedges Avenue",
                                "portfolio_id": "other-fund",
                            }
                        ),
                    )
                )
            )

    def test_invalid_property_references_rejected(self):

        for reference in (
            "",
            " ",
            None,
            123,
            "x" * 257,
        ):

            with self.subTest(reference=reference):

                with self.assertRaises(ValueError):

                    parse_openai_response(
                        make_response(
                            make_call(
                                name="assess_property",
                                arguments=json.dumps(
                                    {
                                        "property_reference": reference
                                    }
                                ),
                            )
                        )
                    )

    def test_incomplete_function_call_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(status="in_progress")
                )
            )

    def test_multiple_operations_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(call_id="call_001"),
                    make_call(call_id="call_002"),
                )
            )

    def test_duplicate_call_identifiers_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(),
                    make_call(),
                )
            )

    def test_blank_call_identifier_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_call(call_id=" ")
                )
            )

    def test_mixed_text_and_call_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_message("Portfolio valuation is AUD 999M."),
                    make_call(),
                )
            )

    def test_unverified_text_not_returned(self):

        result = parse_openai_response(
            make_response(
                make_message(
                    "Your portfolio is worth AUD 999M."
                )
            )
        )

        self.assertEqual(
            result.response_type,
            "CLARIFICATION",
        )

        self.assertNotIn(
            "999M",
            result.content,
        )

        self.assertEqual(
            result.tool_calls,
            [],
        )

    def test_refusal_does_not_execute_tools(self):

        result = parse_openai_response(
            make_response(make_refusal())
        )

        self.assertEqual(
            result.response_type,
            "FINAL_ANSWER",
        )

        self.assertEqual(
            result.tool_calls,
            [],
        )

    def test_refusal_with_call_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(
                    make_refusal(),
                    make_call(),
                )
            )

    def test_blank_output_text_rejected(self):

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(make_message(" "))
            )

    def test_incomplete_message_rejected(self):

        message = make_message("Please clarify.")
        message.status = "incomplete"

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(message)
            )

    def test_unexpected_message_role_rejected(self):

        message = make_message("Please clarify.")
        message.role = "user"

        with self.assertRaises(ValueError):

            parse_openai_response(
                make_response(message)
            )


class OpenAIProviderExecutionTests(unittest.TestCase):

    def setUp(self):

        self.client = Mock()

        self.provider = OpenAIProvider(
            model="test-model",
            client=self.client,
        )

        self.messages = [
            ConversationMessage(
                role="system",
                content="Interpret financial assessment requests.",
            ),
            ConversationMessage(
                role="user",
                content="How is my portfolio today?",
            ),
        ]

        self.tools = deepcopy(INTENT_TOOLS)

        self.client.responses.create.return_value = (
            make_response(make_call())
        )

    def test_successful_provider_execution(self):

        result = self.provider.generate_response(
            self.messages,
            self.tools,
        )

        self.assertEqual(
            result.response_type,
            "TOOL_CALLS",
        )

        self.client.responses.create.assert_called_once()

    def test_controlled_request_parameters(self):

        self.provider.generate_response(
            self.messages,
            self.tools,
        )

        arguments = (
            self.client.responses.create.call_args.kwargs
        )

        self.assertEqual(
            arguments["model"],
            "test-model",
        )

        self.assertEqual(
            arguments["tool_choice"],
            "auto",
        )

        self.assertIs(
            arguments["parallel_tool_calls"],
            False,
        )

        self.assertIs(arguments["store"], False)
        self.assertIs(arguments["stream"], False)
        self.assertIs(arguments["background"], False)

        self.assertEqual(
            arguments["timeout"],
            REQUEST_TIMEOUT,
        )

        self.assertEqual(
            arguments["max_output_tokens"],
            MAX_OUTPUT_TOKENS,
        )

        self.assertEqual(
            len(arguments["tools"]),
            2,
        )

    def test_only_system_and_user_messages_sent(self):

        self.provider.generate_response(
            self.messages,
            self.tools,
        )

        arguments = (
            self.client.responses.create.call_args.kwargs
        )

        self.assertEqual(
            arguments["input"],
            build_openai_messages(self.messages),
        )

    def test_invalid_request_prevents_api_call(self):

        with self.assertRaises(ProviderError) as caught:

            self.provider.generate_response(
                [],
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "INVALID_PROVIDER_REQUEST",
        )

        self.client.responses.create.assert_not_called()

    def test_invalid_tool_prevents_api_call(self):

        self.tools[0]["name"] = "transfer_funds"

        with self.assertRaises(ProviderError):

            self.provider.generate_response(
                self.messages,
                self.tools,
            )

        self.client.responses.create.assert_not_called()

    def test_invalid_response_controlled_error(self):

        self.client.responses.create.return_value = (
            make_response(
                make_call(name="transfer_funds")
            )
        )

        with self.assertRaises(ProviderError) as caught:

            self.provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "INVALID_OPENAI_RESPONSE",
        )

    def test_unexpected_exception_sanitised(self):

        self.client.responses.create.side_effect = (
            RuntimeError(
                "Sensitive API credential information"
            )
        )

        with self.assertRaises(ProviderError) as caught:

            self.provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "OPENAI_UNEXPECTED_ERROR",
        )

        self.assertNotIn(
            "Sensitive API credential",
            str(caught.exception),
        )

    def test_no_automatic_retry_after_failure(self):

        self.client.responses.create.side_effect = (
            RuntimeError("Unexpected failure")
        )

        with self.assertRaises(ProviderError):

            self.provider.generate_response(
                self.messages,
                self.tools,
            )

        self.client.responses.create.assert_called_once()

    def test_provider_does_not_mutate_inputs(self):

        original_messages = deepcopy(self.messages)
        original_tools = deepcopy(self.tools)

        self.provider.generate_response(
            self.messages,
            self.tools,
        )

        self.assertEqual(
            self.messages,
            original_messages,
        )

        self.assertEqual(
            self.tools,
            original_tools,
        )


if __name__ == "__main__":

    unittest.main()