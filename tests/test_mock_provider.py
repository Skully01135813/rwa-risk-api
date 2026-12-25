"""Automated tests for the deterministic simulated AI provider."""

import unittest

from pydantic import ValidationError

from ai_intelligence.provider import (
    AIProvider,
    ConversationMessage,
    ProviderError,
    ProviderResponse,
    ToolCall,
)

from ai_intelligence.mock_provider import MockAIProvider
from ai_intelligence.tool_definitions import get_tool_definitions


def make_messages():

    return [
        ConversationMessage(
            role="user",
            content="How is my portfolio today?",
        )
    ]


def make_answer(content="Financial intelligence service is ready."):

    return ProviderResponse(
        response_type="FINAL_ANSWER",
        content=content,
    )


def make_tool_response():

    return ProviderResponse(
        response_type="TOOL_CALLS",
        tool_calls=[
            ToolCall(
                call_id="call_001",
                name="get_portfolio_risk",
                arguments={
                    "portfolio_id": "australian-property-fund"
                },
            )
        ],
    )


class MockProviderTests(unittest.TestCase):

    def test_implements_provider_interface(self):

        provider = MockAIProvider([])

        self.assertIsInstance(provider, AIProvider)

    def test_initial_call_count(self):

        provider = MockAIProvider([make_answer()])

        self.assertEqual(provider.call_count, 0)

    def test_initial_remaining_responses(self):

        provider = MockAIProvider([
            make_answer(),
            make_answer(),
        ])

        self.assertEqual(provider.remaining_responses, 2)

    def test_final_answer(self):

        provider = MockAIProvider([make_answer()])

        response = provider.generate_response(
            make_messages(),
            [],
        )

        self.assertEqual(
            response.response_type,
            "FINAL_ANSWER",
        )

        self.assertEqual(
            response.content,
            "Financial intelligence service is ready.",
        )

    def test_clarification_response(self):

        provider = MockAIProvider([
            ProviderResponse(
                response_type="CLARIFICATION",
                content="Which portfolio do you mean?",
            )
        ])

        response = provider.generate_response(
            make_messages(),
            [],
        )

        self.assertEqual(
            response.response_type,
            "CLARIFICATION",
        )

    def test_financial_tool_request(self):

        provider = MockAIProvider([make_tool_response()])

        response = provider.generate_response(
            make_messages(),
            get_tool_definitions(),
        )

        self.assertEqual(
            response.response_type,
            "TOOL_CALLS",
        )

        self.assertEqual(
            response.tool_calls[0].name,
            "get_portfolio_risk",
        )

        self.assertEqual(
            response.tool_calls[0].arguments,
            {"portfolio_id": "australian-property-fund"},
        )

    def test_response_sequence_order(self):

        provider = MockAIProvider([
            make_answer("First response."),
            make_answer("Second response."),
            make_answer("Third response."),
        ])

        for expected in (
            "First response.",
            "Second response.",
            "Third response.",
        ):

            response = provider.generate_response(
                make_messages(),
                [],
            )

            self.assertEqual(response.content, expected)

    def test_call_count_increments(self):

        provider = MockAIProvider([
            make_answer(),
            make_answer(),
        ])

        provider.generate_response(make_messages(), [])
        provider.generate_response(make_messages(), [])

        self.assertEqual(provider.call_count, 2)

    def test_remaining_responses_decreases(self):

        provider = MockAIProvider([
            make_answer(),
            make_answer(),
        ])

        provider.generate_response(make_messages(), [])

        self.assertEqual(provider.remaining_responses, 1)

    def test_empty_script_exhaustion(self):

        provider = MockAIProvider([])

        with self.assertRaises(ProviderError) as context:

            provider.generate_response(make_messages(), [])

        self.assertEqual(
            context.exception.code,
            "MOCK_RESPONSES_EXHAUSTED",
        )

        self.assertFalse(context.exception.retryable)

    def test_consumed_script_exhaustion(self):

        provider = MockAIProvider([make_answer()])

        provider.generate_response(make_messages(), [])

        with self.assertRaises(ProviderError) as context:

            provider.generate_response(make_messages(), [])

        self.assertEqual(
            context.exception.code,
            "MOCK_RESPONSES_EXHAUSTED",
        )

        self.assertEqual(provider.remaining_responses, 0)

    def test_scripted_provider_failure(self):

        provider = MockAIProvider([
            ProviderError(
                code="PROVIDER_UNAVAILABLE",
                message="Provider unavailable.",
                retryable=True,
            )
        ])

        with self.assertRaises(ProviderError) as context:

            provider.generate_response(make_messages(), [])

        self.assertEqual(
            context.exception.code,
            "PROVIDER_UNAVAILABLE",
        )

        self.assertTrue(context.exception.retryable)
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(provider.remaining_responses, 0)

    def test_recovery_after_scripted_failure(self):

        provider = MockAIProvider([
            ProviderError("TEMPORARY_FAILURE", "Retry later.", True),
            make_answer("Provider recovered."),
        ])

        with self.assertRaises(ProviderError):

            provider.generate_response(make_messages(), [])

        response = provider.generate_response(
            make_messages(),
            [],
        )

        self.assertEqual(
            response.content,
            "Provider recovered.",
        )

    def test_invalid_script_container_rejected(self):

        with self.assertRaises(TypeError):

            MockAIProvider("invalid")

    def test_invalid_script_response_rejected(self):

        with self.assertRaises(TypeError):

            MockAIProvider([{"response_type": "FINAL_ANSWER"}])

    def test_mutated_script_response_rejected(self):

        response = make_answer()
        response.content = None

        with self.assertRaises(ValidationError):

            MockAIProvider([response])

    def test_empty_messages_rejected(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError) as context:

            provider.generate_response([], [])

        self.assertEqual(
            context.exception.code,
            "INVALID_PROVIDER_REQUEST",
        )

    def test_invalid_message_container_rejected(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError):

            provider.generate_response("invalid", [])

    def test_invalid_message_item_rejected(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError):

            provider.generate_response(
                [{"role": "user", "content": "Hello"}],
                [],
            )

    def test_mutated_message_rejected(self):

        provider = MockAIProvider([make_answer()])

        message = make_messages()[0]
        message.content = None

        with self.assertRaises(ProviderError):

            provider.generate_response([message], [])

    def test_invalid_tool_container_rejected(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError):

            provider.generate_response(
                make_messages(),
                {},
            )

    def test_invalid_tool_item_rejected(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError):

            provider.generate_response(
                make_messages(),
                ["invalid"],
            )

    def test_invalid_request_does_not_consume_response(self):

        provider = MockAIProvider([make_answer()])

        with self.assertRaises(ProviderError):

            provider.generate_response([], [])

        self.assertEqual(provider.remaining_responses, 1)
        self.assertEqual(provider.call_count, 0)

    def test_request_recording(self):

        provider = MockAIProvider([make_answer()])

        messages = make_messages()
        tools = get_tool_definitions()

        provider.generate_response(messages, tools)

        recorded = provider.requests[0]

        self.assertEqual(
            recorded["messages"][0]["content"],
            "How is my portfolio today?",
        )

        self.assertEqual(recorded["tools"], tools)

    def test_recorded_messages_are_independent(self):

        provider = MockAIProvider([make_answer()])

        messages = make_messages()

        provider.generate_response(messages, [])

        messages[0].content = "Modified message."

        self.assertEqual(
            provider.requests[0]["messages"][0]["content"],
            "How is my portfolio today?",
        )

    def test_recorded_tools_are_independent(self):

        provider = MockAIProvider([make_answer()])

        tools = get_tool_definitions()

        original_name = tools[0]["name"]

        provider.generate_response(make_messages(), tools)

        tools[0]["name"] = "modified_tool"

        self.assertEqual(
            provider.requests[0]["tools"][0]["name"],
            original_name,
        )

    def test_returned_request_history_is_independent(self):

        provider = MockAIProvider([make_answer()])

        provider.generate_response(make_messages(), [])

        history = provider.requests

        history[0]["messages"][0]["content"] = "Modified."
        history.clear()

        self.assertEqual(provider.call_count, 1)

        self.assertEqual(
            provider.requests[0]["messages"][0]["content"],
            "How is my portfolio today?",
        )

    def test_scripted_response_is_independent(self):

        original = make_answer("Original response.")

        provider = MockAIProvider([original])

        original.content = "Modified response."

        response = provider.generate_response(
            make_messages(),
            [],
        )

        self.assertEqual(
            response.content,
            "Original response.",
        )

    def test_nested_tool_arguments_are_independent(self):

        original = make_tool_response()

        provider = MockAIProvider([original])

        original.tool_calls[0].arguments["portfolio_id"] = (
            "modified-portfolio"
        )

        response = provider.generate_response(
            make_messages(),
            get_tool_definitions(),
        )

        self.assertEqual(
            response.tool_calls[0].arguments["portfolio_id"],
            "australian-property-fund",
        )

    def test_returned_response_does_not_modify_next_response(self):

        original = make_tool_response()

        provider = MockAIProvider([
            original,
            original,
        ])

        first = provider.generate_response(
            make_messages(),
            [],
        )

        first.tool_calls[0].arguments["portfolio_id"] = (
            "modified-portfolio"
        )

        second = provider.generate_response(
            make_messages(),
            [],
        )

        self.assertEqual(
            second.tool_calls[0].arguments["portfolio_id"],
            "australian-property-fund",
        )


if __name__ == "__main__":
    unittest.main()
