"""Automated safety tests for AI provider communication contracts."""

import unittest

from pydantic import ValidationError

from ai_intelligence.provider import (
    AIProvider,
    ProviderError,
    ProviderResponse,
    ConversationMessage,
    ToolCall,
    MAX_MESSAGE_LENGTH,
    MAX_TOOL_CALLS,
    MAX_IDENTIFIER_LENGTH,
)


def make_tool_call(call_id="call_001"):

    return ToolCall(
        call_id=call_id,
        name="get_portfolio_risk",
        arguments={
            "portfolio_id": "australian-property-fund"
        },
    )


class AIProviderTests(unittest.TestCase):

    def test_abstract_provider_cannot_be_instantiated(self):

        with self.assertRaises(TypeError):
            AIProvider()

    def test_provider_error_attributes(self):

        error = ProviderError(
            code="PROVIDER_UNAVAILABLE",
            message="Provider unavailable.",
            retryable=True,
        )

        self.assertEqual(error.code, "PROVIDER_UNAVAILABLE")
        self.assertEqual(error.message, "Provider unavailable.")
        self.assertTrue(error.retryable)
        self.assertEqual(str(error), "Provider unavailable.")

    def test_provider_error_default_not_retryable(self):

        error = ProviderError("FAILED", "Request failed.")

        self.assertFalse(error.retryable)

    def test_valid_tool_call(self):

        tool = make_tool_call()

        self.assertEqual(tool.call_id, "call_001")
        self.assertEqual(tool.name, "get_portfolio_risk")
        self.assertEqual(
            tool.arguments["portfolio_id"],
            "australian-property-fund",
        )

    def test_empty_tool_call_identifier_rejected(self):

        with self.assertRaises(ValidationError):
            make_tool_call("")

    def test_blank_tool_call_identifier_rejected(self):

        with self.assertRaises(ValidationError):
            make_tool_call("   ")

    def test_identifier_whitespace_rejected(self):

        with self.assertRaises(ValidationError):
            make_tool_call(" call_001 ")

    def test_oversized_identifier_rejected(self):

        with self.assertRaises(ValidationError):
            make_tool_call("x" * (MAX_IDENTIFIER_LENGTH + 1))

    def test_blank_tool_name_rejected(self):

        with self.assertRaises(ValidationError):
            ToolCall(
                call_id="call_001",
                name=" ",
                arguments={},
            )

    def test_invalid_arguments_type_rejected(self):

        with self.assertRaises(ValidationError):
            ToolCall(
                call_id="call_001",
                name="get_portfolio_risk",
                arguments="invalid",
            )

    def test_extra_tool_fields_rejected(self):

        with self.assertRaises(ValidationError):
            ToolCall(
                call_id="call_001",
                name="get_portfolio_risk",
                arguments={},
                unexpected=True,
            )

    def test_valid_user_message(self):

        message = ConversationMessage(
            role="user",
            content="How is my portfolio today?",
        )

        self.assertEqual(message.role, "user")
        self.assertEqual(message.tool_calls, [])

    def test_valid_system_message(self):

        message = ConversationMessage(
            role="system",
            content="Use validated financial information.",
        )

        self.assertEqual(message.role, "system")

    def test_invalid_message_role_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="administrator",
                content="Invalid role.",
            )

    def test_empty_message_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(role="user")

    def test_blank_message_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="user",
                content="   ",
            )

    def test_oversized_message_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="user",
                content="x" * (MAX_MESSAGE_LENGTH + 1),
            )

    def test_message_length_boundary_accepted(self):

        message = ConversationMessage(
            role="user",
            content="x" * MAX_MESSAGE_LENGTH,
        )

        self.assertEqual(
            len(message.content),
            MAX_MESSAGE_LENGTH,
        )

    def test_user_tool_requests_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="user",
                content="Execute this tool.",
                tool_calls=[make_tool_call()],
            )

    def test_valid_assistant_tool_request(self):

        message = ConversationMessage(
            role="assistant",
            tool_calls=[make_tool_call()],
        )

        self.assertEqual(len(message.tool_calls), 1)
        self.assertIsNone(message.content)

    def test_valid_tool_result_message(self):

        message = ConversationMessage(
            role="tool",
            content='{"success": true}',
            tool_call_id="call_001",
        )

        self.assertEqual(message.tool_call_id, "call_001")

    def test_tool_result_requires_identifier(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="tool",
                content="Financial result.",
            )

    def test_tool_result_requires_content(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="tool",
                tool_call_id="call_001",
            )

    def test_tool_result_cannot_request_tools(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="tool",
                content="Financial result.",
                tool_call_id="call_001",
                tool_calls=[make_tool_call()],
            )

    def test_non_tool_message_cannot_reference_call(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="user",
                content="Invalid reference.",
                tool_call_id="call_001",
            )

    def test_duplicate_message_tool_identifiers_rejected(self):

        with self.assertRaises(ValidationError):
            ConversationMessage(
                role="assistant",
                tool_calls=[
                    make_tool_call(),
                    make_tool_call(),
                ],
            )

    def test_valid_final_answer(self):

        response = ProviderResponse(
            response_type="FINAL_ANSWER",
            content="Financial assessment complete.",
        )

        self.assertEqual(response.response_type, "FINAL_ANSWER")
        self.assertEqual(response.tool_calls, [])

    def test_valid_clarification(self):

        response = ProviderResponse(
            response_type="CLARIFICATION",
            content="Which property do you mean?",
        )

        self.assertEqual(response.response_type, "CLARIFICATION")

    def test_valid_tool_call_response(self):

        response = ProviderResponse(
            response_type="TOOL_CALLS",
            tool_calls=[make_tool_call()],
        )

        self.assertEqual(len(response.tool_calls), 1)
        self.assertIsNone(response.content)

    def test_empty_tool_call_response_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="TOOL_CALLS",
                tool_calls=[],
            )

    def test_tool_call_response_with_answer_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="TOOL_CALLS",
                content="Unverified financial answer.",
                tool_calls=[make_tool_call()],
            )

    def test_final_answer_without_content_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="FINAL_ANSWER",
            )

    def test_final_answer_with_tools_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="FINAL_ANSWER",
                content="Financial answer.",
                tool_calls=[make_tool_call()],
            )

    def test_blank_clarification_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="CLARIFICATION",
                content="   ",
            )

    def test_invalid_response_type_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="UNKNOWN",
                content="Invalid response.",
            )

    def test_duplicate_response_tool_identifiers_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="TOOL_CALLS",
                tool_calls=[
                    make_tool_call(),
                    make_tool_call(),
                ],
            )

    def test_excessive_tool_calls_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="TOOL_CALLS",
                tool_calls=[
                    make_tool_call(f"call_{index}")
                    for index in range(MAX_TOOL_CALLS + 1)
                ],
            )

    def test_tool_call_limit_boundary_accepted(self):

        response = ProviderResponse(
            response_type="TOOL_CALLS",
            tool_calls=[
                make_tool_call(f"call_{index}")
                for index in range(MAX_TOOL_CALLS)
            ],
        )

        self.assertEqual(
            len(response.tool_calls),
            MAX_TOOL_CALLS,
        )

    def test_oversized_response_rejected(self):

        with self.assertRaises(ValidationError):
            ProviderResponse(
                response_type="FINAL_ANSWER",
                content="x" * (MAX_MESSAGE_LENGTH + 1),
            )

    def test_mutated_response_revalidation(self):

        response = ProviderResponse(
            response_type="FINAL_ANSWER",
            content="Valid response.",
        )

        response.content = None

        with self.assertRaises(ValidationError):
            ProviderResponse.model_validate(response)


if __name__ == "__main__":
    unittest.main()
