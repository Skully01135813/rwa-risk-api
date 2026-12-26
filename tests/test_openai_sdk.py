"""Offline integration tests using the installed OpenAI SDK."""

import json
import unittest

from copy import deepcopy
from unittest.mock import Mock

import httpx2
import openai

from ai_intelligence.assistant import INTENT_TOOLS

from ai_intelligence.provider import (
    ConversationMessage,
    ProviderError,
)

from ai_intelligence.openai_provider import (
    OpenAIProvider,
    OPENAI_BASE_URL,
    REQUEST_TIMEOUT,
    MAX_OUTPUT_TOKENS,
)


class OpenAISDKExceptionTests(unittest.TestCase):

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

        self.request = httpx2.Request(
            "POST",
            OPENAI_BASE_URL + "/responses",
        )

    def make_status_error(self, error_class, status):

        response = httpx2.Response(
            status,
            request=self.request,
            json={
                "error": {
                    "message": "Sensitive test information",
                }
            },
        )

        return error_class(
            "Sensitive test information",
            response=response,
            body=response.json(),
        )

    def assert_provider_failure(
        self,
        exception,
        expected_code,
        retryable=False,
    ):

        self.client.responses.create.side_effect = exception

        with self.assertRaises(ProviderError) as caught:

            self.provider.generate_response(
                self.messages,
                self.tools,
            )

        error = caught.exception

        self.assertEqual(
            error.code,
            expected_code,
        )

        self.assertIs(
            error.retryable,
            retryable,
        )

        self.assertNotIn(
            "Sensitive test information",
            str(error),
        )

        self.client.responses.create.assert_called_once()

    def test_authentication_failure(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.AuthenticationError,
                401,
            ),
            "OPENAI_AUTHENTICATION_FAILED",
        )

    def test_rate_limit_failure(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.RateLimitError,
                429,
            ),
            "OPENAI_RATE_LIMITED",
            retryable=True,
        )

    def test_timeout_failure(self):

        self.assert_provider_failure(
            openai.APITimeoutError(
                request=self.request,
            ),
            "OPENAI_TIMEOUT",
            retryable=True,
        )

    def test_connection_failure(self):

        self.assert_provider_failure(
            openai.APIConnectionError(
                message="Sensitive test information",
                request=self.request,
            ),
            "OPENAI_CONNECTION_FAILED",
            retryable=True,
        )

    def test_bad_request_failure(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.BadRequestError,
                400,
            ),
            "OPENAI_API_ERROR",
        )

    def test_permission_failure(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.PermissionDeniedError,
                403,
            ),
            "OPENAI_API_ERROR",
        )

    def test_internal_server_failure(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.InternalServerError,
                500,
            ),
            "OPENAI_API_ERROR",
            retryable=True,
        )

    def test_request_timeout_status(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.APIStatusError,
                408,
            ),
            "OPENAI_API_ERROR",
            retryable=True,
        )

    def test_conflict_status(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.APIStatusError,
                409,
            ),
            "OPENAI_API_ERROR",
            retryable=True,
        )

    def test_service_unavailable_status(self):

        self.assert_provider_failure(
            self.make_status_error(
                openai.APIStatusError,
                503,
            ),
            "OPENAI_API_ERROR",
            retryable=True,
        )

    def test_generic_openai_error(self):

        self.assert_provider_failure(
            openai.OpenAIError(
                "Sensitive test information"
            ),
            "OPENAI_PROVIDER_ERROR",
        )


class OpenAIHTTPTransportTests(unittest.TestCase):

    def setUp(self):

        self.requests = []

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

    def make_response_payload(self, output):

        return {
            "id": "resp_test_001",
            "object": "response",
            "created_at": 1798243200,
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "metadata": {},
            "model": "test-model",
            "output": output,
            "parallel_tool_calls": False,
            "temperature": 1.0,
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
        }

    def make_function_call(
        self,
        name="assess_portfolio",
        arguments="{}",
    ):

        return {
            "id": "fc_test_001",
            "type": "function_call",
            "call_id": "call_test_001",
            "name": name,
            "arguments": arguments,
            "status": "completed",
        }

    def make_provider(
        self,
        payload,
        status_code=200,
    ):

        def handler(request):

            self.requests.append(request)

            return httpx2.Response(
                status_code,
                json=payload,
                request=request,
            )

        transport = httpx2.MockTransport(handler)

        http_client = httpx2.Client(
            transport=transport,
            trust_env=False,
        )

        self.addCleanup(http_client.close)

        sdk_client = openai.OpenAI(
            api_key="fake-offline-test-key",
            base_url=OPENAI_BASE_URL,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
            http_client=http_client,
        )

        self.addCleanup(sdk_client.close)

        return OpenAIProvider(
            model="test-model",
            client=sdk_client,
        )

    def test_sdk_portfolio_response(self):

        provider = self.make_provider(
            self.make_response_payload(
                [self.make_function_call()]
            )
        )

        result = provider.generate_response(
            self.messages,
            self.tools,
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
            len(self.requests),
            1,
        )

    def test_sdk_property_response(self):

        provider = self.make_provider(
            self.make_response_payload(
                [
                    self.make_function_call(
                        name="assess_property",
                        arguments=json.dumps(
                            {
                                "property_reference":
                                    "22 Hedges Avenue"
                            }
                        ),
                    )
                ]
            )
        )

        result = provider.generate_response(
            self.messages,
            self.tools,
        )

        self.assertEqual(
            result.tool_calls[0].arguments,
            {
                "property_reference": "22 Hedges Avenue"
            },
        )

    def test_serialised_request_configuration(self):

        provider = self.make_provider(
            self.make_response_payload(
                [self.make_function_call()]
            )
        )

        provider.generate_response(
            self.messages,
            self.tools,
        )

        self.assertEqual(len(self.requests), 1)

        request = self.requests[0]

        self.assertEqual(
            request.method,
            "POST",
        )

        self.assertEqual(
            str(request.url),
            OPENAI_BASE_URL + "/responses",
        )

        body = json.loads(request.content)

        self.assertEqual(
            body["model"],
            "test-model",
        )

        self.assertIs(
            body["parallel_tool_calls"],
            False,
        )

        self.assertIs(body["store"], False)
        self.assertIs(body["stream"], False)
        self.assertIs(body["background"], False)

        self.assertEqual(
            body["max_output_tokens"],
            MAX_OUTPUT_TOKENS,
        )

        self.assertEqual(
            body["tool_choice"],
            "auto",
        )

        self.assertEqual(
            len(body["input"]),
            2,
        )

        self.assertEqual(
            {tool["name"] for tool in body["tools"]},
            {
                "assess_portfolio",
                "assess_property",
            },
        )

        for tool in body["tools"]:

            self.assertEqual(
                tool["type"],
                "function",
            )

            self.assertIs(tool["strict"], True)

    def test_sdk_unauthorised_operation_rejected(self):

        provider = self.make_provider(
            self.make_response_payload(
                [
                    self.make_function_call(
                        name="transfer_funds",
                    )
                ]
            )
        )

        with self.assertRaises(ProviderError) as caught:

            provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "INVALID_OPENAI_RESPONSE",
        )

    def test_sdk_authentication_http_error(self):

        provider = self.make_provider(
            {
                "error": {
                    "message": "Sensitive test information",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
            status_code=401,
        )

        with self.assertRaises(ProviderError) as caught:

            provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "OPENAI_AUTHENTICATION_FAILED",
        )

        self.assertNotIn(
            "Sensitive test information",
            str(caught.exception),
        )

        self.assertEqual(len(self.requests), 1)

    def test_sdk_rate_limit_no_automatic_retry(self):

        provider = self.make_provider(
            {
                "error": {
                    "message": "Rate limit exceeded",
                    "type": "rate_limit_error",
                    "code": "rate_limit_exceeded",
                }
            },
            status_code=429,
        )

        with self.assertRaises(ProviderError) as caught:

            provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "OPENAI_RATE_LIMITED",
        )

        self.assertTrue(
            caught.exception.retryable
        )

        self.assertEqual(len(self.requests), 1)

    def test_sdk_server_error_no_automatic_retry(self):

        provider = self.make_provider(
            {
                "error": {
                    "message": "Internal server error",
                    "type": "server_error",
                }
            },
            status_code=500,
        )

        with self.assertRaises(ProviderError) as caught:

            provider.generate_response(
                self.messages,
                self.tools,
            )

        self.assertEqual(
            caught.exception.code,
            "OPENAI_API_ERROR",
        )

        self.assertTrue(
            caught.exception.retryable
        )

        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":

    unittest.main()