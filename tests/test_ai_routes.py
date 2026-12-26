
import os
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from asset_routes import get_database_path
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from ai_intelligence.provider import (
    AIProvider,
    ProviderError,
    ProviderResponse,
    ToolCall,
)


PORTFOLIO_ID = "australian-property-fund"
PROPERTY_ID = "hedges-avenue-22"
ASSESSMENT_DATE = "2026-12-26"
ENDPOINT = "/assistant/query"

PORTFOLIO_PAYLOAD = {
    "question": "How is my portfolio today?",
    "portfolio_reference": PORTFOLIO_ID,
}

PROPERTY_PAYLOAD = {
    "question": "Give me information regarding 22 Hedges Avenue",
    "portfolio_reference": PORTFOLIO_ID,
}


class ScriptedTestProvider(AIProvider):

    def __init__(
        self,
        intent="assess_portfolio",
        arguments=None,
        error=None,
        cleanup_error=None,
    ):
        self.intent = intent
        self.arguments = arguments if arguments is not None else {}
        self.error = error
        self.cleanup_error = cleanup_error

        self.request_count = 0
        self.cleanup_count = 0

    def generate_response(self, messages, tools):
        self.request_count += 1

        if self.error is not None:
            raise self.error

        return ProviderResponse(
            response_type="TOOL_CALLS",
            tool_calls=[
                ToolCall(
                    call_id="test-call-001",
                    name=self.intent,
                    arguments=self.arguments,
                )
            ],
        )

    def close(self):
        self.cleanup_count += 1

        if self.cleanup_error is not None:
            raise self.cleanup_error


class TestConversationalAIRoutes(unittest.TestCase):

    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_directory.cleanup)

        self.db_path = (
            Path(self.temp_directory.name) / "test_assets.db"
        )

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        previous_overrides = app.dependency_overrides.copy()

        app.dependency_overrides[get_database_path] = (
            lambda: self.db_path
        )

        def restore_overrides():
            app.dependency_overrides.clear()
            app.dependency_overrides.update(previous_overrides)

        self.addCleanup(restore_overrides)

        environment = patch.dict(
            os.environ,
            {"RWA_ASSISTANT_ENABLED": "true"},
        )

        environment.start()
        self.addCleanup(environment.stop)

        for target in (
            "financial_snapshots.get_business_date",
            "portfolio_financial_snapshots.get_business_date",
            "repositories.get_business_date",
        ):
            date_patch = patch(
                target,
                return_value=ASSESSMENT_DATE,
            )

            date_patch.start()
            self.addCleanup(date_patch.stop)

        self.provider = ScriptedTestProvider()

        provider_patch = patch(
            "ai_routes.create_assistant_provider",
            return_value=self.provider,
        )

        self.factory = provider_patch.start()
        self.addCleanup(provider_patch.stop)

        self.client = TestClient(
            app,
            client=("127.0.0.1", 50000),
        )

        self.addCleanup(self.client.close)

    def post_query(self, payload=None):
        return self.client.post(
            ENDPOINT,
            json=(
                PORTFOLIO_PAYLOAD
                if payload is None
                else payload
            ),
        )

    def assert_provider_not_initialized(self):
        self.factory.assert_not_called()
        self.assertEqual(self.provider.request_count, 0)
        self.assertEqual(self.provider.cleanup_count, 0)

    def assert_provider_completed(self, request_count=1):
        self.factory.assert_called_once()
        self.assertEqual(
            self.provider.request_count,
            request_count,
        )
        self.assertEqual(self.provider.cleanup_count, 1)

    def assert_invalid_request(self, payload):
        response = self.post_query(payload)

        self.assertEqual(response.status_code, 422)
        self.assert_provider_not_initialized()

    def assert_disabled_response(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"]["code"],
            "ASSISTANT_DISABLED",
        )

        self.assert_provider_not_initialized()

    # Feature activation safeguards

    def test_disabled_by_default(self):
        os.environ.pop("RWA_ASSISTANT_ENABLED", None)
        self.assert_disabled_response()

    def test_explicitly_disabled(self):
        os.environ["RWA_ASSISTANT_ENABLED"] = "false"
        self.assert_disabled_response()

    def test_empty_activation_value(self):
        os.environ["RWA_ASSISTANT_ENABLED"] = ""
        self.assert_disabled_response()

    def test_uppercase_activation_rejected(self):
        os.environ["RWA_ASSISTANT_ENABLED"] = "TRUE"
        self.assert_disabled_response()

    def test_numeric_activation_rejected(self):
        os.environ["RWA_ASSISTANT_ENABLED"] = "1"
        self.assert_disabled_response()

    def test_whitespace_activation_rejected(self):
        os.environ["RWA_ASSISTANT_ENABLED"] = " true "
        self.assert_disabled_response()

    # Local access safeguards

    def test_nonlocal_client_rejected(self):
        with TestClient(
            app,
            client=("203.0.113.10", 50000),
        ) as client:

            response = client.post(
                ENDPOINT,
                json=PORTFOLIO_PAYLOAD,
            )

        self.assertEqual(response.status_code, 403)

        self.assertEqual(
            response.json()["detail"]["code"],
            "ASSISTANT_ACCESS_DENIED",
        )

        self.assert_provider_not_initialized()

    def test_ipv6_loopback_allowed(self):
        with TestClient(
            app,
            client=("::1", 50000),
        ) as client:

            response = client.post(
                ENDPOINT,
                json=PORTFOLIO_PAYLOAD,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "SUCCESS")
        self.assert_provider_completed()

    def test_forwarded_header_does_not_grant_access(self):
        with TestClient(
            app,
            client=("203.0.113.10", 50000),
        ) as client:

            response = client.post(
                ENDPOINT,
                json=PORTFOLIO_PAYLOAD,
                headers={
                    "X-Forwarded-For": "127.0.0.1",
                },
            )

        self.assertEqual(response.status_code, 403)
        self.assert_provider_not_initialized()

    # Request validation safeguards

    def test_missing_question(self):
        self.assert_invalid_request({})

    def test_empty_question(self):
        self.assert_invalid_request({"question": ""})

    def test_whitespace_question(self):
        self.assert_invalid_request({"question": "   "})

    def test_invalid_question_type(self):
        self.assert_invalid_request({"question": 123})

    def test_oversized_question(self):
        self.assert_invalid_request(
            {"question": "x" * 4001}
        )

    def test_null_question(self):
        self.assert_invalid_request({"question": None})

    def test_empty_portfolio_reference(self):
        self.assert_invalid_request({
            "question": "How is my portfolio today?",
            "portfolio_reference": "",
        })

    def test_whitespace_portfolio_reference(self):
        self.assert_invalid_request({
            "question": "How is my portfolio today?",
            "portfolio_reference": "   ",
        })

    def test_oversized_portfolio_reference(self):
        self.assert_invalid_request({
            "question": "How is my portfolio today?",
            "portfolio_reference": "x" * 257,
        })

    def test_invalid_portfolio_reference_type(self):
        self.assert_invalid_request({
            "question": "How is my portfolio today?",
            "portfolio_reference": 123,
        })

    def test_unexpected_request_field(self):
        self.assert_invalid_request({
            **PORTFOLIO_PAYLOAD,
            "override_threshold": 90,
        })

    def test_malformed_json(self):
        response = self.client.post(
            ENDPOINT,
            content='{"question":',
            headers={
                "Content-Type": "application/json",
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assert_provider_not_initialized()

    # Portfolio conversational intelligence

    def test_portfolio_query_success(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["assessment_type"], "PORTFOLIO")
        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["clarification_required"])
        self.assertIsNone(result["error"])

        self.assert_provider_completed()

    def test_portfolio_financial_totals(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        assessment = response.json()["assessment"]

        self.assertEqual(
            assessment["portfolio_id"],
            PORTFOLIO_ID,
        )

        self.assertEqual(assessment["currency"], "AUD")
        self.assertEqual(assessment["property_count"], 3)

        self.assertEqual(
            assessment["total_valuation_cents"],
            2500000000,
        )

        self.assertEqual(
            assessment["total_debt_cents"],
            1350000000,
        )

        self.assertEqual(
            assessment["total_equity_cents"],
            1150000000,
        )

        self.assertEqual(
            assessment["aggregate_ltv_percentage"],
            "54.00",
        )

        self.assertTrue(
            assessment["financial_data_complete"]
        )

        self.assert_provider_completed()

    def test_portfolio_threshold_breach(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        assessment = response.json()["assessment"]

        self.assertEqual(
            assessment["threshold_breach_count"],
            1,
        )

        self.assertEqual(
            assessment["properties_with_threshold_breaches"],
            [PROPERTY_ID],
        )

        self.assertTrue(
            assessment["human_review_required"]
        )

        self.assert_provider_completed()

    def test_portfolio_answer_discloses_simulated_data(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        answer = response.json()["answer"]

        self.assertIn("simulated", answer.lower())
        self.assertIn("2026-12-25", answer)
        self.assertIn("2026-12-26", answer)
        self.assertIn("22 Hedges Avenue", answer)
        self.assertIn("68.42%", answer)

        self.assert_provider_completed()

    def test_portfolio_execution_statistics(self):
        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        statistics = response.json()["statistics"]

        self.assertEqual(statistics["provider_iterations"], 1)
        self.assertEqual(statistics["tool_calls"], 2)
        self.assertEqual(statistics["successful_tool_calls"], 2)
        self.assertEqual(statistics["failed_tool_calls"], 0)

        self.assert_provider_completed()

    # Property conversational intelligence

    def configure_property_provider(self):
        self.provider.intent = "assess_property"

        self.provider.arguments = {
            "property_reference": "22 Hedges Avenue",
        }

    def test_property_query_success(self):
        self.configure_property_provider()

        response = self.post_query(PROPERTY_PAYLOAD)

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["assessment_type"], "PROPERTY")
        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["clarification_required"])
        self.assertIsNone(result["error"])

        self.assert_provider_completed()

    def test_property_financial_values(self):
        self.configure_property_provider()

        response = self.post_query(PROPERTY_PAYLOAD)

        self.assertEqual(response.status_code, 200)

        assessment = response.json()["assessment"]

        self.assertEqual(assessment["property_id"], PROPERTY_ID)

        self.assertEqual(
            assessment["property_name"],
            "22 Hedges Avenue",
        )

        self.assertEqual(
            assessment["portfolio_id"],
            PORTFOLIO_ID,
        )

        self.assertEqual(
            assessment["valuation_cents"],
            950000000,
        )

        self.assertEqual(
            assessment["debt_cents"],
            650000000,
        )

        self.assertEqual(
            assessment["equity_cents"],
            300000000,
        )

        self.assertEqual(
            assessment["ltv_percentage"],
            "68.42",
        )

        self.assert_provider_completed()

    def test_property_threshold_breach(self):
        self.configure_property_provider()

        response = self.post_query(PROPERTY_PAYLOAD)

        self.assertEqual(response.status_code, 200)

        assessment = response.json()["assessment"]

        self.assertEqual(
            assessment["ltv_threshold_percentage"],
            "65.00",
        )

        self.assertEqual(
            assessment["threshold_deviation_percentage_points"],
            "3.42",
        )

        self.assertTrue(assessment["threshold_breached"])
        self.assertTrue(assessment["human_review_required"])

        self.assert_provider_completed()

    def test_property_provenance_preserved(self):
        self.configure_property_provider()

        response = self.post_query(PROPERTY_PAYLOAD)

        self.assertEqual(response.status_code, 200)

        provenance = response.json()["assessment"]["provenance"]

        self.assertEqual(
            provenance["valuation"]["source"],
            "Simulated Property Valuation",
        )

        self.assertEqual(
            provenance["debt"]["source"],
            "Simulated Debt Statement",
        )

        self.assertEqual(
            provenance["risk_threshold"]["source"],
            "Simulated Lending Policy",
        )

        self.assertEqual(
            provenance["valuation"]["valuation_date"],
            "2026-12-25",
        )

        self.assert_provider_completed()

    def test_property_execution_statistics(self):
        self.configure_property_provider()

        response = self.post_query(PROPERTY_PAYLOAD)

        self.assertEqual(response.status_code, 200)

        statistics = response.json()["statistics"]

        self.assertEqual(statistics["provider_iterations"], 1)
        self.assertEqual(statistics["tool_calls"], 3)
        self.assertEqual(statistics["successful_tool_calls"], 3)
        self.assertEqual(statistics["failed_tool_calls"], 0)

        self.assert_provider_completed()

    # Clarification safeguards

    def test_missing_portfolio_requires_clarification(self):
        response = self.post_query({
            "question": "How is my portfolio today?",
        })

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(
            result["status"],
            "CLARIFICATION_REQUIRED",
        )

        self.assertTrue(result["clarification_required"])
        self.assertIsNone(result["assessment"])

        self.assert_provider_completed(request_count=0)

    # Provider initialization failures

    def test_provider_configuration_failure(self):
        self.factory.side_effect = ProviderError(
            "OPENAI_CONFIGURATION_ERROR",
            "SIMULATED_PRIVATE_CONFIGURATION_DETAILS",
        )

        with patch("ai_routes.LocalToolExecutor") as executor:
            response = self.post_query()

        self.assertEqual(response.status_code, 503)

        detail = response.json()["detail"]

        self.assertEqual(
            detail["code"],
            "ASSISTANT_PROVIDER_UNAVAILABLE",
        )

        self.assertTrue(detail["human_review_required"])

        self.assertNotIn(
            "SIMULATED_PRIVATE_CONFIGURATION_DETAILS",
            response.text,
        )

        executor.assert_not_called()
        self.factory.assert_called_once()

        self.assertEqual(self.provider.request_count, 0)
        self.assertEqual(self.provider.cleanup_count, 0)

    def test_unexpected_provider_initialization_failure(self):
        self.factory.side_effect = RuntimeError(
            "SIMULATED_PRIVATE_INITIALIZATION_DETAILS"
        )

        response = self.post_query()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["detail"]["code"],
            "ASSISTANT_EXECUTION_FAILED",
        )

        self.assertNotIn(
            "SIMULATED_PRIVATE_INITIALIZATION_DETAILS",
            response.text,
        )

        self.factory.assert_called_once()

    # Execution failure and resource cleanup

    def test_provider_timeout(self):
        self.provider.error = ProviderError(
            "OPENAI_TIMEOUT",
            "The OpenAI request timed out.",
            retryable=True,
        )

        response = self.post_query()

        self.assertEqual(response.status_code, 200)

        result = response.json()

        self.assertEqual(result["status"], "PROVIDER_ERROR")
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

        self.assert_provider_completed()

    def test_unexpected_executor_failure(self):
        with patch(
            "ai_routes.LocalToolExecutor",
            side_effect=RuntimeError(
                "SIMULATED_PRIVATE_EXECUTION_DETAILS"
            ),
        ):
            response = self.post_query()

        self.assertEqual(response.status_code, 500)

        detail = response.json()["detail"]

        self.assertEqual(
            detail["code"],
            "ASSISTANT_EXECUTION_FAILED",
        )

        self.assertTrue(detail["human_review_required"])

        self.assertNotIn(
            "SIMULATED_PRIVATE_EXECUTION_DETAILS",
            response.text,
        )

        self.assert_provider_completed(request_count=0)

    def test_response_validation_failure(self):
        with patch(
            "ai_routes.FinancialAssistant.respond",
            return_value={"status": "INVALID_STATUS"},
        ):
            response = self.post_query()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["detail"]["code"],
            "ASSISTANT_EXECUTION_FAILED",
        )

        self.assert_provider_completed(request_count=0)

    def test_cleanup_failure_preserves_successful_response(self):
        self.provider.cleanup_error = RuntimeError(
            "SIMULATED_PRIVATE_CLEANUP_DETAILS"
        )

        response = self.post_query()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "SUCCESS")

        self.assertNotIn(
            "SIMULATED_PRIVATE_CLEANUP_DETAILS",
            response.text,
        )

        self.assert_provider_completed()

    def test_cleanup_failure_preserves_error_response(self):
        self.provider.cleanup_error = RuntimeError(
            "SIMULATED_PRIVATE_CLEANUP_DETAILS"
        )

        with patch(
            "ai_routes.LocalToolExecutor",
            side_effect=RuntimeError(
                "SIMULATED_PRIVATE_EXECUTION_DETAILS"
            ),
        ):
            response = self.post_query()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["detail"]["code"],
            "ASSISTANT_EXECUTION_FAILED",
        )

        self.assertNotIn(
            "SIMULATED_PRIVATE_CLEANUP_DETAILS",
            response.text,
        )

        self.assert_provider_completed(request_count=0)

    # OpenAPI contract verification

    def test_openapi_endpoint_registered(self):
        schema = app.openapi()

        self.assertIn(ENDPOINT, schema["paths"])
        self.assertIn("post", schema["paths"][ENDPOINT])

        self.assert_provider_not_initialized()

    def test_openapi_request_schema(self):
        operation = app.openapi()["paths"][ENDPOINT]["post"]

        request_schema = (
            operation["requestBody"]["content"]
            ["application/json"]["schema"]
        )

        self.assertEqual(
            request_schema["$ref"],
            "#/components/schemas/AssistantRequest",
        )

        self.assert_provider_not_initialized()

    def test_openapi_success_response_schema(self):
        operation = app.openapi()["paths"][ENDPOINT]["post"]

        response_schema = (
            operation["responses"]["200"]["content"]
            ["application/json"]["schema"]
        )

        self.assertEqual(
            response_schema["$ref"],
            "#/components/schemas/AssistantResponse",
        )

        self.assert_provider_not_initialized()

    def test_openapi_error_statuses_documented(self):
        operation = app.openapi()["paths"][ENDPOINT]["post"]

        responses = operation["responses"]

        for status in ("403", "422", "500", "503"):
            with self.subTest(status=status):
                self.assertIn(status, responses)

        self.assert_provider_not_initialized()


if __name__ == "__main__":
    unittest.main()
