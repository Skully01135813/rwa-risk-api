import json
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from ai_intelligence.assistant import (
    FinancialAssistant,
    ExecutionMonitor,
    ExecutionLimitError,
)

from ai_intelligence.models import (
    AssistantRequest,
    MAX_TOTAL_TOOL_CALLS,
    MAX_PROVIDER_ITERATIONS,
)

from ai_intelligence.provider import (
    ProviderResponse,
    ProviderError,
    ToolCall,
)

from ai_intelligence.mock_provider import MockAIProvider

from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from repositories import (
    list_portfolios,
    list_properties,
)

from property_risk_assessment import assess_property_risk
from portfolio_risk_assessment import assess_portfolio_risk

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)


PORTFOLIO = "Australian Property Fund"
PORTFOLIO_ID = "australian-property-fund"
PROPERTY = "22 Hedges Avenue"
PROPERTY_ID = "hedges-avenue-22"


def tool_response(name, arguments=None):

    return ProviderResponse(
        response_type="TOOL_CALLS",
        tool_calls=[
            ToolCall(
                call_id="test-call-001",
                name=name,
                arguments=(
                    {} if arguments is None else arguments
                ),
            )
        ],
    )


def successful_result(name, data):

    return {
        "success": True,
        "tool": name,
        "data": data,
        "error": None,
    }


def failed_result(name):

    return {
        "success": False,
        "tool": name,
        "data": None,
        "error": {
            "code": "API_UNAVAILABLE",
            "message": "Financial API unavailable.",
            "human_review_required": True,
        },
    }


class ExecutionMonitorTests(unittest.TestCase):

    def test_initial_statistics(self):

        monitor = ExecutionMonitor()

        self.assertEqual(
            monitor.statistics().model_dump(),
            {
                "provider_iterations": 0,
                "tool_calls": 0,
                "successful_tool_calls": 0,
                "failed_tool_calls": 0,
            },
        )

    def test_provider_iteration_count(self):

        monitor = ExecutionMonitor()

        monitor.record_provider_iteration()

        self.assertEqual(
            monitor.statistics().provider_iterations,
            1,
        )

    def test_provider_iteration_limit(self):

        monitor = ExecutionMonitor()

        for _ in range(MAX_PROVIDER_ITERATIONS):
            monitor.record_provider_iteration()

        with self.assertRaises(ExecutionLimitError):
            monitor.record_provider_iteration()

        self.assertEqual(
            monitor.provider_iterations,
            MAX_PROVIDER_ITERATIONS,
        )

    def test_execution_without_provider_rejected(self):

        monitor = ExecutionMonitor(
            lambda name, args: successful_result(name, [])
        )

        with self.assertRaises(RuntimeError):
            monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.tool_calls, 0)

    def test_successful_tool_count(self):

        monitor = ExecutionMonitor(
            lambda name, args: successful_result(name, [])
        )

        monitor.record_provider_iteration()

        monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.tool_calls, 1)
        self.assertEqual(monitor.successful_tool_calls, 1)
        self.assertEqual(monitor.failed_tool_calls, 0)

    def test_failed_tool_count(self):

        monitor = ExecutionMonitor(
            lambda name, args: failed_result(name)
        )

        monitor.record_provider_iteration()

        monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.tool_calls, 1)
        self.assertEqual(monitor.successful_tool_calls, 0)
        self.assertEqual(monitor.failed_tool_calls, 1)

    def test_tool_call_limit(self):

        calls = []

        def executor(name, arguments):

            calls.append(name)

            return successful_result(name, [])

        monitor = ExecutionMonitor(executor)

        monitor.record_provider_iteration()

        for _ in range(MAX_TOTAL_TOOL_CALLS):
            monitor.execute("list_portfolios", {})

        with self.assertRaises(ExecutionLimitError):
            monitor.execute("list_portfolios", {})

        self.assertEqual(
            len(calls),
            MAX_TOTAL_TOOL_CALLS,
        )

        self.assertEqual(
            monitor.tool_calls,
            MAX_TOTAL_TOOL_CALLS,
        )

    def test_executor_exception_counted(self):

        def executor(name, arguments):
            raise RuntimeError("Executor failure")

        monitor = ExecutionMonitor(executor)

        monitor.record_provider_iteration()

        with self.assertRaises(RuntimeError):
            monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.tool_calls, 1)
        self.assertEqual(monitor.failed_tool_calls, 1)

    def test_invalid_executor_response(self):

        monitor = ExecutionMonitor(
            lambda name, args: None
        )

        monitor.record_provider_iteration()

        with self.assertRaises(ValueError):
            monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.failed_tool_calls, 1)

    def test_invalid_success_flag(self):

        monitor = ExecutionMonitor(
            lambda name, args: {"success": "true"}
        )

        monitor.record_provider_iteration()

        with self.assertRaises(ValueError):
            monitor.execute("list_portfolios", {})

        self.assertEqual(monitor.failed_tool_calls, 1)


class FinancialAssistantTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        temporary_directory = tempfile.TemporaryDirectory()

        cls.addClassCleanup(
            temporary_directory.cleanup
        )

        cls.db_path = (
            Path(temporary_directory.name) / "assistant.db"
        )

        seed_database(cls.db_path)
        seed_leverage_data(cls.db_path)

    def setUp(self):

        self.calls = []

        self.portfolios = list_portfolios(
            self.db_path
        )

        self.properties = list_properties(
            PORTFOLIO_ID,
            self.db_path,
        )

        with (
            patch(
                "financial_snapshots.get_business_date",
                return_value="2026-12-26",
            ),
            patch(
                "portfolio_financial_snapshots.get_business_date",
                return_value="2026-12-26",
            ),
        ):

            portfolio = assess_portfolio_risk(
                PORTFOLIO_ID,
                self.db_path,
            )

            property_data = assess_property_risk(
                PROPERTY_ID,
                self.db_path,
            )

        self.portfolio_data = (
            PortfolioRiskResponse.model_validate(
                portfolio
            ).model_dump(mode="json")
        )

        self.property_data = (
            PropertyRiskResponse.model_validate(
                property_data
            ).model_dump(mode="json")
        )

    def executor(self, name, arguments):

        self.calls.append(
            (name, dict(arguments))
        )

        if name == "list_portfolios":

            data = self.portfolios

        elif name == "list_properties":

            self.assertEqual(
                arguments["portfolio_id"],
                PORTFOLIO_ID,
            )

            data = self.properties

        elif name == "get_portfolio_risk":

            self.assertEqual(
                arguments["portfolio_id"],
                PORTFOLIO_ID,
            )

            data = self.portfolio_data

        elif name == "get_property_risk":

            self.assertEqual(
                arguments["property_id"],
                PROPERTY_ID,
            )

            data = self.property_data

        else:

            raise AssertionError(
                "Unexpected financial tool: " + name
            )

        return successful_result(
            name,
            json.loads(json.dumps(data)),
        )

    def respond(
        self,
        scripted_response,
        question="How is my portfolio today?",
        portfolio=PORTFOLIO,
        executor=None,
    ):

        self.provider = MockAIProvider(
            [scripted_response]
        )

        assistant = FinancialAssistant(
            self.provider,
            executor=(
                self.executor
                if executor is None
                else executor
            ),
        )

        return assistant.respond(
            AssistantRequest(
                question=question,
                portfolio_reference=portfolio,
            )
        )

    def test_portfolio_success(self):

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assessment_type,
            "PORTFOLIO",
        )

        self.assertEqual(
            response.assessment.total_valuation_cents,
            2500000000,
        )

        self.assertEqual(
            response.assessment.total_debt_cents,
            1350000000,
        )

        self.assertEqual(
            response.assessment.total_equity_cents,
            1150000000,
        )

        self.assertIn("54.00%", response.answer)

    def test_portfolio_call_sequence(self):

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertEqual(
            self.calls,
            [
                ("list_portfolios", {}),
                (
                    "get_portfolio_risk",
                    {"portfolio_id": PORTFOLIO_ID},
                ),
            ],
        )

        self.assertEqual(
            response.statistics.tool_calls,
            2,
        )

        self.assertEqual(
            response.statistics.successful_tool_calls,
            2,
        )

    def test_property_success(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Give me information regarding " + PROPERTY,
        )

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assessment_type,
            "PROPERTY",
        )

        self.assertEqual(
            response.assessment.property_id,
            PROPERTY_ID,
        )

        self.assertIn("68.42%", response.answer)
        self.assertIn("65.00%", response.answer)
        self.assertIn("3.42 percentage points", response.answer)

    def test_property_call_sequence(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Assess " + PROPERTY,
        )

        self.assertEqual(
            self.calls,
            [
                ("list_portfolios", {}),
                (
                    "list_properties",
                    {"portfolio_id": PORTFOLIO_ID},
                ),
                (
                    "get_property_risk",
                    {"property_id": PROPERTY_ID},
                ),
            ],
        )

        self.assertEqual(
            response.statistics.tool_calls,
            3,
        )

    def test_human_review_preserved(self):

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertTrue(
            response.human_review_required
        )

        self.assertIn(
            "Human review is required.",
            response.answer,
        )

    def test_simulated_data_disclosure(self):

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertIn(
            "simulated financial records",
            response.answer,
        )

        self.assertIn(
            "2026-12-25",
            response.answer,
        )

    def test_property_provenance(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Assess " + PROPERTY,
        )

        self.assertIn(
            "Simulated Property Valuation",
            response.answer,
        )

        self.assertIn(
            "Simulated Debt Statement",
            response.answer,
        )

        self.assertIn(
            "Simulated Lending Policy",
            response.answer,
        )

    def test_unknown_property(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": "99 Unknown Street"},
            ),
            question="Assess 99 Unknown Street",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            response.statistics.tool_calls,
            2,
        )

    def test_unknown_portfolio(self):

        response = self.respond(
            tool_response("assess_portfolio"),
            portfolio="Unknown Portfolio",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertEqual(
            response.statistics.tool_calls,
            1,
        )

        self.assertIsNone(response.assessment)

    def test_invented_property_reference(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            )
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertEqual(self.calls, [])
        self.assertIsNone(response.assessment)

    def test_missing_portfolio_context(self):

        response = self.respond(
            tool_response("assess_portfolio"),
            portfolio=None,
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertEqual(self.provider.call_count, 0)
        self.assertEqual(self.calls, [])

    def test_unsupported_operation(self):

        response = self.respond(
            tool_response(
                "transfer_funds",
                {"amount": 100000},
            )
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])
        self.assertTrue(response.human_review_required)

    def test_portfolio_scope_override(self):

        response = self.respond(
            tool_response(
                "assess_portfolio",
                {"portfolio_id": "another-portfolio"},
            )
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_property_scope_override(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {
                    "property_reference": PROPERTY,
                    "portfolio_id": "another-portfolio",
                },
            ),
            question="Assess " + PROPERTY,
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_unverified_provider_answer_discarded(self):

        response = self.respond(
            ProviderResponse(
                response_type="FINAL_ANSWER",
                content="Your portfolio is worth AUD 999 million.",
            )
        )

        self.assertEqual(
            response.status,
            "NO_FINANCIAL_DATA",
        )

        self.assertNotIn("999 million", response.answer)
        self.assertIsNone(response.assessment)
        self.assertEqual(self.calls, [])

    def test_provider_clarification(self):

        response = self.respond(
            ProviderResponse(
                response_type="CLARIFICATION",
                content="Which property?",
            )
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertTrue(
            response.clarification_required
        )

        self.assertEqual(self.calls, [])

    def test_abbreviated_property_address(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": "22 Hedges Ave."},
            ),
            question="Assess 22 Hedges Ave.",
        )

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assessment.property_id,
            PROPERTY_ID,
        )

    def test_partial_property_requires_confirmation(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": "Hedges Avenue"},
            ),
            question="Assess Hedges Avenue",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

    def test_missing_property_argument(self):

        response = self.respond(
            tool_response("assess_property")
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_invalid_property_argument_type(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": 22},
            )
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_multiple_assessment_operations_rejected(self):

        response = self.respond(
            ProviderResponse(
                response_type="TOOL_CALLS",
                tool_calls=[
                    ToolCall(
                        call_id="call-001",
                        name="assess_portfolio",
                        arguments={},
                    ),
                    ToolCall(
                        call_id="call-002",
                        name="assess_portfolio",
                        arguments={},
                    ),
                ],
            )
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_provider_failure(self):

        response = self.respond(
            ProviderError(
                "PROVIDER_UNAVAILABLE",
                "Provider unavailable.",
                retryable=True,
            )
        )

        self.assertEqual(
            response.status,
            "PROVIDER_ERROR",
        )

        self.assertTrue(response.error.retryable)
        self.assertTrue(response.human_review_required)
        self.assertEqual(self.calls, [])

    def test_financial_api_failure(self):

        response = self.respond(
            tool_response("assess_portfolio"),
            executor=lambda name, args: failed_result(name),
        )

        self.assertEqual(response.status, "TOOL_ERROR")
        self.assertIsNone(response.assessment)
        self.assertTrue(response.human_review_required)

        self.assertEqual(
            response.statistics.tool_calls,
            1,
        )

        self.assertEqual(
            response.statistics.failed_tool_calls,
            1,
        )

        self.assertEqual(
            response.statistics.successful_tool_calls,
            0,
        )

    def test_executor_exception(self):

        def failing_executor(name, arguments):
            raise RuntimeError("Unexpected failure")

        response = self.respond(
            tool_response("assess_portfolio"),
            executor=failing_executor,
        )

        self.assertEqual(response.status, "TOOL_ERROR")
        self.assertIsNone(response.assessment)

        self.assertEqual(
            response.statistics.failed_tool_calls,
            1,
        )

    def test_corrupted_financial_assessment(self):

        self.portfolio_data[
            "total_valuation_cents"
        ] = 999999999999

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertIsNone(response.assessment)
        self.assertTrue(response.human_review_required)

    def test_portfolio_identity_mismatch(self):

        self.portfolio_data[
            "portfolio_id"
        ] = "another-portfolio"

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertEqual(response.status, "TOOL_ERROR")
        self.assertIsNone(response.assessment)

    def test_property_identity_mismatch(self):

        self.property_data[
            "property_id"
        ] = "another-property"

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Assess " + PROPERTY,
        )

        self.assertEqual(response.status, "TOOL_ERROR")
        self.assertIsNone(response.assessment)

    def test_invalid_assistant_request(self):

        assistant = FinancialAssistant(
            MockAIProvider([]),
            executor=self.executor,
        )

        response = assistant.respond(
            {"question": ""}
        )

        self.assertEqual(
            response.status,
            "VALIDATION_ERROR",
        )

        self.assertEqual(self.calls, [])

    def test_answer_length_limit(self):

        with patch(
            "ai_intelligence.assistant.MAX_ANSWER_LENGTH",
            10,
        ):

            response = self.respond(
                tool_response("assess_portfolio")
            )

        self.assertEqual(
            response.status,
            "LIMIT_EXCEEDED",
        )

        self.assertIsNone(response.assessment)

    def test_financial_execution_limit(self):

        with patch(
            "ai_intelligence.assistant.MAX_TOTAL_TOOL_CALLS",
            1,
        ):

            response = self.respond(
                tool_response("assess_portfolio")
            )

        self.assertEqual(
            response.status,
            "LIMIT_EXCEEDED",
        )

        self.assertEqual(
            response.statistics.tool_calls,
            1,
        )

        self.assertIsNone(response.assessment)

    def test_provider_receives_only_intent_tools(self):

        self.respond(
            tool_response("assess_portfolio")
        )

        request = self.provider.requests[0]

        names = [
            tool["name"]
            for tool in request["tools"]
        ]

        self.assertEqual(
            names,
            ["assess_portfolio", "assess_property"],
        )

    def test_provider_not_sent_financial_assessment(self):

        self.respond(
            tool_response("assess_portfolio")
        )

        requests = json.dumps(
            self.provider.requests
        )

        self.assertNotIn("2500000000", requests)
        self.assertNotIn("1350000000", requests)
        self.assertNotIn("total_valuation_cents", requests)

        self.assertEqual(
            self.provider.call_count,
            1,
        )


    def test_partial_property_blocks_financial_retrieval(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": "Hedges Avenue"},
            ),
            question="Assess Hedges Avenue",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            self.calls,
            [
                ("list_portfolios", {}),
                (
                    "list_properties",
                    {"portfolio_id": PORTFOLIO_ID},
                ),
            ],
        )

        self.assertEqual(
            response.statistics.tool_calls,
            2,
        )

    def test_partial_portfolio_blocks_financial_retrieval(self):

        response = self.respond(
            tool_response("assess_portfolio"),
            portfolio="Australian Property",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            self.calls,
            [("list_portfolios", {})],
        )

    def test_partial_portfolio_blocks_property_discovery(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Assess " + PROPERTY,
            portfolio="Australian Property",
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            self.calls,
            [("list_portfolios", {})],
        )

    def test_exact_portfolio_identifier_permitted(self):

        response = self.respond(
            tool_response("assess_portfolio"),
            portfolio=PORTFOLIO_ID,
        )

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assessment.portfolio_id,
            PORTFOLIO_ID,
        )

        self.assertEqual(
            response.statistics.tool_calls,
            2,
        )

    def test_exact_property_identifier_permitted(self):

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY_ID},
            ),
            question="Assess " + PROPERTY_ID,
        )

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assessment.property_id,
            PROPERTY_ID,
        )

        self.assertEqual(
            response.statistics.tool_calls,
            3,
        )

    def test_ambiguous_property_blocks_financial_retrieval(self):

        duplicate = dict(
            next(
                item for item in self.properties
                if item["id"] == PROPERTY_ID
            )
        )

        duplicate["id"] = "another-hedges-property"

        self.properties.append(duplicate)

        response = self.respond(
            tool_response(
                "assess_property",
                {"property_reference": PROPERTY},
            ),
            question="Assess " + PROPERTY,
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            [name for name, args in self.calls],
            ["list_portfolios", "list_properties"],
        )

    def test_ambiguous_portfolio_blocks_financial_retrieval(self):

        duplicate = dict(
            next(
                item for item in self.portfolios
                if item["id"] == PORTFOLIO_ID
            )
        )

        duplicate["id"] = "another-property-fund"

        self.portfolios.append(duplicate)

        response = self.respond(
            tool_response("assess_portfolio")
        )

        self.assertEqual(
            response.status,
            "CLARIFICATION_REQUIRED",
        )

        self.assertIsNone(response.assessment)

        self.assertEqual(
            self.calls,
            [("list_portfolios", {})],
        )

    def test_exact_match_safeguard_rejects_unknown_match_method(self):

        from ai_intelligence.asset_service import (
            require_exact_resolution,
        )

        resolution = {
            "status": "RESOLVED",
            "asset_id": PROPERTY_ID,
            "asset": {"id": PROPERTY_ID},
            "match_method": "UNRECOGNISED_METHOD",
            "clarification_required": False,
            "human_review_required": False,
        }

        result = require_exact_resolution(resolution)

        self.assertEqual(
            result["status"],
            "CONFIRMATION_REQUIRED",
        )

        self.assertTrue(
            result["clarification_required"]
        )

        self.assertIsNone(result["asset_id"])
        self.assertIsNone(result["asset"])

        self.assertEqual(
            resolution["status"],
            "RESOLVED",
        )


if __name__ == "__main__":
    unittest.main()