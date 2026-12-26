"""Safety tests for structured conversational response contracts."""

import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)

from portfolio_risk_assessment import assess_portfolio_risk
from property_risk_assessment import assess_property_risk

from ai_intelligence.models import (
    AssistantRequest,
    AssistantResponse,
    AssistantError,
    ExecutionStatistics,
    MAX_QUESTION_LENGTH,
    MAX_ANSWER_LENGTH,
    MAX_PROVIDER_ITERATIONS,
    MAX_TOTAL_TOOL_CALLS,
)

from ai_intelligence.response_builder import build_financial_answer


class AssistantModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        temporary_directory = TemporaryDirectory()

        cls.addClassCleanup(
            temporary_directory.cleanup
        )

        cls.db_path = (
            Path(temporary_directory.name) / "test_assets.db"
        )

        seed_database(cls.db_path)
        seed_leverage_data(cls.db_path)

        cls.portfolio = PortfolioRiskResponse.model_validate(
            assess_portfolio_risk(
                "australian-property-fund",
                cls.db_path,
            )
        )

        cls.property = PropertyRiskResponse.model_validate(
            assess_property_risk(
                "hedges-avenue-22",
                cls.db_path,
            )
        )

    def make_statistics(self):

        return ExecutionStatistics(
            provider_iterations=1,
            tool_calls=1,
            successful_tool_calls=1,
        )

    def make_success(self, **overrides):

        values = {
            "status": "SUCCESS",
            "answer": build_financial_answer(self.portfolio),
            "assessment_type": "PORTFOLIO",
            "assessment": self.portfolio,
            "human_review_required": True,
            "statistics": self.make_statistics(),
        }

        values.update(overrides)

        return AssistantResponse(**values)

    def make_error(self):

        return AssistantError(
            code="TEST_FAILURE",
            message="Controlled test failure.",
        )

    def test_valid_request(self):

        request = AssistantRequest(
            question="How is my portfolio today?",
            portfolio_reference="Australian Property Fund",
        )

        self.assertEqual(
            request.portfolio_reference,
            "Australian Property Fund",
        )

    def test_optional_portfolio_context(self):

        request = AssistantRequest(
            question="How is my portfolio today?"
        )

        self.assertIsNone(request.portfolio_reference)

    def test_empty_question_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(question="")

    def test_blank_question_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(question="   ")

    def test_oversized_question_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(
                question="x" * (MAX_QUESTION_LENGTH + 1)
            )

    def test_question_length_boundary(self):

        request = AssistantRequest(
            question="x" * MAX_QUESTION_LENGTH
        )

        self.assertEqual(
            len(request.question),
            MAX_QUESTION_LENGTH,
        )

    def test_invalid_question_type_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(question=123)

    def test_blank_portfolio_reference_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(
                question="Portfolio briefing",
                portfolio_reference="   ",
            )

    def test_oversized_portfolio_reference_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(
                question="Portfolio briefing",
                portfolio_reference="x" * 257,
            )

    def test_extra_request_fields_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantRequest(
                question="Portfolio briefing",
                unauthorized_field=True,
            )

    def test_default_execution_statistics(self):

        statistics = ExecutionStatistics()

        self.assertEqual(statistics.provider_iterations, 0)
        self.assertEqual(statistics.tool_calls, 0)
        self.assertEqual(statistics.successful_tool_calls, 0)
        self.assertEqual(statistics.failed_tool_calls, 0)

    def test_valid_execution_statistics(self):

        statistics = ExecutionStatistics(
            provider_iterations=2,
            tool_calls=3,
            successful_tool_calls=2,
            failed_tool_calls=1,
        )

        self.assertEqual(statistics.tool_calls, 3)

    def test_negative_execution_count_rejected(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(provider_iterations=-1)

    def test_provider_iteration_limit(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(
                provider_iterations=MAX_PROVIDER_ITERATIONS + 1
            )

    def test_tool_call_limit(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(
                provider_iterations=1,
                tool_calls=MAX_TOTAL_TOOL_CALLS + 1,
                successful_tool_calls=MAX_TOTAL_TOOL_CALLS + 1,
            )

    def test_execution_limit_boundaries(self):

        statistics = ExecutionStatistics(
            provider_iterations=MAX_PROVIDER_ITERATIONS,
            tool_calls=MAX_TOTAL_TOOL_CALLS,
            successful_tool_calls=MAX_TOTAL_TOOL_CALLS,
        )

        self.assertEqual(
            statistics.tool_calls,
            MAX_TOTAL_TOOL_CALLS,
        )

    def test_inconsistent_tool_counts_rejected(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(
                provider_iterations=1,
                tool_calls=3,
                successful_tool_calls=1,
                failed_tool_calls=1,
            )

    def test_tools_without_provider_iteration_rejected(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(
                tool_calls=1,
                successful_tool_calls=1,
            )

    def test_boolean_execution_count_rejected(self):

        with self.assertRaises(ValidationError):

            ExecutionStatistics(provider_iterations=True)

    def test_valid_assistant_error(self):

        error = self.make_error()

        self.assertEqual(error.code, "TEST_FAILURE")
        self.assertFalse(error.retryable)

    def test_blank_error_code_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantError(
                code="   ",
                message="Controlled failure.",
            )

    def test_blank_error_message_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantError(
                code="TEST_FAILURE",
                message="   ",
            )

    def test_valid_portfolio_success(self):

        response = self.make_success()

        self.assertEqual(response.status, "SUCCESS")
        self.assertEqual(response.assessment_type, "PORTFOLIO")

        self.assertEqual(
            response.assessment.total_valuation_cents,
            2500000000,
        )

    def test_valid_property_success(self):

        response = self.make_success(
            assessment_type="PROPERTY",
            assessment=self.property,
            answer=build_financial_answer(self.property),
        )

        self.assertEqual(
            response.assessment.property_id,
            "hedges-avenue-22",
        )

        self.assertTrue(response.human_review_required)

    def test_success_without_assessment_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(assessment=None)

    def test_incorrect_assessment_type_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(assessment_type="PROPERTY")

    def test_success_without_tool_retrieval_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(
                statistics=ExecutionStatistics()
            )

    def test_success_with_failed_tool_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(
                statistics=ExecutionStatistics(
                    provider_iterations=1,
                    tool_calls=2,
                    successful_tool_calls=1,
                    failed_tool_calls=1,
                )
            )

    def test_success_with_error_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(error=self.make_error())

    def test_human_review_cannot_be_suppressed(self):

        with self.assertRaises(ValidationError):

            self.make_success(human_review_required=False)

    def test_valid_clarification_response(self):

        response = AssistantResponse(
            status="CLARIFICATION_REQUIRED",
            answer="Which portfolio do you mean?",
            clarification_required=True,
        )

        self.assertTrue(response.clarification_required)
        self.assertIsNone(response.assessment)

    def test_missing_clarification_flag_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="CLARIFICATION_REQUIRED",
                answer="Which portfolio do you mean?",
            )

    def test_unexpected_clarification_flag_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(clarification_required=True)

    def test_clarification_with_assessment_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="CLARIFICATION_REQUIRED",
                answer="Which portfolio do you mean?",
                clarification_required=True,
                assessment=self.portfolio,
                assessment_type="PORTFOLIO",
            )

    def test_valid_no_financial_data_response(self):

        response = AssistantResponse(
            status="NO_FINANCIAL_DATA",
            answer="No validated financial assessment is available.",
        )

        self.assertIsNone(response.assessment)
        self.assertIsNone(response.error)

    def test_valid_controlled_failure_statuses(self):

        for status in (
            "PROVIDER_ERROR",
            "TOOL_ERROR",
            "VALIDATION_ERROR",
            "LIMIT_EXCEEDED",
        ):

            with self.subTest(status=status):

                response = AssistantResponse(
                    status=status,
                    answer="Unable to complete the request.",
                    error=self.make_error(),
                    human_review_required=True,
                )

                self.assertEqual(response.status, status)
                self.assertIsNone(response.assessment)

    def test_failure_without_error_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="TOOL_ERROR",
                answer="Financial retrieval failed.",
                human_review_required=True,
            )

    def test_failure_without_human_review_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="PROVIDER_ERROR",
                answer="Provider unavailable.",
                error=self.make_error(),
            )

    def test_failure_with_assessment_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="TOOL_ERROR",
                answer="Financial retrieval failed.",
                error=self.make_error(),
                human_review_required=True,
                assessment=self.portfolio,
                assessment_type="PORTFOLIO",
            )

    def test_blank_answer_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(answer="   ")

    def test_oversized_answer_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_success(
                answer="x" * (MAX_ANSWER_LENGTH + 1)
            )

    def test_unknown_response_status_rejected(self):

        with self.assertRaises(ValidationError):

            AssistantResponse(
                status="UNKNOWN",
                answer="Unknown response.",
            )


if __name__ == "__main__":
    unittest.main()
