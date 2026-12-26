"""Financial safety integration tests for voice intelligence."""

import tempfile
import unittest

from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from portfolio_risk_assessment import assess_portfolio_risk
from property_risk_assessment import assess_property_risk

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)

from ai_intelligence.models import AssistantResponse

from voice_intelligence.models import (
    TranscriptionResponse,
    SpeechResponse,
    VoiceQueryResponse,
    VoiceError,
)


PORTFOLIO_ID = "australian-property-fund"
PROPERTY_ID = "hedges-avenue-22"
ASSESSMENT_DATE = "2026-12-26"


class TestVoiceFinancialIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.temp_directory = tempfile.TemporaryDirectory()

        cls.addClassCleanup(
            cls.temp_directory.cleanup
        )

        cls.db_path = (
            Path(cls.temp_directory.name)
            / "voice_financial_tests.db"
        )

        seed_database(cls.db_path)
        seed_leverage_data(cls.db_path)

        with patch(
            "portfolio_financial_snapshots.get_business_date",
            return_value=ASSESSMENT_DATE,
        ):
            cls.portfolio_data = assess_portfolio_risk(
                PORTFOLIO_ID,
                cls.db_path,
            )

        with patch(
            "financial_snapshots.get_business_date",
            return_value=ASSESSMENT_DATE,
        ):
            cls.property_data = assess_property_risk(
                PROPERTY_ID,
                cls.db_path,
            )

    def make_portfolio_assistant_response(self):
        assessment = PortfolioRiskResponse.model_validate(
            self.portfolio_data
        )

        return AssistantResponse(
            status="SUCCESS",
            answer=(
                "The simulated Australian Property Fund "
                "has a valuation of 25 million Australian "
                "dollars, debt of 13.5 million, and equity "
                "of 11.5 million. Aggregate loan-to-value "
                "is 54 percent. One property has breached "
                "its lending threshold. Human review is "
                "required. Records are dated December 25, "
                "2026, and are not verified live data."
            ),
            assessment_type="PORTFOLIO",
            assessment=assessment,
            clarification_required=False,
            human_review_required=True,
            error=None,
            statistics={
                "provider_iterations": 1,
                "tool_calls": 2,
                "successful_tool_calls": 2,
                "failed_tool_calls": 0,
            },
        )

    def make_property_assistant_response(self):
        assessment = PropertyRiskResponse.model_validate(
            self.property_data
        )

        return AssistantResponse(
            status="SUCCESS",
            answer=(
                "The simulated valuation of 22 Hedges "
                "Avenue is 9.5 million Australian dollars. "
                "Debt is 6.5 million and equity is "
                "3 million. Loan-to-value is 68.42 percent, "
                "above the 65 percent threshold by "
                "3.42 percentage points. Human review is "
                "required. Records are dated December 25, "
                "2026, and are not verified live data."
            ),
            assessment_type="PROPERTY",
            assessment=assessment,
            clarification_required=False,
            human_review_required=True,
            error=None,
            statistics={
                "provider_iterations": 1,
                "tool_calls": 3,
                "successful_tool_calls": 3,
                "failed_tool_calls": 0,
            },
        )

    def make_portfolio_voice_response(self):
        assistant = (
            self.make_portfolio_assistant_response()
        )

        return VoiceQueryResponse(
            status="SUCCESS",
            transcription=TranscriptionResponse(
                text="How is my portfolio today?"
            ),
            assistant_response=assistant,
            speech_text=assistant.answer,
            speech=SpeechResponse(
                audio_bytes=b"simulated-portfolio-speech",
                audio_format="wav",
            ),
            clarification_required=False,
            human_review_required=True,
        )

    def make_property_voice_response(self):
        assistant = (
            self.make_property_assistant_response()
        )

        return VoiceQueryResponse(
            status="SUCCESS",
            transcription=TranscriptionResponse(
                text=(
                    "Give me information regarding "
                    "22 Hedges Avenue"
                )
            ),
            assistant_response=assistant,
            speech_text=assistant.answer,
            speech=SpeechResponse(
                audio_bytes=b"simulated-property-speech",
                audio_format="wav",
            ),
            clarification_required=False,
            human_review_required=True,
        )

    # -----------------------------------------------------
    # Successful portfolio voice response
    # -----------------------------------------------------

    def test_successful_portfolio_voice_response(self):
        response = self.make_portfolio_voice_response()

        self.assertEqual(response.status, "SUCCESS")
        self.assertEqual(
            response.assistant_response.assessment_type,
            "PORTFOLIO",
        )

        self.assertIsNotNone(response.speech)
        self.assertIsNone(response.error)

    def test_portfolio_identity_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.portfolio_id,
            PORTFOLIO_ID,
        )

        self.assertEqual(
            assessment.portfolio_name,
            "Australian Property Fund",
        )

        self.assertEqual(assessment.currency, "AUD")

    def test_portfolio_valuation_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.total_valuation_cents,
            2_500_000_000,
        )

    def test_portfolio_debt_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.total_debt_cents,
            1_350_000_000,
        )

    def test_portfolio_equity_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.total_equity_cents,
            1_150_000_000,
        )

    def test_portfolio_ltv_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.aggregate_ltv_percentage,
            Decimal("54.00"),
        )

    def test_portfolio_breach_count_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.threshold_breach_count,
            1,
        )

        self.assertIn(
            PROPERTY_ID,
            assessment.properties_with_threshold_breaches,
        )

    def test_portfolio_human_review_preserved(self):
        response = self.make_portfolio_voice_response()

        self.assertTrue(response.human_review_required)

        self.assertTrue(
            response.assistant_response.human_review_required
        )

        self.assertTrue(
            response.assistant_response.assessment
            .human_review_required
        )

    def test_portfolio_completeness_preserved(self):
        response = self.make_portfolio_voice_response()
        assessment = response.assistant_response.assessment

        self.assertTrue(
            assessment.financial_data_complete
        )

        self.assertTrue(
            assessment.risk_assessment_complete
        )

        self.assertEqual(assessment.property_count, 3)

    # -----------------------------------------------------
    # Successful property voice response
    # -----------------------------------------------------

    def test_successful_property_voice_response(self):
        response = self.make_property_voice_response()

        self.assertEqual(response.status, "SUCCESS")

        self.assertEqual(
            response.assistant_response.assessment_type,
            "PROPERTY",
        )

        self.assertIsNotNone(response.speech)
        self.assertIsNone(response.error)

    def test_property_identity_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.property_id,
            PROPERTY_ID,
        )

        self.assertEqual(
            assessment.property_name,
            "22 Hedges Avenue",
        )

        self.assertEqual(assessment.currency, "AUD")

    def test_property_valuation_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.valuation_cents,
            950_000_000,
        )

    def test_property_debt_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.debt_cents,
            650_000_000,
        )

    def test_property_equity_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.equity_cents,
            300_000_000,
        )

    def test_property_ltv_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.ltv_percentage,
            Decimal("68.42"),
        )

    def test_property_threshold_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.ltv_threshold_bps,
            6500,
        )

        self.assertEqual(
            assessment.ltv_threshold_percentage,
            Decimal("65.00"),
        )

    def test_property_threshold_deviation_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            assessment.threshold_deviation_percentage_points,
            Decimal("3.42"),
        )

    def test_property_breach_status_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertTrue(assessment.threshold_breached)

        self.assertEqual(
            assessment.assessment_status,
            "THRESHOLD_BREACHED",
        )

    # -----------------------------------------------------
    # Financial provenance
    # -----------------------------------------------------

    def test_valuation_provenance_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        valuation = assessment.provenance.valuation

        self.assertEqual(
            valuation.source,
            "Simulated Property Valuation",
        )

        self.assertEqual(
            valuation.valuation_date,
            "2026-12-25",
        )

    def test_debt_provenance_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        debt = assessment.provenance.debt

        self.assertEqual(
            debt.source,
            "Simulated Debt Statement",
        )

        self.assertEqual(
            debt.balance_date,
            "2026-12-25",
        )

    def test_threshold_provenance_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        threshold = assessment.provenance.risk_threshold

        self.assertEqual(
            threshold.source,
            "Simulated Lending Policy",
        )

        self.assertEqual(
            threshold.effective_date,
            "2026-12-25",
        )

    def test_assessment_date_preserved(self):
        response = self.make_property_voice_response()
        assessment = response.assistant_response.assessment

        self.assertEqual(
            str(assessment.assessment_date),
            ASSESSMENT_DATE,
        )

    def test_nested_portfolio_property_matches(self):
        portfolio_response = (
            self.make_portfolio_voice_response()
        )

        property_response = (
            self.make_property_voice_response()
        )

        portfolio = (
            portfolio_response.assistant_response.assessment
        )

        standalone = (
            property_response.assistant_response.assessment
        )

        nested = next(
            item
            for item in portfolio.property_assessments
            if item.property_id == PROPERTY_ID
        )

        self.assertEqual(
            nested.model_dump(),
            standalone.model_dump(),
        )

    # -----------------------------------------------------
    # Financial safety enforcement
    # -----------------------------------------------------

    def test_portfolio_review_cannot_be_suppressed(self):
        response = self.make_portfolio_voice_response()

        data = response.model_dump()
        data["human_review_required"] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Financial human review cannot be suppressed",
        ):
            VoiceQueryResponse.model_validate(data)

    def test_property_review_cannot_be_suppressed(self):
        response = self.make_property_voice_response()

        data = response.model_dump()
        data["human_review_required"] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Financial human review cannot be suppressed",
        ):
            VoiceQueryResponse.model_validate(data)

    def test_success_without_generated_audio_rejected(self):
        response = self.make_property_voice_response()

        data = response.model_dump()
        data["speech"] = None

        with self.assertRaises(ValidationError):
            VoiceQueryResponse.model_validate(data)

    def test_success_without_speech_text_rejected(self):
        response = self.make_property_voice_response()

        data = response.model_dump()
        data["speech_text"] = None

        with self.assertRaises(ValidationError):
            VoiceQueryResponse.model_validate(data)

    def test_success_with_error_rejected(self):
        response = self.make_property_voice_response()

        data = response.model_dump()

        data["error"] = {
            "code": "SPEECH_ERROR",
            "message": "Speech generation failed.",
            "retryable": True,
        }

        with self.assertRaises(ValidationError):
            VoiceQueryResponse.model_validate(data)

    def test_property_assessment_preserved_in_full(self):
        response = self.make_property_voice_response()

        original = self.make_property_assistant_response()

        self.assertEqual(
            response.assistant_response.assessment.model_dump(),
            original.assessment.model_dump(),
        )

    def test_portfolio_assessment_preserved_in_full(self):
        response = self.make_portfolio_voice_response()

        original = self.make_portfolio_assistant_response()

        self.assertEqual(
            response.assistant_response.assessment.model_dump(),
            original.assessment.model_dump(),
        )

    # -----------------------------------------------------
    # Speech failure resilience
    # -----------------------------------------------------

    def test_speech_failure_preserves_property_assessment(self):
        assistant = self.make_property_assistant_response()

        response = VoiceQueryResponse(
            status="SPEECH_ERROR",
            transcription=TranscriptionResponse(
                text="Give me information regarding 22 Hedges Avenue"
            ),
            assistant_response=assistant,
            speech_text=assistant.answer,
            human_review_required=True,
            error=VoiceError(
                code="SPEECH_PROVIDER_ERROR",
                message="Speech generation failed.",
                retryable=True,
            ),
        )

        self.assertEqual(
            response.status,
            "SPEECH_ERROR",
        )

        self.assertIsNone(response.speech)

        self.assertEqual(
            response.assistant_response.assessment.model_dump(),
            assistant.assessment.model_dump(),
        )

        self.assertTrue(
            response.assistant_response.assessment
            .threshold_breached
        )

    def test_speech_failure_preserves_portfolio_assessment(self):
        assistant = self.make_portfolio_assistant_response()

        response = VoiceQueryResponse(
            status="SPEECH_ERROR",
            transcription=TranscriptionResponse(
                text="How is my portfolio today?"
            ),
            assistant_response=assistant,
            speech_text=assistant.answer,
            human_review_required=True,
            error=VoiceError(
                code="SPEECH_PROVIDER_ERROR",
                message="Speech generation failed.",
                retryable=True,
            ),
        )

        self.assertIsNone(response.speech)

        self.assertEqual(
            response.assistant_response.assessment.model_dump(),
            assistant.assessment.model_dump(),
        )

        self.assertTrue(response.human_review_required)

    def test_speech_failure_cannot_suppress_review(self):
        assistant = self.make_property_assistant_response()

        with self.assertRaises(ValidationError):
            VoiceQueryResponse(
                status="SPEECH_ERROR",
                transcription=TranscriptionResponse(
                    text="Give me information regarding 22 Hedges Avenue"
                ),
                assistant_response=assistant,
                speech_text=assistant.answer,
                human_review_required=False,
                error=VoiceError(
                    code="SPEECH_PROVIDER_ERROR",
                    message="Speech generation failed.",
                ),
            )


if __name__ == "__main__":
    unittest.main()