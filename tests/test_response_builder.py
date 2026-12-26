"""Regression tests for deterministic financial briefings."""

import unittest

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
from unittest.mock import patch

from pydantic import ValidationError

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)

from portfolio_risk_assessment import assess_portfolio_risk
from property_risk_assessment import assess_property_risk

from ai_intelligence.response_builder import (
    format_money,
    format_percentage,
    build_financial_answer,
    build_portfolio_answer,
    build_property_answer,
    build_property_warning,
    build_source_disclosure,
)


class ResponseBuilderTests(unittest.TestCase):

    def setUp(self):

        directory = TemporaryDirectory()

        self.addCleanup(directory.cleanup)

        self.db_path = (
            Path(directory.name) / "test_assets.db"
        )

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        for module in (
            "financial_snapshots",
            "portfolio_financial_snapshots",
        ):

            patcher = patch(
                module + ".get_business_date",
                return_value="2026-12-26",
            )

            patcher.start()
            self.addCleanup(patcher.stop)

    def get_portfolio(self):

        return PortfolioRiskResponse.model_validate(
            assess_portfolio_risk(
                "australian-property-fund",
                self.db_path,
            )
        )

    def get_property(self, property_id="hedges-avenue-22"):

        return PropertyRiskResponse.model_validate(
            assess_property_risk(
                property_id,
                self.db_path,
            )
        )

    def update_database(self, statement, parameters=()):

        with closing(get_connection(self.db_path)) as connection:

            with connection:

                connection.execute(
                    statement,
                    parameters,
                )

    def test_positive_money_formatting(self):

        self.assertEqual(
            format_money(2500000000, "AUD"),
            "AUD 25,000,000.00",
        )

    def test_negative_money_formatting(self):

        self.assertEqual(
            format_money(-500025, "AUD"),
            "-AUD 5,000.25",
        )

    def test_zero_money_formatting(self):

        self.assertEqual(
            format_money(0, "AUD"),
            "AUD 0.00",
        )

    def test_missing_money_formatting(self):

        self.assertEqual(
            format_money(None, "AUD"),
            "unavailable",
        )

    def test_single_cent_formatting(self):

        self.assertEqual(
            format_money(1, "AUD"),
            "AUD 0.01",
        )

    def test_large_integer_money_precision(self):

        self.assertEqual(
            format_money(9007199254740993, "AUD"),
            "AUD 90,071,992,547,409.93",
        )

    def test_percentage_formatting(self):

        self.assertEqual(
            format_percentage(Decimal("68.42")),
            "68.42%",
        )

    def test_zero_percentage_formatting(self):

        self.assertEqual(
            format_percentage(Decimal("0")),
            "0.00%",
        )

    def test_missing_percentage_formatting(self):

        self.assertEqual(
            format_percentage(None),
            "unavailable",
        )

    def test_portfolio_identity(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Portfolio assessment: Australian Property Fund.",
            answer,
        )

    def test_portfolio_valuation(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Total recorded valuation: AUD 25,000,000.00.",
            answer,
        )

    def test_portfolio_debt(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Total recorded debt: AUD 13,500,000.00.",
            answer,
        )

    def test_portfolio_equity(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Total recorded equity: AUD 11,500,000.00.",
            answer,
        )

    def test_portfolio_aggregate_ltv(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Aggregate loan-to-value ratio: 54.00%.",
            answer,
        )

    def test_portfolio_breach_count(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Recorded property threshold breaches: 1.",
            answer,
        )

    def test_portfolio_identifies_breached_property(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "22 Hedges Avenue has a recorded LTV of 68.42%",
            answer,
        )

        self.assertIn(
            "3.42 percentage points",
            answer,
        )

    def test_portfolio_human_review_warning(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Human review is required.",
            answer,
        )

    def test_portfolio_simulated_data_disclosure(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "This assessment includes simulated financial records.",
            answer,
        )

    def test_property_identity(self):

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "Property assessment: 22 Hedges Avenue.",
            answer,
        )

    def test_property_financial_values(self):

        answer = build_property_answer(
            self.get_property()
        )

        for expected in (
            "Recorded valuation: AUD 9,500,000.00.",
            "Recorded debt: AUD 6,500,000.00.",
            "Recorded equity: AUD 3,000,000.00.",
        ):

            with self.subTest(expected=expected):

                self.assertIn(expected, answer)

    def test_property_ltv_and_threshold(self):

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "Loan-to-value ratio: 68.42%.",
            answer,
        )

        self.assertIn(
            "Recorded LTV threshold: 65.00%.",
            answer,
        )

    def test_property_breach_warning(self):

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "exceeding its threshold of 65.00%",
            answer,
        )

        self.assertIn(
            "Human review is required.",
            answer,
        )

    def test_property_without_breach(self):

        answer = build_property_answer(
            self.get_property(
                "harbour-commercial-centre"
            )
        )

        self.assertIn(
            "has not exceeded its recorded LTV threshold.",
            answer,
        )

        self.assertIn(
            "No human review requirement was identified",
            answer,
        )

        self.assertNotIn(
            "Human review is required.",
            answer,
        )

    def test_property_source_provenance(self):

        answer = build_property_answer(
            self.get_property()
        )

        for expected in (
            "Valuation source: Simulated Property Valuation.",
            "Debt source: Simulated Debt Statement.",
            "Threshold source: Simulated Lending Policy.",
        ):

            with self.subTest(expected=expected):

                self.assertIn(expected, answer)

    def test_property_simulated_data_disclosure(self):

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "This assessment includes simulated financial records.",
            answer,
        )

    def test_assessment_and_record_dates_are_distinct(self):

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "Assessment date: 2026-12-26.",
            answer,
        )

        self.assertIn(
            "Underlying financial record dates: 2026-12-25.",
            answer,
        )

    def test_data_freshness_disclaimer(self):

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "does not establish the freshness or authenticity",
            answer,
        )

        self.assertIn(
            "does not independently verify current market values.",
            answer,
        )

    def test_missing_property_debt(self):

        self.update_database(
            "DELETE FROM debt_balances WHERE property_id = ?",
            ("hedges-avenue-22",),
        )

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "Recorded debt: unavailable.",
            answer,
        )

        self.assertIn(
            "Loan-to-value ratio: unavailable.",
            answer,
        )

        self.assertIn(
            "Missing financial information: DEBT_BALANCE.",
            answer,
        )

        self.assertIn(
            "Human review is required.",
            answer,
        )

    def test_incomplete_portfolio_warning(self):

        self.update_database(
            "DELETE FROM debt_balances WHERE property_id = ?",
            ("hedges-avenue-22",),
        )

        answer = build_portfolio_answer(
            self.get_portfolio()
        )

        self.assertIn(
            "Total recorded debt: unavailable.",
            answer,
        )

        self.assertIn(
            "Portfolio financial information is incomplete.",
            answer,
        )

        self.assertIn(
            "Reported breach counts may not represent all portfolio risks.",
            answer,
        )

    def test_missing_property_threshold(self):

        self.update_database(
            "DELETE FROM risk_thresholds WHERE property_id = ?",
            ("hedges-avenue-22",),
        )

        answer = build_property_answer(
            self.get_property()
        )

        self.assertIn(
            "Recorded LTV threshold: unavailable.",
            answer,
        )

        self.assertIn(
            "insufficient information",
            answer,
        )

        self.assertIn(
            "Human review is required.",
            answer,
        )

    def test_small_threshold_breach_rounding(self):

        self.update_database(
            "UPDATE debt_balances SET debt_cents = ? WHERE property_id = ?",
            (617500001, "hedges-avenue-22"),
        )

        assessment = self.get_property()

        self.assertTrue(
            assessment.threshold_breached
        )

        self.assertEqual(
            assessment.threshold_deviation_percentage_points,
            Decimal("0.00"),
        )

        warning = build_property_warning(
            assessment
        )

        self.assertIn(
            "rounds to 0.00 percentage points",
            warning,
        )

    def test_exact_threshold_is_not_breached(self):

        self.update_database(
            "UPDATE debt_balances SET debt_cents = ? WHERE property_id = ?",
            (617500000, "hedges-avenue-22"),
        )

        assessment = self.get_property()

        self.assertFalse(
            assessment.threshold_breached
        )

        self.assertIn(
            "has not exceeded",
            build_property_warning(assessment),
        )

    def test_missing_record_date_disclosure(self):

        disclosure = build_source_disclosure([])

        self.assertIn(
            "Underlying financial record dates are unavailable.",
            disclosure,
        )

    def test_duplicate_record_dates_are_collapsed(self):

        disclosure = build_source_disclosure(
            self.get_portfolio().property_assessments
        )

        self.assertEqual(
            disclosure.count("2026-12-25"),
            1,
        )

    def test_corrupted_property_assessment_rejected(self):

        assessment = self.get_property()

        assessment.valuation_cents = 1

        with self.assertRaises(ValidationError):

            build_property_answer(assessment)

    def test_corrupted_portfolio_assessment_rejected(self):

        assessment = self.get_portfolio()

        assessment.total_valuation_cents = 1

        with self.assertRaises(ValidationError):

            build_portfolio_answer(assessment)

    def test_portfolio_dispatch(self):

        assessment = self.get_portfolio()

        self.assertEqual(
            build_financial_answer(assessment),
            build_portfolio_answer(assessment),
        )

    def test_property_dispatch(self):

        assessment = self.get_property()

        self.assertEqual(
            build_financial_answer(assessment),
            build_property_answer(assessment),
        )

    def test_unsupported_assessment_type_rejected(self):

        with self.assertRaises(TypeError):

            build_financial_answer(
                {"valuation": 100000000}
            )

    def test_wrong_builder_assessment_type_rejected(self):

        with self.assertRaises(TypeError):

            build_property_answer(
                self.get_portfolio()
            )


if __name__ == "__main__":
    unittest.main()
