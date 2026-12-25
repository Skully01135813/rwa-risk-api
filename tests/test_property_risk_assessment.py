import unittest
import tempfile

from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from contextlib import closing

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_snapshots import (
    get_property_financial_snapshot,
)

from property_risk_assessment import (
    assess_financial_snapshot,
    assess_property_risk,
    THRESHOLD_BREACHED,
    THRESHOLD_NOT_BREACHED,
    INSUFFICIENT_DATA,
    INVALID_DATA,
)


class TestPropertyRiskAssessment(unittest.TestCase):

    def setUp(self):

        self.snapshot = {
            "assessment_date": "2026-12-25",

            "property": {
                "id": "hedges-avenue-22",
                "name": "22 Hedges Avenue",
                "portfolio_id": "australian-property-fund",
                "portfolio_name": "Australian Property Fund",
                "portfolio_currency": "AUD",
            },

            "valuation": {
                "id": 1,
                "property_id": "hedges-avenue-22",
                "valuation_cents": 950_000_000,
                "currency": "AUD",
                "source": "Simulated Property Valuation",
                "valuation_date": "2026-12-25",
                "confidence": 0.95,
            },

            "debt": {
                "id": 1,
                "property_id": "hedges-avenue-22",
                "debt_cents": 650_000_000,
                "currency": "AUD",
                "source": "Simulated Debt Statement",
                "balance_date": "2026-12-25",
            },

            "risk_threshold": {
                "id": 1,
                "property_id": "hedges-avenue-22",
                "ltv_threshold_bps": 6500,
                "source": "Simulated Lending Policy",
                "effective_date": "2026-12-25",
            },
        }

    def assess(self):

        return assess_financial_snapshot(self.snapshot)

    def assert_review_required(self, result, status):

        self.assertEqual(
            result["assessment_status"],
            status,
        )

        self.assertIs(
            result["human_review_required"],
            True,
        )

    def test_complete_financial_assessment(self):

        result = self.assess()

        self.assertEqual(
            result["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            result["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            result["equity_cents"],
            300_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("68.42"),
        )

        self.assertEqual(
            result["ltv_threshold_percentage"],
            Decimal("65.00"),
        )

        self.assertEqual(
            result["threshold_deviation_percentage_points"],
            Decimal("3.42"),
        )

        self.assertTrue(
            result["financial_data_complete"]
        )

    def test_property_identity_preserved(self):

        result = self.assess()

        self.assertEqual(
            result["property_id"],
            "hedges-avenue-22",
        )

        self.assertEqual(
            result["property_name"],
            "22 Hedges Avenue",
        )

    def test_portfolio_identity_preserved(self):

        result = self.assess()

        self.assertEqual(
            result["portfolio_id"],
            "australian-property-fund",
        )

        self.assertEqual(
            result["portfolio_name"],
            "Australian Property Fund",
        )

        self.assertEqual(result["currency"], "AUD")

    def test_assessment_date_preserved(self):

        result = self.assess()

        self.assertEqual(
            result["assessment_date"],
            "2026-12-25",
        )

    def test_threshold_breach_requires_review(self):

        result = self.assess()

        self.assert_review_required(
            result,
            THRESHOLD_BREACHED,
        )

        self.assertIs(
            result["threshold_breached"],
            True,
        )

        self.assertIn(
            "LTV_THRESHOLD_EXCEEDED",
            result["assessment_issues"],
        )

    def test_threshold_not_breached(self):

        self.snapshot["debt"]["debt_cents"] = 400_000_000

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_NOT_BREACHED,
        )

        self.assertIs(
            result["threshold_breached"],
            False,
        )

        self.assertFalse(
            result["human_review_required"]
        )

    def test_exact_threshold_not_breached(self):

        self.snapshot["valuation"]["valuation_cents"] = (
            100_000_000
        )

        self.snapshot["debt"]["debt_cents"] = (
            65_000_000
        )

        result = self.assess()

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("65.00"),
        )

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_NOT_BREACHED,
        )

        self.assertIs(
            result["threshold_breached"],
            False,
        )

    def test_marginal_breach_hidden_by_rounding(self):

        self.snapshot["valuation"]["valuation_cents"] = (
            100_000_000
        )

        self.snapshot["debt"]["debt_cents"] = (
            65_000_001
        )

        result = self.assess()

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("65.00"),
        )

        self.assertEqual(
            result["threshold_deviation_percentage_points"],
            Decimal("0.00"),
        )

        self.assert_review_required(
            result,
            THRESHOLD_BREACHED,
        )

        self.assertIs(
            result["threshold_breached"],
            True,
        )

    def test_missing_valuation(self):

        self.snapshot["valuation"] = None

        result = self.assess()

        self.assert_review_required(
            result,
            INSUFFICIENT_DATA,
        )

        self.assertIn(
            "VALUATION",
            result["missing_data"],
        )

        self.assertIsNone(result["valuation_cents"])
        self.assertIsNone(result["equity_cents"])
        self.assertIsNone(result["ltv_percentage"])
        self.assertIsNone(result["threshold_breached"])

        self.assertFalse(
            result["financial_data_complete"]
        )

    def test_missing_debt(self):

        self.snapshot["debt"] = None

        result = self.assess()

        self.assert_review_required(
            result,
            INSUFFICIENT_DATA,
        )

        self.assertIn(
            "DEBT_BALANCE",
            result["missing_data"],
        )

        self.assertIsNone(result["debt_cents"])
        self.assertIsNone(result["equity_cents"])
        self.assertIsNone(result["ltv_percentage"])
        self.assertIsNone(result["threshold_breached"])

    def test_missing_threshold_preserves_metrics(self):

        self.snapshot["risk_threshold"] = None

        result = self.assess()

        self.assert_review_required(
            result,
            INSUFFICIENT_DATA,
        )

        self.assertIn(
            "RISK_THRESHOLD",
            result["missing_data"],
        )

        self.assertEqual(
            result["equity_cents"],
            300_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("68.42"),
        )

        self.assertIsNone(result["threshold_breached"])

    def test_all_financial_records_missing(self):

        self.snapshot["valuation"] = None
        self.snapshot["debt"] = None
        self.snapshot["risk_threshold"] = None

        result = self.assess()

        self.assert_review_required(
            result,
            INSUFFICIENT_DATA,
        )

        self.assertCountEqual(
            result["missing_data"],
            [
                "VALUATION",
                "DEBT_BALANCE",
                "RISK_THRESHOLD",
            ],
        )

        self.assertIsNone(result["equity_cents"])
        self.assertIsNone(result["ltv_percentage"])
        self.assertIsNone(result["threshold_breached"])

    def test_zero_debt_is_valid(self):

        self.snapshot["debt"]["debt_cents"] = 0

        result = self.assess()

        self.assertEqual(result["debt_cents"], 0)

        self.assertEqual(
            result["equity_cents"],
            950_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("0.00"),
        )

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_NOT_BREACHED,
        )

        self.assertTrue(
            result["financial_data_complete"]
        )

    def test_zero_valuation_requires_review(self):

        self.snapshot["valuation"]["valuation_cents"] = 0

        result = self.assess()

        self.assert_review_required(
            result,
            INSUFFICIENT_DATA,
        )

        self.assertTrue(
            result["financial_data_complete"]
        )

        self.assertEqual(
            result["equity_cents"],
            -650_000_000,
        )

        self.assertIsNone(result["ltv_percentage"])
        self.assertIsNone(result["threshold_breached"])

        self.assertIn(
            "ZERO_VALUATION",
            result["assessment_issues"],
        )

    def test_negative_equity_preserved(self):

        self.snapshot["valuation"]["valuation_cents"] = (
            500_000_000
        )

        self.snapshot["debt"]["debt_cents"] = (
            600_000_000
        )

        result = self.assess()

        self.assertEqual(
            result["equity_cents"],
            -100_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("120.00"),
        )

        self.assertIn(
            "NEGATIVE_EQUITY",
            result["assessment_issues"],
        )

        self.assert_review_required(
            result,
            THRESHOLD_BREACHED,
        )

    def test_valuation_currency_mismatch(self):

        self.snapshot["valuation"]["currency"] = "USD"

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_VALUATION_RECORD",
            result["validation_errors"],
        )

        self.assertIsNone(result["equity_cents"])
        self.assertIsNone(result["ltv_percentage"])

    def test_debt_currency_mismatch(self):

        self.snapshot["debt"]["currency"] = "USD"

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_DEBT_RECORD",
            result["validation_errors"],
        )

        self.assertIsNone(result["equity_cents"])
        self.assertIsNone(result["ltv_percentage"])

    def test_matching_foreign_currencies_rejected(self):

        self.snapshot["valuation"]["currency"] = "USD"
        self.snapshot["debt"]["currency"] = "USD"

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertCountEqual(
            result["validation_errors"],
            [
                "INVALID_VALUATION_RECORD",
                "INVALID_DEBT_RECORD",
            ],
        )

        self.assertIsNone(result["ltv_percentage"])

    def test_invalid_portfolio_currency(self):

        self.snapshot["property"]["portfolio_currency"] = (
            "aud"
        )

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_ASSESSMENT_CONTEXT",
            result["validation_errors"],
        )

    def test_invalid_assessment_date(self):

        self.snapshot["assessment_date"] = "2026-02-30"

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_ASSESSMENT_CONTEXT",
            result["validation_errors"],
        )

    def test_future_valuation_rejected(self):

        self.snapshot["valuation"]["valuation_date"] = (
            "2026-12-26"
        )

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_VALUATION_RECORD",
            result["validation_errors"],
        )

    def test_future_debt_rejected(self):

        self.snapshot["debt"]["balance_date"] = (
            "2026-12-26"
        )

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_DEBT_RECORD",
            result["validation_errors"],
        )

    def test_future_threshold_rejected(self):

        self.snapshot["risk_threshold"]["effective_date"] = (
            "2026-12-26"
        )

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "INVALID_RISK_THRESHOLD_RECORD",
            result["validation_errors"],
        )

        self.assertIsNone(result["threshold_breached"])

    def test_invalid_record_dates_rejected(self):

        records = (
            (
                "valuation",
                "valuation_date",
                "INVALID_VALUATION_RECORD",
            ),
            (
                "debt",
                "balance_date",
                "INVALID_DEBT_RECORD",
            ),
            (
                "risk_threshold",
                "effective_date",
                "INVALID_RISK_THRESHOLD_RECORD",
            ),
        )

        for record, field, error in records:

            with self.subTest(record=record):

                snapshot = deepcopy(self.snapshot)

                snapshot[record][field] = "2026-02-30"

                result = assess_financial_snapshot(
                    snapshot
                )

                self.assert_review_required(
                    result,
                    INVALID_DATA,
                )

                self.assertIn(
                    error,
                    result["validation_errors"],
                )

    def test_incorrect_property_identifiers_rejected(self):

        records = (
            ("valuation", "INVALID_VALUATION_RECORD"),
            ("debt", "INVALID_DEBT_RECORD"),
            (
                "risk_threshold",
                "INVALID_RISK_THRESHOLD_RECORD",
            ),
        )

        for record, error in records:

            with self.subTest(record=record):

                snapshot = deepcopy(self.snapshot)

                snapshot[record]["property_id"] = (
                    "different-property"
                )

                result = assess_financial_snapshot(
                    snapshot
                )

                self.assert_review_required(
                    result,
                    INVALID_DATA,
                )

                self.assertIn(
                    error,
                    result["validation_errors"],
                )

    def test_missing_financial_sources_rejected(self):

        records = (
            ("valuation", "INVALID_VALUATION_RECORD"),
            ("debt", "INVALID_DEBT_RECORD"),
            (
                "risk_threshold",
                "INVALID_RISK_THRESHOLD_RECORD",
            ),
        )

        for record, error in records:

            for source in (None, "", "   "):

                with self.subTest(
                    record=record,
                    source=source,
                ):

                    snapshot = deepcopy(self.snapshot)

                    snapshot[record]["source"] = source

                    result = assess_financial_snapshot(
                        snapshot
                    )

                    self.assert_review_required(
                        result,
                        INVALID_DATA,
                    )

                    self.assertIn(
                        error,
                        result["validation_errors"],
                    )

    def test_invalid_valuation_amounts_rejected(self):

        for amount in (-1, 100.5, True, None, "100"):

            with self.subTest(amount=amount):

                snapshot = deepcopy(self.snapshot)

                snapshot["valuation"]["valuation_cents"] = (
                    amount
                )

                result = assess_financial_snapshot(
                    snapshot
                )

                self.assert_review_required(
                    result,
                    INVALID_DATA,
                )

                self.assertIsNone(
                    result["valuation_cents"]
                )

                self.assertIsNone(
                    result["ltv_percentage"]
                )

    def test_invalid_debt_amounts_rejected(self):

        for amount in (-1, 100.5, True, None, "100"):

            with self.subTest(amount=amount):

                snapshot = deepcopy(self.snapshot)

                snapshot["debt"]["debt_cents"] = amount

                result = assess_financial_snapshot(
                    snapshot
                )

                self.assert_review_required(
                    result,
                    INVALID_DATA,
                )

                self.assertIsNone(result["debt_cents"])

                self.assertIsNone(
                    result["ltv_percentage"]
                )

    def test_invalid_threshold_values_rejected(self):

        for threshold in (
            0, -1, 10001, 6500.0, True, None, "6500"
        ):

            with self.subTest(threshold=threshold):

                snapshot = deepcopy(self.snapshot)

                snapshot["risk_threshold"][
                    "ltv_threshold_bps"
                ] = threshold

                result = assess_financial_snapshot(
                    snapshot
                )

                self.assert_review_required(
                    result,
                    INVALID_DATA,
                )

                self.assertIsNone(
                    result["threshold_breached"]
                )

                self.assertEqual(
                    result["ltv_percentage"],
                    Decimal("68.42"),
                )

    def test_invalid_data_takes_priority_over_missing(self):

        self.snapshot["valuation"] = None
        self.snapshot["debt"]["debt_cents"] = -1

        result = self.assess()

        self.assert_review_required(result, INVALID_DATA)

        self.assertIn(
            "VALUATION",
            result["missing_data"],
        )

        self.assertIn(
            "INVALID_DEBT_RECORD",
            result["validation_errors"],
        )

    def test_financial_provenance_preserved(self):

        result = self.assess()

        self.assertEqual(
            result["provenance"]["valuation"],
            self.snapshot["valuation"],
        )

        self.assertEqual(
            result["provenance"]["debt"],
            self.snapshot["debt"],
        )

        self.assertEqual(
            result["provenance"]["risk_threshold"],
            self.snapshot["risk_threshold"],
        )

    def test_snapshot_not_modified(self):

        original = deepcopy(self.snapshot)

        self.assess()

        self.assertEqual(self.snapshot, original)

    def test_unknown_snapshot_returns_none(self):

        self.assertIsNone(
            assess_financial_snapshot(None)
        )

    def test_repeat_assessment_is_deterministic(self):

        first_result = self.assess()
        second_result = self.assess()

        self.assertEqual(first_result, second_result)


class TestPropertyRiskAssessmentIntegration(
    unittest.TestCase
):

    def setUp(self):

        temporary_directory = tempfile.TemporaryDirectory()

        self.addCleanup(temporary_directory.cleanup)

        self.db_path = (
            Path(temporary_directory.name)
            / "test_assets.db"
        )

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        date_patcher = patch(
            "financial_snapshots.get_business_date",
            return_value="2026-12-25",
        )

        date_patcher.start()

        self.addCleanup(date_patcher.stop)

    def test_hedges_avenue_assessment(self):

        result = assess_property_risk(
            "hedges-avenue-22",
            self.db_path,
        )

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_BREACHED,
        )

        self.assertEqual(
            result["equity_cents"],
            300_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("68.42"),
        )

        self.assertTrue(
            result["human_review_required"]
        )

    def test_harbour_commercial_assessment(self):

        result = assess_property_risk(
            "harbour-commercial-centre",
            self.db_path,
        )

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_NOT_BREACHED,
        )

        self.assertEqual(
            result["equity_cents"],
            400_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("50.00"),
        )

        self.assertFalse(
            result["human_review_required"]
        )

    def test_pacific_industrial_assessment(self):

        result = assess_property_risk(
            "pacific-industrial-estate",
            self.db_path,
        )

        self.assertEqual(
            result["assessment_status"],
            THRESHOLD_NOT_BREACHED,
        )

        self.assertEqual(
            result["equity_cents"],
            450_000_000,
        )

        self.assertEqual(
            result["ltv_percentage"],
            Decimal("40.00"),
        )

        self.assertFalse(
            result["human_review_required"]
        )

    def test_unknown_property_returns_none(self):

        result = assess_property_risk(
            "unknown-property",
            self.db_path,
        )

        self.assertIsNone(result)

    def test_missing_database_debt_requires_review(self):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:

                connection.execute(
                    """
                    DELETE FROM debt_balances
                    WHERE property_id = ?
                    """,
                    ("hedges-avenue-22",),
                )

        result = assess_property_risk(
            "hedges-avenue-22",
            self.db_path,
        )

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

        self.assertTrue(
            result["human_review_required"]
        )

        self.assertIsNone(result["debt_cents"])
        self.assertIsNone(result["ltv_percentage"])

    def test_assessment_does_not_modify_database(self):

        before = get_property_financial_snapshot(
            "hedges-avenue-22",
            self.db_path,
        )

        assess_property_risk(
            "hedges-avenue-22",
            self.db_path,
        )

        after = get_property_financial_snapshot(
            "hedges-avenue-22",
            self.db_path,
        )

        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()