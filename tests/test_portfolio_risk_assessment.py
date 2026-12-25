import copy
import tempfile
import unittest

from contextlib import closing
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from portfolio_financial_snapshots import (
    get_portfolio_financial_snapshot,
)

from portfolio_risk_assessment import (
    assess_portfolio_financial_snapshot,
    assess_portfolio_risk,
    PROPERTY_THRESHOLD_BREACHES,
    NO_PROPERTY_THRESHOLD_BREACHES,
    INSUFFICIENT_DATA,
    INVALID_DATA,
)


class TestPortfolioRiskAssessment(unittest.TestCase):

    PORTFOLIO_ID = "australian-property-fund"
    PROPERTY_ID = "hedges-avenue-22"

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
            "portfolio_financial_snapshots.get_business_date",
            return_value="2026-12-25",
        )

        date_patcher.start()

        self.addCleanup(date_patcher.stop)

        self.snapshot = get_portfolio_financial_snapshot(
            self.PORTFOLIO_ID,
            self.db_path,
        )

    def assess(self):

        return assess_portfolio_financial_snapshot(
            self.snapshot
        )

    def find_property(self, property_id=None):

        property_id = property_id or self.PROPERTY_ID

        return next(
            item
            for item in self.snapshot["property_snapshots"]
            if item["property"]["id"] == property_id
        )

    def execute_sql(self, sql, parameters=()):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:

                connection.execute(sql, parameters)

    # Consolidated financial calculations.

    def test_portfolio_identity(self):

        result = self.assess()

        self.assertEqual(
            result["portfolio_id"],
            self.PORTFOLIO_ID,
        )

        self.assertEqual(
            result["portfolio_name"],
            "Australian Property Fund",
        )

        self.assertEqual(result["currency"], "AUD")

    def test_assessment_date(self):

        result = self.assess()

        self.assertEqual(
            result["assessment_date"],
            "2026-12-25",
        )

    def test_property_counts(self):

        result = self.assess()

        self.assertEqual(result["property_count"], 3)

        self.assertEqual(
            result["valued_property_count"],
            3,
        )

        self.assertEqual(
            result["debt_recorded_property_count"],
            3,
        )

        self.assertEqual(
            result["assessed_property_count"],
            3,
        )

    def test_total_valuation(self):

        result = self.assess()

        self.assertEqual(
            result["total_valuation_cents"],
            2_500_000_000,
        )

    def test_total_debt(self):

        result = self.assess()

        self.assertEqual(
            result["total_debt_cents"],
            1_350_000_000,
        )

    def test_total_equity(self):

        result = self.assess()

        self.assertEqual(
            result["total_equity_cents"],
            1_150_000_000,
        )

    def test_aggregate_ltv(self):

        result = self.assess()

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("54.00"),
        )

    def test_aggregate_ltv_not_simple_average(self):

        result = self.assess()

        individual_ltvs = [
            item["ltv_percentage"]
            for item in result["property_assessments"]
        ]

        simple_average = (
            sum(individual_ltvs)
            / len(individual_ltvs)
        )

        self.assertNotEqual(
            result["aggregate_ltv_percentage"],
            simple_average,
        )

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("54.00"),
        )

    def test_complete_financial_data(self):

        result = self.assess()

        self.assertTrue(result["valuation_complete"])
        self.assertTrue(result["debt_complete"])
        self.assertTrue(result["financial_data_complete"])
        self.assertTrue(result["risk_assessment_complete"])

        self.assertEqual(result["validation_errors"], [])

    # Individual property risk preservation.

    def test_individual_threshold_breach(self):

        result = self.assess()

        self.assertEqual(
            result["threshold_breach_count"],
            1,
        )

        self.assertEqual(
            result["properties_with_threshold_breaches"],
            [self.PROPERTY_ID],
        )

        self.assertEqual(
            result["assessment_status"],
            PROPERTY_THRESHOLD_BREACHES,
        )

    def test_human_review_required(self):

        result = self.assess()

        self.assertTrue(
            result["human_review_required"]
        )

        self.assertEqual(
            result["human_review_property_count"],
            1,
        )

        self.assertEqual(
            result["properties_requiring_human_review"],
            [self.PROPERTY_ID],
        )

    def test_multiple_threshold_breaches(self):

        property_snapshot = self.find_property(
            "harbour-commercial-centre"
        )

        property_snapshot["debt"]["debt_cents"] = (
            600_000_000
        )

        result = self.assess()

        self.assertEqual(
            result["threshold_breach_count"],
            2,
        )

        self.assertCountEqual(
            result["properties_with_threshold_breaches"],
            [
                "hedges-avenue-22",
                "harbour-commercial-centre",
            ],
        )

        self.assertTrue(
            result["human_review_required"]
        )

    def test_no_property_threshold_breaches(self):

        property_snapshot = self.find_property()

        property_snapshot["debt"]["debt_cents"] = (
            500_000_000
        )

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            NO_PROPERTY_THRESHOLD_BREACHES,
        )

        self.assertEqual(
            result["threshold_breach_count"],
            0,
        )

        self.assertFalse(
            result["human_review_required"]
        )

    def test_exact_threshold_not_breached(self):

        property_snapshot = self.find_property()

        property_snapshot["debt"]["debt_cents"] = (
            617_500_000
        )

        result = self.assess()

        self.assertEqual(
            result["threshold_breach_count"],
            0,
        )

        self.assertEqual(
            result["assessment_status"],
            NO_PROPERTY_THRESHOLD_BREACHES,
        )

    def test_marginal_threshold_breach_preserved(self):

        property_snapshot = self.find_property()

        property_snapshot["debt"]["debt_cents"] = (
            617_500_001
        )

        result = self.assess()

        property_assessment = next(
            item
            for item in result["property_assessments"]
            if item["property_id"] == self.PROPERTY_ID
        )

        self.assertEqual(
            property_assessment["ltv_percentage"],
            Decimal("65.00"),
        )

        self.assertTrue(
            property_assessment["threshold_breached"]
        )

        self.assertEqual(
            result["threshold_breach_count"],
            1,
        )

    # Incomplete financial information.

    def test_missing_valuation(self):

        self.find_property()["valuation"] = None

        result = self.assess()

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertEqual(
            result["subtotal_valuation_cents"],
            1_550_000_000,
        )

        self.assertEqual(
            result["total_debt_cents"],
            1_350_000_000,
        )

        self.assertIsNone(
            result["total_equity_cents"]
        )

        self.assertIsNone(
            result["aggregate_ltv_percentage"]
        )

        self.assertFalse(
            result["valuation_complete"]
        )

        self.assertEqual(
            result["properties_missing_valuations"],
            [self.PROPERTY_ID],
        )

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

    def test_missing_debt(self):

        self.find_property()["debt"] = None

        result = self.assess()

        self.assertIsNone(
            result["total_debt_cents"]
        )

        self.assertEqual(
            result["subtotal_debt_cents"],
            700_000_000,
        )

        self.assertEqual(
            result["total_valuation_cents"],
            2_500_000_000,
        )

        self.assertIsNone(
            result["total_equity_cents"]
        )

        self.assertIsNone(
            result["aggregate_ltv_percentage"]
        )

        self.assertFalse(result["debt_complete"])

        self.assertEqual(
            result["properties_missing_debt"],
            [self.PROPERTY_ID],
        )

    def test_missing_threshold_preserves_monetary_totals(self):

        self.find_property()["risk_threshold"] = None

        result = self.assess()

        self.assertEqual(
            result["total_valuation_cents"],
            2_500_000_000,
        )

        self.assertEqual(
            result["total_debt_cents"],
            1_350_000_000,
        )

        self.assertEqual(
            result["total_equity_cents"],
            1_150_000_000,
        )

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("54.00"),
        )

        self.assertTrue(
            result["financial_data_complete"]
        )

        self.assertFalse(
            result["risk_assessment_complete"]
        )

        self.assertEqual(
            result["properties_missing_thresholds"],
            [self.PROPERTY_ID],
        )

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

        self.assertTrue(
            result["human_review_required"]
        )

    def test_all_financial_records_missing(self):

        for item in self.snapshot["property_snapshots"]:

            item["valuation"] = None
            item["debt"] = None
            item["risk_threshold"] = None

        result = self.assess()

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertIsNone(
            result["total_debt_cents"]
        )

        self.assertEqual(
            result["subtotal_valuation_cents"],
            0,
        )

        self.assertEqual(
            result["subtotal_debt_cents"],
            0,
        )

        self.assertEqual(
            result["human_review_property_count"],
            3,
        )

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

    def test_incomplete_data_preserves_known_breach(self):

        self.find_property(
            "harbour-commercial-centre"
        )["debt"] = None

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

        self.assertEqual(
            result["threshold_breach_count"],
            1,
        )

        self.assertEqual(
            result["properties_with_threshold_breaches"],
            [self.PROPERTY_ID],
        )

        self.assertEqual(
            result["human_review_property_count"],
            2,
        )

        self.assertTrue(
            result["human_review_required"]
        )

    # Invalid financial records.

    def test_valuation_currency_mismatch(self):

        self.find_property()["valuation"]["currency"] = (
            "USD"
        )

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertEqual(
            result["subtotal_valuation_cents"],
            1_550_000_000,
        )

        self.assertEqual(
            result["properties_with_invalid_data"],
            [self.PROPERTY_ID],
        )

    def test_debt_currency_mismatch(self):

        self.find_property()["debt"]["currency"] = "USD"

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIsNone(
            result["total_debt_cents"]
        )

        self.assertEqual(
            result["subtotal_debt_cents"],
            700_000_000,
        )

    def test_matching_foreign_currencies_rejected(self):

        property_snapshot = self.find_property()

        property_snapshot["valuation"]["currency"] = "USD"
        property_snapshot["debt"]["currency"] = "USD"

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertIsNone(
            result["total_debt_cents"]
        )

        self.assertIsNone(
            result["aggregate_ltv_percentage"]
        )

    def test_invalid_threshold_preserves_valid_totals(self):

        self.find_property()["risk_threshold"][
            "ltv_threshold_bps"
        ] = 11000

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertTrue(
            result["financial_data_complete"]
        )

        self.assertFalse(
            result["risk_assessment_complete"]
        )

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("54.00"),
        )

        self.assertTrue(
            result["human_review_required"]
        )

    def test_invalid_data_priority_preserves_known_breach(self):

        self.find_property(
            "harbour-commercial-centre"
        )["debt"]["currency"] = "USD"

        self.find_property(
            "pacific-industrial-estate"
        )["risk_threshold"] = None

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertEqual(
            result["threshold_breach_count"],
            1,
        )

        self.assertEqual(
            result["properties_with_threshold_breaches"],
            [self.PROPERTY_ID],
        )

        self.assertTrue(
            result["human_review_required"]
        )

    # Financial boundary conditions.

    def test_zero_total_debt(self):

        for item in self.snapshot["property_snapshots"]:

            item["debt"]["debt_cents"] = 0

        result = self.assess()

        self.assertEqual(
            result["total_debt_cents"],
            0,
        )

        self.assertEqual(
            result["total_equity_cents"],
            2_500_000_000,
        )

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("0.00"),
        )

        self.assertTrue(
            result["debt_complete"]
        )

        self.assertFalse(
            result["human_review_required"]
        )

    def test_zero_total_valuation(self):

        for item in self.snapshot["property_snapshots"]:

            item["valuation"]["valuation_cents"] = 0

        result = self.assess()

        self.assertEqual(
            result["total_valuation_cents"],
            0,
        )

        self.assertEqual(
            result["total_equity_cents"],
            -1_350_000_000,
        )

        self.assertIsNone(
            result["aggregate_ltv_percentage"]
        )

        self.assertIn(
            "ZERO_PORTFOLIO_VALUATION",
            result["assessment_issues"],
        )

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

        self.assertTrue(
            result["human_review_required"]
        )

    def test_negative_portfolio_equity(self):

        self.find_property()["debt"]["debt_cents"] = (
            2_000_000_000
        )

        result = self.assess()

        self.assertEqual(
            result["total_debt_cents"],
            2_700_000_000,
        )

        self.assertEqual(
            result["total_equity_cents"],
            -200_000_000,
        )

        self.assertEqual(
            result["aggregate_ltv_percentage"],
            Decimal("108.00"),
        )

        self.assertIn(
            "NEGATIVE_PORTFOLIO_EQUITY",
            result["assessment_issues"],
        )

        self.assertTrue(
            result["human_review_required"]
        )

    # Snapshot structural integrity.

    def test_duplicate_property_ids_rejected(self):

        self.snapshot["property_snapshots"].append(
            copy.deepcopy(self.find_property())
        )

        self.snapshot["property_count"] = 4

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "DUPLICATE_PROPERTY_IDS",
            result["validation_errors"],
        )

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertEqual(
            result["property_assessments"],
            [],
        )

    def test_incorrect_property_count_rejected(self):

        self.snapshot["property_count"] = 99

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "PROPERTY_COUNT_MISMATCH",
            result["validation_errors"],
        )

    def test_property_portfolio_mismatch_rejected(self):

        self.find_property()["property"]["portfolio_id"] = (
            "different-portfolio"
        )

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "PROPERTY_PORTFOLIO_MISMATCH",
            result["validation_errors"],
        )

    def test_property_portfolio_currency_mismatch(self):

        self.find_property()["property"][
            "portfolio_currency"
        ] = "USD"

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "PROPERTY_PORTFOLIO_CURRENCY_MISMATCH",
            result["validation_errors"],
        )

    def test_mixed_assessment_dates_rejected(self):

        self.find_property()["assessment_date"] = (
            "2026-12-24"
        )

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "PROPERTY_ASSESSMENT_DATE_MISMATCH",
            result["validation_errors"],
        )

    def test_invalid_portfolio_currency(self):

        self.snapshot["portfolio"]["currency"] = "aud"

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "INVALID_PORTFOLIO_CONTEXT",
            result["validation_errors"],
        )

    def test_invalid_assessment_date(self):

        self.snapshot["assessment_date"] = "invalid-date"

        result = self.assess()

        self.assertEqual(
            result["assessment_status"],
            INVALID_DATA,
        )

        self.assertIn(
            "INVALID_PORTFOLIO_CONTEXT",
            result["validation_errors"],
        )

    def test_empty_portfolio(self):

        self.snapshot["property_snapshots"] = []
        self.snapshot["property_count"] = 0

        result = self.assess()

        self.assertEqual(result["property_count"], 0)

        self.assertEqual(
            result["assessment_status"],
            INSUFFICIENT_DATA,
        )

        self.assertFalse(
            result["financial_data_complete"]
        )

        self.assertFalse(
            result["risk_assessment_complete"]
        )

        self.assertIsNone(
            result["total_valuation_cents"]
        )

        self.assertIsNone(
            result["total_debt_cents"]
        )

        self.assertIn(
            "EMPTY_PORTFOLIO",
            result["assessment_issues"],
        )

        self.assertTrue(
            result["human_review_required"]
        )

    # Determinism and provenance.

    def test_deterministic_assessment_without_mutation(self):

        original_snapshot = copy.deepcopy(
            self.snapshot
        )

        first_result = self.assess()
        second_result = self.assess()

        self.assertEqual(
            first_result,
            second_result,
        )

        self.assertEqual(
            self.snapshot,
            original_snapshot,
        )

    def test_property_financial_provenance_preserved(self):

        result = self.assess()

        for assessment in result["property_assessments"]:

            original = self.find_property(
                assessment["property_id"]
            )

            provenance = assessment["provenance"]

            self.assertEqual(
                provenance["valuation"],
                original["valuation"],
            )

            self.assertEqual(
                provenance["debt"],
                original["debt"],
            )

            self.assertEqual(
                provenance["risk_threshold"],
                original["risk_threshold"],
            )

    # Database integration.

    def test_database_assessment_matches_snapshot(self):

        result = assess_portfolio_risk(
            self.PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(
            result,
            self.assess(),
        )

        after_snapshot = get_portfolio_financial_snapshot(
            self.PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(
            after_snapshot,
            self.snapshot,
        )

    def test_unknown_portfolio_returns_none(self):

        result = assess_portfolio_risk(
            "unknown-portfolio",
            self.db_path,
        )

        self.assertIsNone(result)

        self.assertIsNone(
            assess_portfolio_financial_snapshot(None)
        )


if __name__ == "__main__":
    unittest.main()