import copy
import tempfile
import unittest

from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_models import (
    PropertyRiskResponse,
    PortfolioRiskResponse,
)

from financial_snapshots import (
    get_property_financial_snapshot,
)

from portfolio_financial_snapshots import (
    get_portfolio_financial_snapshot,
)

from property_risk_assessment import (
    assess_financial_snapshot,
)

from portfolio_risk_assessment import (
    assess_portfolio_financial_snapshot,
)


class TestFinancialModels(unittest.TestCase):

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

        for module in (
            "financial_snapshots",
            "portfolio_financial_snapshots",
        ):

            patcher = patch(
                f"{module}.get_business_date",
                return_value="2026-12-25",
            )

            patcher.start()

            self.addCleanup(patcher.stop)

        self.property_snapshot = (
            get_property_financial_snapshot(
                self.PROPERTY_ID,
                self.db_path,
            )
        )

        self.portfolio_snapshot = (
            get_portfolio_financial_snapshot(
                self.PORTFOLIO_ID,
                self.db_path,
            )
        )

        self.property_result = (
            assess_financial_snapshot(
                self.property_snapshot
            )
        )

        self.portfolio_result = (
            assess_portfolio_financial_snapshot(
                self.portfolio_snapshot
            )
        )

    def validate_property(self):

        return PropertyRiskResponse.model_validate(
            self.property_result
        )

    def validate_portfolio(self):

        return PortfolioRiskResponse.model_validate(
            self.portfolio_result
        )

    def find_portfolio_property(self, property_id=None):

        property_id = property_id or self.PROPERTY_ID

        return next(
            item
            for item in self.portfolio_snapshot[
                "property_snapshots"
            ]
            if item["property"]["id"] == property_id
        )

    # Valid financial responses.

    def test_valid_property_response(self):

        result = self.validate_property()

        self.assertEqual(
            result.property_id,
            self.PROPERTY_ID,
        )

        self.assertEqual(
            result.ltv_percentage,
            Decimal("68.42"),
        )

        self.assertTrue(result.threshold_breached)

    def test_valid_portfolio_response(self):

        result = self.validate_portfolio()

        self.assertEqual(
            result.total_valuation_cents,
            2_500_000_000,
        )

        self.assertEqual(
            result.aggregate_ltv_percentage,
            Decimal("54.00"),
        )

        self.assertEqual(
            result.threshold_breach_count,
            1,
        )

    def test_property_json_precision(self):

        result = self.validate_property()

        data = result.model_dump(mode="json")

        self.assertIs(
            type(data["valuation_cents"]),
            int,
        )

        self.assertEqual(
            data["ltv_percentage"],
            "68.42",
        )

        self.assertEqual(
            data["ltv_threshold_percentage"],
            "65.00",
        )

    def test_portfolio_json_precision(self):

        result = self.validate_portfolio()

        data = result.model_dump(mode="json")

        self.assertIs(
            type(data["total_valuation_cents"]),
            int,
        )

        self.assertEqual(
            data["aggregate_ltv_percentage"],
            "54.00",
        )

    def test_portfolio_json_round_trip(self):

        result = self.validate_portfolio()

        restored = PortfolioRiskResponse.model_validate_json(
            result.model_dump_json()
        )

        self.assertEqual(restored, result)

    # Strict financial field types.

    def test_property_float_money_rejected(self):

        self.property_result["valuation_cents"] = (
            950_000_000.0
        )

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_property_string_money_rejected(self):

        self.property_result["debt_cents"] = (
            "650000000"
        )

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_property_boolean_money_rejected(self):

        self.property_result["debt_cents"] = True

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_property_float_ltv_rejected(self):

        self.property_result["ltv_percentage"] = 68.42

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_portfolio_string_boolean_rejected(self):

        self.portfolio_result[
            "human_review_required"
        ] = "true"

        with self.assertRaises(ValidationError):

            self.validate_portfolio()

    def test_negative_valuation_rejected(self):

        self.property_result["valuation_cents"] = -1

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_unknown_property_field_rejected(self):

        self.property_result["unexpected_field"] = 123

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_unknown_portfolio_field_rejected(self):

        self.portfolio_result["unexpected_field"] = 123

        with self.assertRaises(ValidationError):

            self.validate_portfolio()

    # Property financial consistency.

    def test_incorrect_property_equity_rejected(self):

        self.property_result["equity_cents"] = (
            400_000_000
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Property equity is inconsistent",
        ):

            self.validate_property()

    def test_incorrect_property_ltv_rejected(self):

        self.property_result["ltv_percentage"] = (
            Decimal("50.00")
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Property LTV is inconsistent",
        ):

            self.validate_property()

    def test_incorrect_threshold_percentage_rejected(self):

        self.property_result[
            "ltv_threshold_percentage"
        ] = Decimal("70.00")

        with self.assertRaisesRegex(
            ValidationError,
            "LTV threshold percentage is inconsistent",
        ):

            self.validate_property()

    def test_concealed_property_breach_rejected(self):

        self.property_result["threshold_breached"] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Threshold breach flag is inconsistent",
        ):

            self.validate_property()

    def test_incorrect_threshold_deviation_rejected(self):

        self.property_result[
            "threshold_deviation_percentage_points"
        ] = Decimal("0.00")

        with self.assertRaisesRegex(
            ValidationError,
            "Threshold deviation is inconsistent",
        ):

            self.validate_property()

    def test_incorrect_property_completeness_rejected(self):

        self.property_result[
            "financial_data_complete"
        ] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Property financial completeness is inconsistent",
        ):

            self.validate_property()

    def test_incorrect_property_status_rejected(self):

        self.property_result["assessment_status"] = (
            "THRESHOLD_NOT_BREACHED"
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Property assessment status is inconsistent",
        ):

            self.validate_property()

    def test_suppressed_property_review_rejected(self):

        self.property_result[
            "human_review_required"
        ] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Property human review flag is inconsistent",
        ):

            self.validate_property()

    # Portfolio financial consistency.

    def test_incorrect_portfolio_valuation_rejected(self):

        self.portfolio_result[
            "total_valuation_cents"
        ] = 3_000_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "total_valuation_cents",
        ):

            self.validate_portfolio()

    def test_incorrect_portfolio_debt_rejected(self):

        self.portfolio_result[
            "total_debt_cents"
        ] = 1_000_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "total_debt_cents",
        ):

            self.validate_portfolio()

    def test_incorrect_portfolio_equity_rejected(self):

        self.portfolio_result[
            "total_equity_cents"
        ] = 1_500_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "total_equity_cents",
        ):

            self.validate_portfolio()

    def test_incorrect_aggregate_ltv_rejected(self):

        self.portfolio_result[
            "aggregate_ltv_percentage"
        ] = Decimal("45.00")

        with self.assertRaisesRegex(
            ValidationError,
            "aggregate_ltv_percentage",
        ):

            self.validate_portfolio()

    def test_incorrect_valuation_subtotal_rejected(self):

        self.portfolio_result[
            "subtotal_valuation_cents"
        ] = 1

        with self.assertRaisesRegex(
            ValidationError,
            "subtotal_valuation_cents",
        ):

            self.validate_portfolio()

    def test_incorrect_debt_subtotal_rejected(self):

        self.portfolio_result[
            "subtotal_debt_cents"
        ] = 1

        with self.assertRaisesRegex(
            ValidationError,
            "subtotal_debt_cents",
        ):

            self.validate_portfolio()

    def test_incorrect_portfolio_property_count_rejected(self):

        self.portfolio_result["property_count"] = 99

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio property count is inconsistent",
        ):

            self.validate_portfolio()

    def test_incorrect_valued_property_count_rejected(self):

        self.portfolio_result[
            "valued_property_count"
        ] = 2

        with self.assertRaisesRegex(
            ValidationError,
            "valued_property_count",
        ):

            self.validate_portfolio()

    def test_incorrect_debt_property_count_rejected(self):

        self.portfolio_result[
            "debt_recorded_property_count"
        ] = 2

        with self.assertRaisesRegex(
            ValidationError,
            "debt_recorded_property_count",
        ):

            self.validate_portfolio()

    def test_incorrect_assessed_property_count_rejected(self):

        self.portfolio_result[
            "assessed_property_count"
        ] = 2

        with self.assertRaisesRegex(
            ValidationError,
            "assessed_property_count",
        ):

            self.validate_portfolio()

    def test_incorrect_portfolio_completeness_rejected(self):

        self.portfolio_result[
            "financial_data_complete"
        ] = False

        with self.assertRaisesRegex(
            ValidationError,
            "financial_data_complete",
        ):

            self.validate_portfolio()

    def test_incorrect_risk_completeness_rejected(self):

        self.portfolio_result[
            "risk_assessment_complete"
        ] = False

        with self.assertRaisesRegex(
            ValidationError,
            "risk_assessment_complete",
        ):

            self.validate_portfolio()

    # Risk alert protection.

    def test_concealed_portfolio_breach_rejected(self):

        self.portfolio_result[
            "properties_with_threshold_breaches"
        ] = []

        with self.assertRaisesRegex(
            ValidationError,
            "properties_with_threshold_breaches",
        ):

            self.validate_portfolio()

    def test_incorrect_breach_count_rejected(self):

        self.portfolio_result[
            "threshold_breach_count"
        ] = 0

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio breach count is inconsistent",
        ):

            self.validate_portfolio()

    def test_suppressed_portfolio_review_rejected(self):

        self.portfolio_result[
            "human_review_required"
        ] = False

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio human review flag is inconsistent",
        ):

            self.validate_portfolio()

    def test_concealed_review_property_rejected(self):

        self.portfolio_result[
            "properties_requiring_human_review"
        ] = []

        with self.assertRaisesRegex(
            ValidationError,
            "properties_requiring_human_review",
        ):

            self.validate_portfolio()

    def test_incorrect_review_count_rejected(self):

        self.portfolio_result[
            "human_review_property_count"
        ] = 0

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio review count is inconsistent",
        ):

            self.validate_portfolio()

    def test_incorrect_portfolio_status_rejected(self):

        self.portfolio_result["assessment_status"] = (
            "NO_PROPERTY_THRESHOLD_BREACHES"
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio assessment status is inconsistent",
        ):

            self.validate_portfolio()

    # Snapshot identity and integrity.

    def test_duplicate_property_assessment_rejected(self):

        assessments = self.portfolio_result[
            "property_assessments"
        ]

        assessments.append(
            copy.deepcopy(assessments[0])
        )

        self.portfolio_result["property_count"] = 4

        with self.assertRaisesRegex(
            ValidationError,
            "Duplicate property assessments",
        ):

            self.validate_portfolio()

    def test_mismatched_portfolio_identity_rejected(self):

        self.portfolio_result[
            "property_assessments"
        ][0]["portfolio_id"] = "different-portfolio"

        with self.assertRaisesRegex(
            ValidationError,
            "Property portfolio identity mismatch",
        ):

            self.validate_portfolio()

    def test_mismatched_assessment_date_rejected(self):

        self.portfolio_result[
            "property_assessments"
        ][0]["assessment_date"] = "2026-12-26"

        with self.assertRaisesRegex(
            ValidationError,
            "Property assessment date mismatch",
        ):

            self.validate_portfolio()

    def test_invalid_currency_rejected(self):

        self.property_result["currency"] = "aud"

        with self.assertRaises(ValidationError):

            self.validate_property()

    def test_invalid_assessment_date_rejected(self):

        self.property_result[
            "assessment_date"
        ] = "invalid-date"

        with self.assertRaises(ValidationError):

            self.validate_property()

    # Incomplete and invalid financial records.

    def test_missing_property_debt_accepted(self):

        self.property_snapshot["debt"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        result = PropertyRiskResponse.model_validate(
            data
        )

        self.assertIsNone(result.debt_cents)

        self.assertIsNone(result.ltv_percentage)

        self.assertEqual(
            result.assessment_status,
            "INSUFFICIENT_DATA",
        )

    def test_missing_threshold_preserves_portfolio_totals(self):

        self.find_portfolio_property()[
            "risk_threshold"
        ] = None

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertTrue(
            result.financial_data_complete
        )

        self.assertFalse(
            result.risk_assessment_complete
        )

        self.assertEqual(
            result.aggregate_ltv_percentage,
            Decimal("54.00"),
        )

        self.assertTrue(
            result.human_review_required
        )

    def test_incomplete_portfolio_preserves_known_breach(self):

        self.find_portfolio_property(
            "harbour-commercial-centre"
        )["debt"] = None

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertIsNone(result.total_debt_cents)

        self.assertIsNone(
            result.aggregate_ltv_percentage
        )

        self.assertEqual(
            result.threshold_breach_count,
            1,
        )

        self.assertEqual(
            result.assessment_status,
            "INSUFFICIENT_DATA",
        )

    def test_invalid_debt_currency_preserves_provenance(self):

        self.property_snapshot["debt"]["currency"] = "USD"

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        result = PropertyRiskResponse.model_validate(
            data
        )

        self.assertEqual(
            result.assessment_status,
            "INVALID_DATA",
        )

        self.assertIsNone(result.debt_cents)

        self.assertEqual(
            result.provenance.debt.currency,
            "USD",
        )

        self.assertTrue(
            result.human_review_required
        )

    def test_zero_portfolio_valuation_accepted(self):

        for item in self.portfolio_snapshot[
            "property_snapshots"
        ]:

            item["valuation"]["valuation_cents"] = 0

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertEqual(
            result.total_valuation_cents,
            0,
        )

        self.assertIsNone(
            result.aggregate_ltv_percentage
        )

        self.assertTrue(
            result.human_review_required
        )

    def test_negative_portfolio_equity_accepted(self):

        self.find_portfolio_property()["debt"][
            "debt_cents"
        ] = 2_000_000_000

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertEqual(
            result.total_equity_cents,
            -200_000_000,
        )

        self.assertEqual(
            result.aggregate_ltv_percentage,
            Decimal("108.00"),
        )

    def test_empty_portfolio_accepted(self):

        self.portfolio_snapshot["property_snapshots"] = []

        self.portfolio_snapshot["property_count"] = 0

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertEqual(result.property_count, 0)

        self.assertIsNone(
            result.total_valuation_cents
        )

        self.assertEqual(
            result.assessment_status,
            "INSUFFICIENT_DATA",
        )

    def test_structurally_rejected_snapshot_accepted(self):

        self.portfolio_snapshot["property_count"] = 99

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        result = PortfolioRiskResponse.model_validate(
            data
        )

        self.assertEqual(
            result.assessment_status,
            "INVALID_DATA",
        )

        self.assertIsNone(
            result.total_valuation_cents
        )

        self.assertEqual(
            result.property_assessments,
            [],
        )

    def test_rejected_snapshot_cannot_expose_totals(self):

        self.portfolio_snapshot["property_count"] = 99

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        data["total_valuation_cents"] = 2_500_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "Rejected portfolio exposes inconsistent data",
        ):

            PortfolioRiskResponse.model_validate(data)

    def test_valid_financial_provenance_preserved(self):

        result = self.validate_property()

        provenance = result.provenance

        self.assertEqual(
            provenance.valuation.source,
            "Simulated Property Valuation",
        )

        self.assertEqual(
            provenance.debt.source,
            "Simulated Debt Statement",
        )

        self.assertEqual(
            provenance.risk_threshold.source,
            "Simulated Lending Policy",
        )


if __name__ == "__main__":
    unittest.main()