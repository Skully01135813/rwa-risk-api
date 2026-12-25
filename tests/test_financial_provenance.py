import copy
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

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

from financial_provenance import (
    reconstruct_financial_provenance,
    validate_property_provenance,
    validate_property_assessment_issues,
    validate_portfolio_assessment_issues,
)


class TestFinancialProvenance(unittest.TestCase):

    PROPERTY_ID = "hedges-avenue-22"

    PORTFOLIO_ID = "australian-property-fund"

    ASSESSMENT_DATE = "2026-12-25"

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
                return_value=self.ASSESSMENT_DATE,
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

    def property_response(self):

        return PropertyRiskResponse.model_validate(
            self.property_result
        )

    def portfolio_response(self):

        return PortfolioRiskResponse.model_validate(
            self.portfolio_result
        )

    def reconstruct(self):

        return reconstruct_financial_provenance(
            self.PROPERTY_ID,
            "AUD",
            self.ASSESSMENT_DATE,
            self.property_result["provenance"],
        )

    def validate_complete_property(self, data):

        response = PropertyRiskResponse.model_validate(
            data
        )

        validate_property_provenance(response)

        validate_property_assessment_issues(response)

        return response

    def validate_complete_portfolio(self, data):

        response = PortfolioRiskResponse.model_validate(
            data
        )

        for item in response.property_assessments:

            validate_property_provenance(item)

            validate_property_assessment_issues(item)

        validate_portfolio_assessment_issues(response)

        return response

    def find_property_snapshot(self, property_id):

        return next(
            item
            for item in self.portfolio_snapshot[
                "property_snapshots"
            ]
            if item["property"]["id"] == property_id
        )

    # Valid provenance.

    def test_valid_property_provenance(self):

        response = self.property_response()

        validate_property_provenance(response)

    def test_valid_property_assessment_issues(self):

        response = self.property_response()

        validate_property_assessment_issues(response)

    def test_valid_portfolio_provenance(self):

        response = self.validate_complete_portfolio(
            self.portfolio_result
        )

        self.assertEqual(
            response.property_count,
            3,
        )

    def test_reconstructed_financial_values(self):

        result = self.reconstruct()

        self.assertEqual(
            result["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            result["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            result["ltv_threshold_bps"],
            6500,
        )

        self.assertEqual(
            result["missing_data"],
            [],
        )

        self.assertEqual(
            result["validation_errors"],
            [],
        )

    # Financial provenance discrepancies.

    def test_altered_valuation_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["valuation_cents"] = 1_000_000_000

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: valuation_cents",
        ):

            validate_property_provenance(response)

    def test_altered_debt_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["debt_cents"] = 500_000_000

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: debt_cents",
        ):

            validate_property_provenance(response)

    def test_altered_threshold_rejected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ]["ltv_threshold_bps"] = 7000

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    def test_consistently_recalculated_values_rejected(self):

        altered_snapshot = copy.deepcopy(
            self.property_snapshot
        )

        altered_snapshot["valuation"][
            "valuation_cents"
        ] = 1_000_000_000

        altered_result = assess_financial_snapshot(
            altered_snapshot
        )

        altered_result["provenance"] = copy.deepcopy(
            self.property_result["provenance"]
        )

        response = PropertyRiskResponse.model_validate(
            altered_result
        )

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: valuation_cents",
        ):

            validate_property_provenance(response)

    # Property ownership.

    def test_wrong_valuation_property_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["property_id"] = "different-property"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_wrong_debt_property_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["property_id"] = "different-property"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_wrong_threshold_property_rejected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ]["property_id"] = "different-property"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    # Temporal validation.

    def test_future_valuation_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["valuation_date"] = "2099-01-01"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_future_debt_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["balance_date"] = "2099-01-01"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_future_threshold_rejected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ]["effective_date"] = "2099-01-01"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    def test_invalid_valuation_date_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["valuation_date"] = "2026-02-30"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_noncanonical_date_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["valuation_date"] = "20261225"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_same_day_records_accepted(self):

        response = self.property_response()

        validate_property_provenance(response)

        self.assertEqual(
            response.provenance.valuation.valuation_date,
            self.ASSESSMENT_DATE,
        )

    def test_invalid_assessment_date_rejected(self):

        with self.assertRaises(ValueError):

            reconstruct_financial_provenance(
                self.PROPERTY_ID,
                "AUD",
                "invalid-date",
                self.property_result["provenance"],
            )

    def test_noncanonical_assessment_date_rejected(self):

        with self.assertRaisesRegex(
            ValueError,
            "Assessment date format is invalid",
        ):

            reconstruct_financial_provenance(
                self.PROPERTY_ID,
                "AUD",
                "20261225",
                self.property_result["provenance"],
            )

    # Source and currency validation.

    def test_blank_valuation_source_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["source"] = ""

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_whitespace_debt_source_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["source"] = "   "

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_blank_threshold_source_rejected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ]["source"] = ""

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    def test_valuation_currency_mismatch_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["currency"] = "USD"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_debt_currency_mismatch_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["currency"] = "USD"

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_invalid_currency_context_rejected(self):

        with self.assertRaises(ValueError):

            reconstruct_financial_provenance(
                self.PROPERTY_ID,
                "aud",
                self.ASSESSMENT_DATE,
                self.property_result["provenance"],
            )

    # Invalid financial values.

    def test_negative_provenance_valuation_rejected(self):

        self.property_result["provenance"][
            "valuation"
        ]["valuation_cents"] = -1

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_negative_provenance_debt_rejected(self):

        self.property_result["provenance"][
            "debt"
        ]["debt_cents"] = -1

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_invalid_provenance_threshold_rejected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ]["ltv_threshold_bps"] = 10001

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    # Missing financial information.

    def test_missing_valuation_provenance_detected(self):

        self.property_result["provenance"][
            "valuation"
        ] = None

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "valuation_cents",
        ):

            validate_property_provenance(response)

    def test_missing_debt_provenance_detected(self):

        self.property_result["provenance"][
            "debt"
        ] = None

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "debt_cents",
        ):

            validate_property_provenance(response)

    def test_missing_threshold_provenance_detected(self):

        self.property_result["provenance"][
            "risk_threshold"
        ] = None

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "ltv_threshold_bps",
        ):

            validate_property_provenance(response)

    def test_correctly_reported_missing_debt_accepted(self):

        self.property_snapshot["debt"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.missing_data,
            ["DEBT_BALANCE"],
        )

        self.assertTrue(
            response.human_review_required
        )

    def test_correctly_reported_missing_valuation_accepted(self):

        self.property_snapshot["valuation"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.missing_data,
            ["VALUATION"],
        )

    def test_correctly_reported_missing_threshold_accepted(self):

        self.property_snapshot["risk_threshold"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.missing_data,
            ["RISK_THRESHOLD"],
        )

    def test_concealed_missing_data_rejected(self):

        self.property_snapshot["debt"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        data["missing_data"] = []

        response = PropertyRiskResponse.model_validate(
            data
        )

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: missing_data",
        ):

            validate_property_provenance(response)

    def test_duplicate_missing_data_rejected(self):

        self.property_snapshot["debt"] = None

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        data["missing_data"].append(
            "DEBT_BALANCE"
        )

        response = PropertyRiskResponse.model_validate(
            data
        )

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: missing_data",
        ):

            validate_property_provenance(response)

    # Invalid source records correctly reported.

    def test_reported_invalid_debt_accepted(self):

        self.property_snapshot["debt"][
            "currency"
        ] = "USD"

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.assessment_status,
            "INVALID_DATA",
        )

        self.assertEqual(
            response.validation_errors,
            ["INVALID_DEBT_RECORD"],
        )

    def test_reported_invalid_valuation_accepted(self):

        self.property_snapshot["valuation"][
            "valuation_cents"
        ] = -1

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.validation_errors,
            ["INVALID_VALUATION_RECORD"],
        )

    def test_reported_invalid_threshold_accepted(self):

        self.property_snapshot["risk_threshold"][
            "ltv_threshold_bps"
        ] = 10001

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.validation_errors,
            ["INVALID_RISK_THRESHOLD_RECORD"],
        )

    def test_incorrect_validation_error_rejected(self):

        self.property_snapshot["debt"][
            "currency"
        ] = "USD"

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        data["validation_errors"] = [
            "INVALID_VALUATION_RECORD"
        ]

        response = PropertyRiskResponse.model_validate(
            data
        )

        with self.assertRaisesRegex(
            ValueError,
            "Financial provenance mismatch: validation_errors",
        ):

            validate_property_provenance(response)

    # Property assessment issue protection.

    def test_concealed_threshold_issue_rejected(self):

        self.property_result["assessment_issues"] = []

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Property assessment issues are inconsistent",
        ):

            validate_property_assessment_issues(response)

    def test_fabricated_property_issue_rejected(self):

        self.property_result["assessment_issues"].append(
            "NEGATIVE_EQUITY"
        )

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Property assessment issues are inconsistent",
        ):

            validate_property_assessment_issues(response)

    def test_duplicate_property_issue_rejected(self):

        self.property_result["assessment_issues"].append(
            "LTV_THRESHOLD_EXCEEDED"
        )

        response = self.property_response()

        with self.assertRaisesRegex(
            ValueError,
            "Property assessment issues are inconsistent",
        ):

            validate_property_assessment_issues(response)

    def test_negative_equity_issue_accepted(self):

        self.property_snapshot["debt"][
            "debt_cents"
        ] = 1_000_000_000

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertIn(
            "NEGATIVE_EQUITY",
            response.assessment_issues,
        )

    def test_zero_valuation_issue_accepted(self):

        self.property_snapshot["valuation"][
            "valuation_cents"
        ] = 0

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertIn(
            "ZERO_VALUATION",
            response.assessment_issues,
        )

    def test_zero_debt_accepted(self):

        self.property_snapshot["debt"][
            "debt_cents"
        ] = 0

        data = assess_financial_snapshot(
            self.property_snapshot
        )

        response = self.validate_complete_property(
            data
        )

        self.assertEqual(
            response.debt_cents,
            0,
        )

        self.assertFalse(
            response.threshold_breached
        )

    # Portfolio assessment issue protection.

    def test_concealed_portfolio_issue_rejected(self):

        self.portfolio_result[
            "assessment_issues"
        ] = []

        response = self.portfolio_response()

        with self.assertRaisesRegex(
            ValueError,
            "Portfolio assessment issues are inconsistent",
        ):

            validate_portfolio_assessment_issues(response)

    def test_fabricated_portfolio_issue_rejected(self):

        self.portfolio_result[
            "assessment_issues"
        ].append(
            "NEGATIVE_PORTFOLIO_EQUITY"
        )

        response = self.portfolio_response()

        with self.assertRaisesRegex(
            ValueError,
            "Portfolio assessment issues are inconsistent",
        ):

            validate_portfolio_assessment_issues(response)

    def test_duplicate_portfolio_issue_rejected(self):

        self.portfolio_result[
            "assessment_issues"
        ].append(
            "PROPERTY_LTV_THRESHOLD_EXCEEDED"
        )

        response = self.portfolio_response()

        with self.assertRaisesRegex(
            ValueError,
            "Portfolio assessment issues are inconsistent",
        ):

            validate_portfolio_assessment_issues(response)

    def test_incomplete_portfolio_issues_accepted(self):

        self.find_property_snapshot(
            "harbour-commercial-centre"
        )["debt"] = None

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        response = self.validate_complete_portfolio(
            data
        )

        self.assertIn(
            "INCOMPLETE_PORTFOLIO_DEBT",
            response.assessment_issues,
        )

        self.assertIn(
            "INCOMPLETE_PROPERTY_RISK_ASSESSMENTS",
            response.assessment_issues,
        )

        self.assertEqual(
            response.threshold_breach_count,
            1,
        )

    def test_negative_portfolio_equity_accepted(self):

        self.find_property_snapshot(
            self.PROPERTY_ID
        )["debt"]["debt_cents"] = 2_000_000_000

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        response = self.validate_complete_portfolio(
            data
        )

        self.assertIn(
            "NEGATIVE_PORTFOLIO_EQUITY",
            response.assessment_issues,
        )

    def test_zero_portfolio_valuation_accepted(self):

        for item in self.portfolio_snapshot[
            "property_snapshots"
        ]:

            item["valuation"][
                "valuation_cents"
            ] = 0

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        response = self.validate_complete_portfolio(
            data
        )

        self.assertIn(
            "ZERO_PORTFOLIO_VALUATION",
            response.assessment_issues,
        )

    def test_empty_portfolio_issue_accepted(self):

        self.portfolio_snapshot[
            "property_snapshots"
        ] = []

        self.portfolio_snapshot[
            "property_count"
        ] = 0

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        response = self.validate_complete_portfolio(
            data
        )

        self.assertEqual(
            response.assessment_issues,
            ["EMPTY_PORTFOLIO"],
        )

    def test_rejected_portfolio_issue_accepted(self):

        self.portfolio_snapshot[
            "property_count"
        ] = 99

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        response = self.validate_complete_portfolio(
            data
        )

        self.assertEqual(
            response.assessment_status,
            "INVALID_DATA",
        )

        self.assertEqual(
            response.assessment_issues,
            [],
        )

    def test_rejected_portfolio_fabricated_issue_rejected(self):

        self.portfolio_snapshot[
            "property_count"
        ] = 99

        data = assess_portfolio_financial_snapshot(
            self.portfolio_snapshot
        )

        data["assessment_issues"] = [
            "EMPTY_PORTFOLIO"
        ]

        response = PortfolioRiskResponse.model_validate(
            data
        )

        with self.assertRaisesRegex(
            ValueError,
            "Rejected portfolio contains unexpected assessment issues",
        ):

            validate_portfolio_assessment_issues(response)

    # Deterministic and non-mutating validation.

    def test_provenance_validation_does_not_mutate_response(self):

        response = self.property_response()

        original = response.model_dump(
            mode="python"
        )

        validate_property_provenance(response)

        validate_property_assessment_issues(response)

        self.assertEqual(
            response.model_dump(mode="python"),
            original,
        )

    def test_provenance_reconstruction_is_deterministic(self):

        first = self.reconstruct()

        second = self.reconstruct()

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()