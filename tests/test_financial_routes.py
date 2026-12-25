import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from main import app
from asset_routes import get_database_path
from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from property_risk_assessment import assess_property_risk
from portfolio_risk_assessment import assess_portfolio_risk


class TestFinancialRoutes(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = Path(self.temp_dir.name) / "test_financial.db"

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        for module in (
            "financial_snapshots",
            "portfolio_financial_snapshots",
        ):
            date_patch = patch(
                f"{module}.get_business_date",
                return_value="2026-12-25",
            )
            date_patch.start()
            self.addCleanup(date_patch.stop)

        app.dependency_overrides[get_database_path] = (
            lambda: self.db_path
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_database_path,
            None,
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.portfolio_id = "australian-property-fund"
        self.property_id = "hedges-avenue-22"

        self.portfolio_url = (
            f"/portfolios/{self.portfolio_id}/risk"
        )

        self.property_url = (
            f"/properties/{self.property_id}/risk"
        )

    def execute_sql(self, sql, parameters=()):
        with closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(sql, parameters)

    def get_data(self, url):
        response = self.client.get(url)
        self.assertEqual(
            response.status_code, 200, response.text
        )
        return response.json()

    def assert_financial_error(self, response):
        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json(),
            {
                "detail": "Financial data validation failed",
                "error_code": "FINANCIAL_DATA_VALIDATION_FAILED",
                "human_review_required": True,
            },
        )

    def mock_property_response(self, data):
        with patch(
            "asset_routes.assess_property_risk",
            return_value=data,
        ):
            return self.client.get(self.property_url)

    def mock_portfolio_response(self, data):
        with patch(
            "asset_routes.assess_portfolio_risk",
            return_value=data,
        ):
            return self.client.get(self.portfolio_url)

    def property_result(self):
        return assess_property_risk(
            self.property_id, self.db_path
        )

    def portfolio_result(self):
        return assess_portfolio_risk(
            self.portfolio_id, self.db_path
        )

    # Successful financial assessments

    def test_portfolio_financial_totals(self):
        data = self.get_data(self.portfolio_url)
        self.assertEqual(data["currency"], "AUD")
        self.assertEqual(
            data["total_valuation_cents"], 2_500_000_000
        )
        self.assertEqual(
            data["total_debt_cents"], 1_350_000_000
        )
        self.assertEqual(
            data["total_equity_cents"], 1_150_000_000
        )
        self.assertEqual(
            data["aggregate_ltv_percentage"], "54.00"
        )

    def test_portfolio_assessment_completeness(self):
        data = self.get_data(self.portfolio_url)
        self.assertEqual(data["property_count"], 3)
        self.assertEqual(data["valued_property_count"], 3)
        self.assertEqual(
            data["debt_recorded_property_count"], 3
        )
        self.assertEqual(data["assessed_property_count"], 3)
        self.assertTrue(data["financial_data_complete"])
        self.assertTrue(data["risk_assessment_complete"])
        self.assertEqual(data["validation_errors"], [])

    def test_portfolio_threshold_breach(self):
        data = self.get_data(self.portfolio_url)
        self.assertEqual(data["threshold_breach_count"], 1)
        self.assertEqual(
            data["properties_with_threshold_breaches"],
            [self.property_id],
        )
        self.assertEqual(
            data["assessment_status"],
            "PROPERTY_THRESHOLD_BREACHES",
        )

    def test_portfolio_human_review(self):
        data = self.get_data(self.portfolio_url)
        self.assertTrue(data["human_review_required"])
        self.assertEqual(
            data["human_review_property_count"], 1
        )
        self.assertEqual(
            data["properties_requiring_human_review"],
            [self.property_id],
        )

    def test_property_financial_totals(self):
        data = self.get_data(self.property_url)
        self.assertEqual(data["currency"], "AUD")
        self.assertEqual(
            data["valuation_cents"], 950_000_000
        )
        self.assertEqual(data["debt_cents"], 650_000_000)
        self.assertEqual(data["equity_cents"], 300_000_000)
        self.assertEqual(data["ltv_percentage"], "68.42")

    def test_property_threshold_breach(self):
        data = self.get_data(self.property_url)
        self.assertEqual(data["ltv_threshold_bps"], 6500)
        self.assertEqual(
            data["ltv_threshold_percentage"], "65.00"
        )
        self.assertEqual(
            data["threshold_deviation_percentage_points"],
            "3.42",
        )
        self.assertTrue(data["threshold_breached"])
        self.assertTrue(data["human_review_required"])
        self.assertEqual(
            data["assessment_status"], "THRESHOLD_BREACHED"
        )

    def test_property_within_threshold(self):
        data = self.get_data(
            "/properties/harbour-commercial-centre/risk"
        )
        self.assertEqual(data["ltv_percentage"], "50.00")
        self.assertFalse(data["threshold_breached"])
        self.assertFalse(data["human_review_required"])
        self.assertEqual(
            data["assessment_status"],
            "THRESHOLD_NOT_BREACHED",
        )

    def test_property_provenance(self):
        data = self.get_data(self.property_url)
        provenance = data["provenance"]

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

        for record in provenance.values():
            self.assertEqual(
                record["property_id"], self.property_id
            )

        self.assertEqual(
            provenance["valuation"]["valuation_date"],
            "2026-12-25",
        )
        self.assertEqual(
            provenance["debt"]["balance_date"],
            "2026-12-25",
        )
        self.assertEqual(
            provenance["risk_threshold"]["effective_date"],
            "2026-12-25",
        )

    def test_portfolio_property_consistency(self):
        portfolio = self.get_data(self.portfolio_url)
        property_data = self.get_data(self.property_url)

        nested = next(
            item for item in portfolio["property_assessments"]
            if item["property_id"] == self.property_id
        )

        self.assertEqual(nested, property_data)

    def test_assessment_date_and_decimal_precision(self):
        portfolio = self.get_data(self.portfolio_url)
        property_data = self.get_data(self.property_url)

        self.assertEqual(
            portfolio["assessment_date"], "2026-12-25"
        )
        self.assertEqual(
            property_data["assessment_date"], "2026-12-25"
        )
        self.assertIsInstance(
            property_data["valuation_cents"], int
        )
        self.assertIsInstance(
            property_data["ltv_percentage"], str
        )
        self.assertEqual(
            property_data["ltv_percentage"], "68.42"
        )

    # Missing and invalid financial data

    def test_missing_property_valuation(self):
        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,),
        )
        data = self.get_data(self.property_url)
        self.assertIsNone(data["valuation_cents"])
        self.assertIsNone(data["ltv_percentage"])
        self.assertIn("VALUATION", data["missing_data"])
        self.assertFalse(data["financial_data_complete"])
        self.assertTrue(data["human_review_required"])

    def test_missing_property_debt(self):
        self.execute_sql(
            "DELETE FROM debt_balances WHERE property_id = ?",
            (self.property_id,),
        )
        data = self.get_data(self.property_url)
        self.assertIsNone(data["debt_cents"])
        self.assertIsNone(data["equity_cents"])
        self.assertIsNone(data["ltv_percentage"])
        self.assertIn("DEBT_BALANCE", data["missing_data"])
        self.assertEqual(
            data["assessment_status"], "INSUFFICIENT_DATA"
        )
        self.assertTrue(data["human_review_required"])

    def test_missing_property_threshold(self):
        self.execute_sql(
            "DELETE FROM risk_thresholds WHERE property_id = ?",
            (self.property_id,),
        )
        data = self.get_data(self.property_url)
        self.assertEqual(data["ltv_percentage"], "68.42")
        self.assertIsNone(data["threshold_breached"])
        self.assertIn("RISK_THRESHOLD", data["missing_data"])
        self.assertTrue(data["human_review_required"])

    def test_incomplete_portfolio_valuation(self):
        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,),
        )
        data = self.get_data(self.portfolio_url)
        self.assertIsNone(data["total_valuation_cents"])
        self.assertEqual(
            data["subtotal_valuation_cents"], 1_550_000_000
        )
        self.assertIsNone(data["aggregate_ltv_percentage"])
        self.assertFalse(data["valuation_complete"])
        self.assertIn(
            self.property_id,
            data["properties_missing_valuations"],
        )

    def test_incomplete_portfolio_debt(self):
        self.execute_sql(
            "DELETE FROM debt_balances WHERE property_id = ?",
            (self.property_id,),
        )
        data = self.get_data(self.portfolio_url)
        self.assertIsNone(data["total_debt_cents"])
        self.assertEqual(
            data["subtotal_debt_cents"], 700_000_000
        )
        self.assertIsNone(data["total_equity_cents"])
        self.assertFalse(data["debt_complete"])
        self.assertTrue(data["human_review_required"])

    def test_incomplete_portfolio_preserves_known_breach(self):
        self.execute_sql(
            "DELETE FROM risk_thresholds WHERE property_id = ?",
            ("harbour-commercial-centre",),
        )
        data = self.get_data(self.portfolio_url)
        self.assertTrue(data["financial_data_complete"])
        self.assertFalse(data["risk_assessment_complete"])
        self.assertEqual(data["threshold_breach_count"], 1)
        self.assertIn(
            self.property_id,
            data["properties_with_threshold_breaches"],
        )
        self.assertEqual(
            data["assessment_status"], "INSUFFICIENT_DATA"
        )

    def test_invalid_debt_currency(self):
        self.execute_sql(
            "UPDATE debt_balances SET currency = ? "
            "WHERE property_id = ?",
            ("USD", self.property_id),
        )
        data = self.get_data(self.property_url)
        self.assertEqual(
            data["assessment_status"], "INVALID_DATA"
        )
        self.assertIsNone(data["debt_cents"])
        self.assertIn(
            "INVALID_DEBT_RECORD", data["validation_errors"]
        )
        self.assertEqual(
            data["provenance"]["debt"]["currency"], "USD"
        )
        self.assertTrue(data["human_review_required"])

    def test_future_debt_record_excluded(self):
        self.execute_sql(
            "INSERT INTO debt_balances "
            "(property_id, debt_cents, currency, source, balance_date) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                self.property_id,
                800_000_000,
                "AUD",
                "Future Test Debt",
                "2026-12-26",
            ),
        )
        data = self.get_data(self.property_url)
        self.assertEqual(data["debt_cents"], 650_000_000)
        self.assertEqual(
            data["provenance"]["debt"]["balance_date"],
            "2026-12-25",
        )

    # Unknown assets

    def test_unknown_portfolio(self):
        response = self.client.get(
            "/portfolios/unknown-portfolio/risk"
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"detail": "Portfolio not found"},
        )

    def test_unknown_property(self):
        response = self.client.get(
            "/properties/unknown-property/risk"
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json(),
            {"detail": "Property not found"},
        )

    # Controlled financial response errors

    def test_invalid_property_equity_returns_500(self):
        data = self.property_result()
        data["equity_cents"] += 1
        self.assert_financial_error(
            self.mock_property_response(data)
        )

    def test_concealed_property_breach_returns_500(self):
        data = self.property_result()
        data["threshold_breached"] = False
        self.assert_financial_error(
            self.mock_property_response(data)
        )

    def test_suppressed_human_review_returns_500(self):
        data = self.property_result()
        data["human_review_required"] = False
        self.assert_financial_error(
            self.mock_property_response(data)
        )

    def test_corrupted_property_provenance_returns_500(self):
        data = self.property_result()
        data["provenance"]["valuation"]["valuation_cents"] += 1
        self.assert_financial_error(
            self.mock_property_response(data)
        )

    def test_invalid_portfolio_total_returns_500(self):
        data = self.portfolio_result()
        data["total_valuation_cents"] += 1
        self.assert_financial_error(
            self.mock_portfolio_response(data)
        )

    def test_concealed_portfolio_breach_returns_500(self):
        data = self.portfolio_result()
        data["threshold_breach_count"] = 0
        data["properties_with_threshold_breaches"] = []
        self.assert_financial_error(
            self.mock_portfolio_response(data)
        )

    def test_corrupted_nested_provenance_returns_500(self):
        data = self.portfolio_result()
        nested = data["property_assessments"][0]
        nested["provenance"]["debt"]["debt_cents"] += 1
        self.assert_financial_error(
            self.mock_portfolio_response(data)
        )

    def test_financial_error_does_not_leak_payload(self):
        marker = "PRIVATE_FINANCIAL_PAYLOAD_TEST"

        for scope in ("property", "portfolio"):
            with self.subTest(scope=scope):
                if scope == "property":
                    data = self.property_result()
                    data["property_name"] = marker
                    data["equity_cents"] += 1
                    request = self.mock_property_response
                    route = "/properties/{property_id}/risk"
                else:
                    data = self.portfolio_result()
                    data["portfolio_name"] = marker
                    data["total_valuation_cents"] += 1
                    request = self.mock_portfolio_response
                    route = "/portfolios/{portfolio_id}/risk"

                with self.assertLogs(
                    "api_errors", level="ERROR"
                ) as captured:
                    response = request(data)

                self.assert_financial_error(response)

                log_output = chr(10).join(captured.output)

                self.assertNotIn(marker, response.text)
                self.assertNotIn(marker, log_output)
                self.assertNotIn("Traceback", response.text)
                self.assertIn(route, log_output)
                self.assertIn(
                    "FINANCIAL_DATA_VALIDATION_FAILED",
                    log_output,
                )
                self.assertNotIn(
                    self.property_id, log_output
                )
                self.assertNotIn(
                    self.portfolio_id, log_output
                )

    # API documentation contracts

    def test_property_risk_openapi_contract(self):
        schema = app.openapi()
        responses = schema["paths"][
            "/properties/{property_id}/risk"
        ]["get"]["responses"]

        self.assertIn("404", responses)
        self.assertTrue(
            responses["200"]["content"]["application/json"]
            ["schema"]["$ref"].endswith("/PropertyRiskResponse")
        )
        self.assertTrue(
            responses["500"]["content"]["application/json"]
            ["schema"]["$ref"].endswith(
                "/FinancialValidationErrorResponse"
            )
        )

    def test_portfolio_risk_openapi_contract(self):
        schema = app.openapi()
        responses = schema["paths"][
            "/portfolios/{portfolio_id}/risk"
        ]["get"]["responses"]

        self.assertIn("404", responses)
        self.assertTrue(
            responses["200"]["content"]["application/json"]
            ["schema"]["$ref"].endswith("/PortfolioRiskResponse")
        )
        self.assertTrue(
            responses["500"]["content"]["application/json"]
            ["schema"]["$ref"].endswith(
                "/FinancialValidationErrorResponse"
            )
        )


if __name__ == "__main__":
    unittest.main()
