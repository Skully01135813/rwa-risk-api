import unittest

from unittest.mock import patch

from fastapi.exceptions import ResponseValidationError
from fastapi.testclient import TestClient

from api_errors import response_validation_exception_handler
from main import app


class TestAPIErrors(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.portfolio_id = "australian-property-fund"
        self.property_id = "hedges-avenue-22"

        self.summary_url = (
            f"/portfolios/{self.portfolio_id}/summary"
        )

        self.property_url = (
            f"/properties/{self.property_id}"
        )

        self.sensitive_marker = (
            "PRIVATE_FINANCIAL_PAYLOAD_TEST"
        )

        self.summary_data = {
            "portfolio_id": self.portfolio_id,
            "portfolio_name": "Australian Property Fund",
            "currency": "AUD",
            "as_of_date": "2026-12-25",
            "property_count": 1,
            "valued_property_count": 1,
            "total_valuation_cents": 950_000_000,
            "subtotal_valuation_cents": 950_000_000,
            "valuation_complete": True,
            "missing_valuations": [],
            "currency_mismatches": [],
            "properties": [
                {
                    "id": self.property_id,
                    "name": "22 Hedges Avenue",
                    "address": "22 Hedges Avenue",
                    "property_type": "Residential",
                    "valuation_cents": 950_000_000,
                    "valuation_currency": "AUD",
                    "valuation_date": "2026-12-25",
                    "source": "Simulated Property Valuation",
                    "confidence": 0.95,
                }
            ],
        }

        self.property_data = {
            "id": self.property_id,
            "portfolio_id": self.portfolio_id,
            "name": "22 Hedges Avenue",
            "address": "22 Hedges Avenue",
            "property_type": "Residential",
            "created_at": "2026-12-24 21:20:09",
        }

    def request_summary(self):
        """Request a mocked portfolio summary."""

        with patch(
            "asset_routes.get_portfolio_summary",
            return_value=self.summary_data,
        ):
            return self.client.get(self.summary_url)

    def request_property(self):
        """Request a mocked property response."""

        with patch(
            "asset_routes.get_property",
            return_value=self.property_data,
        ):
            return self.client.get(self.property_url)

    def test_custom_handler_registered(self):
        self.assertIs(
            app.exception_handlers.get(
                ResponseValidationError
            ),
            response_validation_exception_handler,
        )

    def test_invalid_portfolio_total_returns_500(self):
        self.summary_data[
            "total_valuation_cents"
        ] = 999_000_000

        response = self.request_summary()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json(),
            {
                "detail": "Financial data validation failed",
                "error_code": (
                    "FINANCIAL_DATA_VALIDATION_FAILED"
                ),
                "human_review_required": True,
            },
        )

    def test_invalid_portfolio_field_returns_financial_error(self):
        self.summary_data["currency"] = "INVALID"

        response = self.request_summary()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["error_code"],
            "FINANCIAL_DATA_VALIDATION_FAILED",
        )

    def test_invalid_property_returns_general_error(self):
        del self.property_data["name"]

        response = self.request_property()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json(),
            {
                "detail": "API response validation failed",
                "error_code": (
                    "API_RESPONSE_VALIDATION_FAILED"
                ),
                "human_review_required": True,
            },
        )

    def test_financial_error_requires_human_review(self):
        self.summary_data["property_count"] = 99

        response = self.request_summary()

        self.assertEqual(response.status_code, 500)

        self.assertIs(
            response.json()["human_review_required"],
            True,
        )

    def test_sensitive_payload_not_exposed(self):
        self.summary_data["portfolio_name"] = (
            self.sensitive_marker
        )

        self.summary_data[
            "total_valuation_cents"
        ] = 999_000_000

        response = self.request_summary()

        self.assertEqual(response.status_code, 500)

        self.assertNotIn(
            self.sensitive_marker,
            response.text,
        )

        self.assertNotIn(
            "999000000",
            response.text,
        )

        self.assertNotIn(
            "950000000",
            response.text,
        )

        self.assertNotIn(
            "22 Hedges Avenue",
            response.text,
        )

        self.assertNotIn(
            "Traceback",
            response.text,
        )

        self.assertEqual(
            set(response.json().keys()),
            {
                "detail",
                "error_code",
                "human_review_required",
            },
        )

    def test_logging_excludes_sensitive_payload(self):
        self.summary_data["portfolio_name"] = (
            self.sensitive_marker
        )

        self.summary_data[
            "total_valuation_cents"
        ] = 999_000_000

        with self.assertLogs(
            "api_errors",
            level="ERROR",
        ) as captured:

            response = self.request_summary()

        self.assertEqual(response.status_code, 500)

        log_output = "\n".join(captured.output)

        self.assertIn(
            "FINANCIAL_DATA_VALIDATION_FAILED",
            log_output,
        )

        self.assertIn(
            "/portfolios/{portfolio_id}/summary",
            log_output,
        )

        self.assertNotIn(
            self.sensitive_marker,
            log_output,
        )

        self.assertNotIn(
            "999000000",
            log_output,
        )

        self.assertNotIn(
            "950000000",
            log_output,
        )

        self.assertNotIn(
            "22 Hedges Avenue",
            log_output,
        )

        self.assertNotIn(
            self.portfolio_id,
            log_output,
        )

    def test_valid_summary_remains_successful(self):
        response = self.request_summary()

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["total_valuation_cents"],
            950_000_000,
        )

        self.assertTrue(
            response.json()["valuation_complete"]
        )

    def test_valid_property_remains_successful(self):
        response = self.request_property()

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.json()["name"],
            "22 Hedges Avenue",
        )

    def test_unknown_portfolio_preserves_404(self):
        with patch(
            "asset_routes.get_portfolio_summary",
            return_value=None,
        ):
            response = self.client.get(
                self.summary_url
            )

        self.assertEqual(response.status_code, 404)

        self.assertEqual(
            response.json(),
            {"detail": "Portfolio not found"},
        )

    def test_unknown_property_preserves_404(self):
        with patch(
            "asset_routes.get_property",
            return_value=None,
        ):
            response = self.client.get(
                self.property_url
            )

        self.assertEqual(response.status_code, 404)

        self.assertEqual(
            response.json(),
            {"detail": "Property not found"},
        )

    def test_invalid_request_preserves_422(self):
        response = self.client.post(
            "/score",
            json={},
        )

        self.assertEqual(response.status_code, 422)

        self.assertIn(
            "detail",
            response.json(),
        )


if __name__ == "__main__":
    unittest.main()