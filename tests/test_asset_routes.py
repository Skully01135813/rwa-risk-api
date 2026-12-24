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


class TestAssetRoutes(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = Path(self.temp_dir.name) / "test_assets.db"

        seed_database(self.db_path)

        self.date_patch = patch(
            "repositories.get_business_date",
            return_value="2026-12-25"
        )
        self.date_patch.start()
        self.addCleanup(self.date_patch.stop)

        app.dependency_overrides[get_database_path] = (
            lambda: self.db_path
        )

        self.addCleanup(
            app.dependency_overrides.pop,
            get_database_path,
            None
        )

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.portfolio_id = "australian-property-fund"
        self.property_id = "hedges-avenue-22"

    def execute_sql(self, sql, parameters=()):
        with closing(get_connection(self.db_path)) as conn:
            with conn:
                conn.execute(sql, parameters)

    def test_list_portfolios(self):
        response = self.client.get("/portfolios")

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["id"], self.portfolio_id)
        self.assertEqual(data[0]["currency"], "AUD")

    def test_portfolio_summary(self):
        response = self.client.get(
            f"/portfolios/{self.portfolio_id}/summary"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["property_count"], 3)
        self.assertEqual(data["valued_property_count"], 3)
        self.assertEqual(
            data["total_valuation_cents"],
            2_500_000_000
        )
        self.assertTrue(data["valuation_complete"])
        self.assertEqual(data["currency"], "AUD")
        self.assertEqual(data["as_of_date"], "2026-12-25")
        self.assertEqual(data["missing_valuations"], [])
        self.assertEqual(data["currency_mismatches"], [])

    def test_list_portfolio_properties(self):
        response = self.client.get(
            f"/portfolios/{self.portfolio_id}/properties"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(len(data), 3)

        for property_data in data:
            self.assertEqual(
                property_data["portfolio_id"],
                self.portfolio_id
            )

    def test_get_property(self):
        response = self.client.get(
            f"/properties/{self.property_id}"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(data["id"], self.property_id)
        self.assertEqual(data["name"], "22 Hedges Avenue")
        self.assertEqual(data["property_type"], "Residential")

    def test_latest_property_valuation(self):
        response = self.client.get(
            f"/properties/{self.property_id}/valuation"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(
            data["valuation_cents"],
            950_000_000
        )
        self.assertEqual(data["currency"], "AUD")
        self.assertEqual(
            data["source"],
            "Simulated Property Valuation"
        )
        self.assertEqual(
            data["valuation_date"],
            "2026-12-25"
        )
        self.assertEqual(data["confidence"], 0.95)

    def test_property_valuation_history(self):
        response = self.client.get(
            f"/properties/{self.property_id}/valuations"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertEqual(len(data), 1)
        self.assertEqual(
            data[0]["valuation_cents"],
            950_000_000
        )

    def test_unknown_portfolio_summary(self):
        response = self.client.get(
            "/portfolios/unknown-portfolio/summary"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Portfolio not found"
        )

    def test_unknown_portfolio_properties(self):
        response = self.client.get(
            "/portfolios/unknown-portfolio/properties"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Portfolio not found"
        )

    def test_unknown_property(self):
        response = self.client.get(
            "/properties/unknown-property"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Property not found"
        )

    def test_unknown_property_valuation(self):
        response = self.client.get(
            "/properties/unknown-property/valuation"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Property not found"
        )

    def test_unknown_property_valuation_history(self):
        response = self.client.get(
            "/properties/unknown-property/valuations"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Property not found"
        )

    def test_missing_property_valuation(self):
        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,)
        )

        response = self.client.get(
            f"/properties/{self.property_id}/valuation"
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "No applicable valuation available"
        )

    def test_empty_valuation_history(self):
        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,)
        )

        response = self.client.get(
            f"/properties/{self.property_id}/valuations"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_incomplete_portfolio_valuation(self):
        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,)
        )

        response = self.client.get(
            f"/portfolios/{self.portfolio_id}/summary"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertFalse(data["valuation_complete"])
        self.assertIsNone(data["total_valuation_cents"])
        self.assertEqual(
            data["subtotal_valuation_cents"],
            1_550_000_000
        )
        self.assertEqual(data["valued_property_count"], 2)
        self.assertIn(
            self.property_id,
            data["missing_valuations"]
        )

    def test_currency_mismatch_protection(self):
        self.execute_sql(
            """
            UPDATE valuations
            SET currency = ?
            WHERE property_id = ?
            """,
            ("USD", self.property_id)
        )

        response = self.client.get(
            f"/portfolios/{self.portfolio_id}/summary"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertFalse(data["valuation_complete"])
        self.assertIsNone(data["total_valuation_cents"])
        self.assertEqual(
            data["subtotal_valuation_cents"],
            1_550_000_000
        )
        self.assertIn(
            self.property_id,
            data["currency_mismatches"]
        )

    def test_future_valuation_excluded(self):
        self.execute_sql(
            """
            INSERT INTO valuations (
                property_id,
                valuation_cents,
                currency,
                source,
                valuation_date,
                confidence
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                self.property_id,
                1_200_000_000,
                "AUD",
                "Future Test Valuation",
                "2026-12-26",
                0.95
            )
        )

        response = self.client.get(
            f"/properties/{self.property_id}/valuation"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["valuation_cents"],
            950_000_000
        )

        summary = self.client.get(
            f"/portfolios/{self.portfolio_id}/summary"
        )

        self.assertEqual(summary.status_code, 200)
        self.assertEqual(
            summary.json()["total_valuation_cents"],
            2_500_000_000
        )

    def test_existing_risk_score_endpoint(self):
        payload = {
            "purchasePrice": 500000,
            "monthlyRent": 2500,
            "annualExpenses": 9600,
            "vacancyRate": 0.1,
            "locationScore": 7,
            "marketTrend": 0.2,
            "propertyTypeScore": 0.8,
            "daysOnMarket": 45,
            "LTV": 0.7
        }

        response = self.client.post(
            "/score",
            json=payload
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertAlmostEqual(data["riskScore"], 38.56)
        self.assertAlmostEqual(data["yield"], 4.08)
        self.assertEqual(data["confidence"], 1.0)


if __name__ == "__main__":
    unittest.main()