import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from database import get_connection
from seed_data import seed_database

from repositories import (
    list_portfolios,
    list_properties,
    get_property,
    get_latest_valuation,
    get_valuation_history,
    get_portfolio_summary,
)


PORTFOLIO_ID = "australian-property-fund"
PROPERTY_ID = "hedges-avenue-22"
REPORTING_DATE = "2026-12-25"


class TestRepositories(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name) / "test_assets.db"
        )

        seed_database(self.db_path)

        date_patch = patch(
            "repositories.get_business_date",
            return_value=REPORTING_DATE,
        )

        date_patch.start()
        self.addCleanup(date_patch.stop)

    def execute_sql(self, sql, parameters=()):
        with closing(
            get_connection(self.db_path)
        ) as conn:
            with conn:
                conn.execute(sql, parameters)

    def insert_valuation(
        self,
        valuation_cents,
        valuation_date,
        currency="AUD",
    ):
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
                PROPERTY_ID,
                valuation_cents,
                currency,
                "Repository Test Valuation",
                valuation_date,
                0.95,
            ),
        )

    def test_list_portfolios(self):
        portfolios = list_portfolios(self.db_path)

        self.assertEqual(len(portfolios), 1)
        self.assertEqual(
            portfolios[0]["id"],
            PORTFOLIO_ID,
        )
        self.assertEqual(
            portfolios[0]["currency"],
            "AUD",
        )

    def test_list_properties(self):
        properties = list_properties(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(len(properties), 3)

        self.assertTrue(
            all(
                p["portfolio_id"] == PORTFOLIO_ID
                for p in properties
            )
        )

    def test_get_property(self):
        property_data = get_property(
            PROPERTY_ID,
            self.db_path,
        )

        self.assertEqual(
            property_data["name"],
            "22 Hedges Avenue",
        )

        self.assertEqual(
            property_data["property_type"],
            "Residential",
        )

    def test_unknown_property(self):
        result = get_property(
            "unknown-property",
            self.db_path,
        )

        self.assertIsNone(result)

    def test_latest_valuation(self):
        valuation = get_latest_valuation(
            PROPERTY_ID,
            self.db_path,
        )

        self.assertEqual(
            valuation["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            valuation["valuation_date"],
            REPORTING_DATE,
        )

        self.assertEqual(
            valuation["currency"],
            "AUD",
        )

    def test_historical_valuation_order(self):
        self.insert_valuation(
            900_000_000,
            "2026-11-25",
        )

        history = get_valuation_history(
            PROPERTY_ID,
            self.db_path,
        )

        self.assertEqual(len(history), 2)

        self.assertEqual(
            history[0]["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            history[1]["valuation_cents"],
            900_000_000,
        )

    def test_future_valuation_excluded(self):
        self.insert_valuation(
            1_100_000_000,
            "2026-12-26",
        )

        valuation = get_latest_valuation(
            PROPERTY_ID,
            self.db_path,
        )

        self.assertEqual(
            valuation["valuation_cents"],
            950_000_000,
        )

        summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(
            summary["total_valuation_cents"],
            2_500_000_000,
        )

    def test_same_date_latest_record_selected(self):
        self.insert_valuation(
            960_000_000,
            REPORTING_DATE,
        )

        valuation = get_latest_valuation(
            PROPERTY_ID,
            self.db_path,
        )

        self.assertEqual(
            valuation["valuation_cents"],
            960_000_000,
        )

    def test_complete_portfolio_summary(self):
        summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(
            summary["property_count"],
            3,
        )

        self.assertEqual(
            summary["valued_property_count"],
            3,
        )

        self.assertEqual(
            summary["total_valuation_cents"],
            2_500_000_000,
        )

        self.assertTrue(
            summary["valuation_complete"]
        )

        self.assertEqual(
            summary["missing_valuations"],
            [],
        )

        self.assertEqual(
            summary["currency_mismatches"],
            [],
        )

    def test_historical_values_not_double_counted(self):
        self.insert_valuation(
            900_000_000,
            "2026-11-25",
        )

        self.insert_valuation(
            960_000_000,
            REPORTING_DATE,
        )

        summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertEqual(
            summary["total_valuation_cents"],
            2_510_000_000,
        )

        self.assertEqual(
            summary["valued_property_count"],
            3,
        )

    def test_missing_valuation_protection(self):
        self.execute_sql(
            """
            DELETE FROM valuations
            WHERE property_id = ?
            """,
            (PROPERTY_ID,),
        )

        self.assertIsNone(
            get_latest_valuation(
                PROPERTY_ID,
                self.db_path,
            )
        )

        summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertFalse(
            summary["valuation_complete"]
        )

        self.assertIsNone(
            summary["total_valuation_cents"]
        )

        self.assertEqual(
            summary["subtotal_valuation_cents"],
            1_550_000_000,
        )

        self.assertEqual(
            summary["valued_property_count"],
            2,
        )

        self.assertIn(
            PROPERTY_ID,
            summary["missing_valuations"],
        )

    def test_currency_mismatch_protection(self):
        self.insert_valuation(
            950_000_000,
            REPORTING_DATE,
            currency="USD",
        )

        summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        self.assertFalse(
            summary["valuation_complete"]
        )

        self.assertIsNone(
            summary["total_valuation_cents"]
        )

        self.assertEqual(
            summary["subtotal_valuation_cents"],
            1_550_000_000,
        )

        self.assertEqual(
            summary["valued_property_count"],
            2,
        )

        self.assertIn(
            PROPERTY_ID,
            summary["currency_mismatches"],
        )

    def test_unknown_portfolio(self):
        summary = get_portfolio_summary(
            "unknown-portfolio",
            self.db_path,
        )

        self.assertIsNone(summary)

        self.assertEqual(
            list_properties(
                "unknown-portfolio",
                self.db_path,
            ),
            [],
        )

    def test_empty_portfolio(self):
        self.execute_sql(
            """
            INSERT INTO portfolios (
                id, name, currency
            )
            VALUES (?, ?, ?)
            """,
            (
                "empty-fund",
                "Empty Property Fund",
                "AUD",
            ),
        )

        summary = get_portfolio_summary(
            "empty-fund",
            self.db_path,
        )

        self.assertEqual(
            summary["property_count"],
            0,
        )

        self.assertFalse(
            summary["valuation_complete"]
        )

        self.assertIsNone(
            summary["total_valuation_cents"]
        )

    def test_portfolio_isolation(self):
        self.execute_sql(
            """
            INSERT INTO portfolios (
                id, name, currency
            )
            VALUES (?, ?, ?)
            """,
            (
                "second-fund",
                "Second Property Fund",
                "AUD",
            ),
        )

        self.execute_sql(
            """
            INSERT INTO properties (
                id,
                portfolio_id,
                name,
                address,
                property_type
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "second-property",
                "second-fund",
                "Second Property",
                "Simulated Location",
                "Commercial",
            ),
        )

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
                "second-property",
                500_000_000,
                "AUD",
                "Repository Test Valuation",
                REPORTING_DATE,
                0.95,
            ),
        )

        first_summary = get_portfolio_summary(
            PORTFOLIO_ID,
            self.db_path,
        )

        second_summary = get_portfolio_summary(
            "second-fund",
            self.db_path,
        )

        self.assertEqual(
            first_summary["total_valuation_cents"],
            2_500_000_000,
        )

        self.assertEqual(
            second_summary["total_valuation_cents"],
            500_000_000,
        )


if __name__ == "__main__":
    unittest.main()