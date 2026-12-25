import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_repositories import (
    get_latest_debt_balance,
    get_debt_history,
    get_active_risk_threshold,
    get_risk_threshold_history,
)


class TestFinancialRepositories(unittest.TestCase):

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name) / "test_assets.db"
        )

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        self.property_id = "hedges-avenue-22"

        self.date_patcher = patch(
            "financial_repositories.get_business_date",
            return_value="2026-12-25",
        )

        self.date_patcher.start()
        self.addCleanup(self.date_patcher.stop)

    def execute_sql(self, sql, parameters=()):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:

                connection.execute(sql, parameters)

    def insert_debt(
        self,
        debt_cents,
        balance_date,
        currency="AUD",
        source="Test Debt Statement",
    ):

        self.execute_sql(
            """
            INSERT INTO debt_balances (
                property_id,
                debt_cents,
                currency,
                source,
                balance_date
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                self.property_id,
                debt_cents,
                currency,
                source,
                balance_date,
            ),
        )

    def insert_threshold(
        self,
        threshold_bps,
        effective_date,
        source="Test Lending Policy",
    ):

        self.execute_sql(
            """
            INSERT INTO risk_thresholds (
                property_id,
                ltv_threshold_bps,
                source,
                effective_date
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                self.property_id,
                threshold_bps,
                source,
                effective_date,
            ),
        )

    def test_latest_debt_balance(self):

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertIsNotNone(result)

        self.assertEqual(
            result["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            result["property_id"],
            self.property_id,
        )

    def test_active_risk_threshold(self):

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertIsNotNone(result)

        self.assertEqual(
            result["ltv_threshold_bps"],
            6500,
        )

    def test_debt_source_metadata(self):

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(result["currency"], "AUD")

        self.assertEqual(
            result["source"],
            "Simulated Debt Statement",
        )

        self.assertEqual(
            result["balance_date"],
            "2026-12-25",
        )

        self.assertTrue(result["created_at"])

    def test_threshold_source_metadata(self):

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["source"],
            "Simulated Lending Policy",
        )

        self.assertEqual(
            result["effective_date"],
            "2026-12-25",
        )

        self.assertTrue(result["created_at"])

    def test_debt_history(self):

        result = get_debt_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result[0]["debt_cents"],
            650_000_000,
        )

    def test_threshold_history(self):

        result = get_risk_threshold_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result[0]["ltv_threshold_bps"],
            6500,
        )

    def test_debt_history_ordering(self):

        self.insert_debt(
            700_000_000,
            "2026-11-25",
        )

        self.insert_debt(
            750_000_000,
            "2026-10-25",
        )

        result = get_debt_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            [row["debt_cents"] for row in result],
            [
                650_000_000,
                700_000_000,
                750_000_000,
            ],
        )

    def test_threshold_history_ordering(self):

        self.insert_threshold(
            7000,
            "2026-11-25",
        )

        self.insert_threshold(
            7500,
            "2026-10-25",
        )

        result = get_risk_threshold_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            [
                row["ltv_threshold_bps"]
                for row in result
            ],
            [6500, 7000, 7500],
        )

    def test_future_debt_excluded(self):

        self.insert_debt(
            800_000_000,
            "2027-01-01",
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["debt_cents"],
            650_000_000,
        )

    def test_future_threshold_excluded(self):

        self.insert_threshold(
            5000,
            "2027-01-01",
        )

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["ltv_threshold_bps"],
            6500,
        )

    def test_same_date_latest_debt_selected(self):

        self.insert_debt(
            625_000_000,
            "2026-12-25",
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["debt_cents"],
            625_000_000,
        )

    def test_same_date_latest_threshold_selected(self):

        self.insert_threshold(
            6000,
            "2026-12-25",
        )

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["ltv_threshold_bps"],
            6000,
        )

    def test_missing_debt_returns_none(self):

        self.execute_sql(
            """
            DELETE FROM debt_balances
            WHERE property_id = ?
            """,
            (self.property_id,),
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertIsNone(result)

    def test_zero_debt_preserved(self):

        self.insert_debt(
            0,
            "2026-12-25",
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertIsNotNone(result)

        self.assertEqual(
            result["debt_cents"],
            0,
        )

    def test_missing_threshold_returns_none(self):

        self.execute_sql(
            """
            DELETE FROM risk_thresholds
            WHERE property_id = ?
            """,
            (self.property_id,),
        )

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertIsNone(result)

    def test_unknown_property_latest_records(self):

        self.assertIsNone(
            get_latest_debt_balance(
                "unknown-property",
                self.db_path,
            )
        )

        self.assertIsNone(
            get_active_risk_threshold(
                "unknown-property",
                self.db_path,
            )
        )

    def test_unknown_property_history(self):

        self.assertEqual(
            get_debt_history(
                "unknown-property",
                self.db_path,
            ),
            [],
        )

        self.assertEqual(
            get_risk_threshold_history(
                "unknown-property",
                self.db_path,
            ),
            [],
        )

    def test_debt_property_isolation(self):

        self.insert_debt(
            900_000_000,
            "2026-12-25",
        )

        result = get_latest_debt_balance(
            "harbour-commercial-centre",
            self.db_path,
        )

        self.assertEqual(
            result["debt_cents"],
            400_000_000,
        )

    def test_threshold_property_isolation(self):

        self.insert_threshold(
            5000,
            "2026-12-25",
        )

        result = get_active_risk_threshold(
            "harbour-commercial-centre",
            self.db_path,
        )

        self.assertEqual(
            result["ltv_threshold_bps"],
            6500,
        )

    def test_future_debt_retained_in_history(self):

        self.insert_debt(
            800_000_000,
            "2027-01-01",
        )

        result = get_debt_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result[0]["balance_date"],
            "2027-01-01",
        )

    def test_future_threshold_retained_in_history(self):

        self.insert_threshold(
            5000,
            "2027-01-01",
        )

        result = get_risk_threshold_history(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result[0]["effective_date"],
            "2027-01-01",
        )

    def test_only_future_debt_returns_none(self):

        self.execute_sql(
            """
            DELETE FROM debt_balances
            WHERE property_id = ?
            """,
            (self.property_id,),
        )

        self.insert_debt(
            800_000_000,
            "2027-01-01",
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertIsNone(result)

    def test_only_future_threshold_returns_none(self):

        self.execute_sql(
            """
            DELETE FROM risk_thresholds
            WHERE property_id = ?
            """,
            (self.property_id,),
        )

        self.insert_threshold(
            5000,
            "2027-01-01",
        )

        result = get_active_risk_threshold(
            self.property_id,
            self.db_path,
        )

        self.assertIsNone(result)

    def test_latest_debt_currency_preserved(self):

        self.insert_debt(
            700_000_000,
            "2026-12-25",
            currency="USD",
        )

        result = get_latest_debt_balance(
            self.property_id,
            self.db_path,
        )

        self.assertEqual(
            result["currency"],
            "USD",
        )

        self.assertEqual(
            result["debt_cents"],
            700_000_000,
        )


if __name__ == "__main__":
    unittest.main()