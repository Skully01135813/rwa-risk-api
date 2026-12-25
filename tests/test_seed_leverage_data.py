import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from database import get_connection, initialize_database
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data


class TestSeedLeverageData(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name) / "test_assets.db"
        )

        seed_database(self.db_path)

    def fetch_all(self, sql, parameters=()):
        with closing(
            get_connection(self.db_path)
        ) as connection:

            rows = connection.execute(
                sql,
                parameters,
            ).fetchall()

            return [dict(row) for row in rows]

    def execute_sql(self, sql, parameters=()):
        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:
                connection.execute(sql, parameters)

    def assert_no_leverage_records(self):
        debt = self.fetch_all(
            "SELECT * FROM debt_balances"
        )

        thresholds = self.fetch_all(
            "SELECT * FROM risk_thresholds"
        )

        self.assertEqual(debt, [])
        self.assertEqual(thresholds, [])

    def test_correct_debt_record_count(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            "SELECT * FROM debt_balances"
        )

        self.assertEqual(len(rows), 3)

    def test_correct_threshold_record_count(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            "SELECT * FROM risk_thresholds"
        )

        self.assertEqual(len(rows), 3)

    def test_correct_total_debt(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT SUM(debt_cents) AS total_debt
            FROM debt_balances
            """
        )

        self.assertEqual(
            rows[0]["total_debt"],
            1_350_000_000,
        )

    def test_individual_property_debt_accuracy(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT property_id, debt_cents
            FROM debt_balances
            """
        )

        actual = {
            row["property_id"]: row["debt_cents"]
            for row in rows
        }

        expected = {
            "hedges-avenue-22": 650_000_000,
            "harbour-commercial-centre": 400_000_000,
            "pacific-industrial-estate": 300_000_000,
        }

        self.assertEqual(actual, expected)

    def test_individual_threshold_accuracy(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT property_id, ltv_threshold_bps
            FROM risk_thresholds
            """
        )

        actual = {
            row["property_id"]: row["ltv_threshold_bps"]
            for row in rows
        }

        expected = {
            "hedges-avenue-22": 6500,
            "harbour-commercial-centre": 6500,
            "pacific-industrial-estate": 6500,
        }

        self.assertEqual(actual, expected)

    def test_debt_metadata(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            "SELECT * FROM debt_balances"
        )

        for row in rows:
            with self.subTest(
                property_id=row["property_id"]
            ):
                self.assertEqual(
                    row["currency"],
                    "AUD",
                )

                self.assertEqual(
                    row["source"],
                    "Simulated Debt Statement",
                )

                self.assertEqual(
                    row["balance_date"],
                    "2026-12-25",
                )

                self.assertTrue(row["created_at"])

    def test_threshold_metadata(self):
        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            "SELECT * FROM risk_thresholds"
        )

        for row in rows:
            with self.subTest(
                property_id=row["property_id"]
            ):
                self.assertEqual(
                    row["source"],
                    "Simulated Lending Policy",
                )

                self.assertEqual(
                    row["effective_date"],
                    "2026-12-25",
                )

                self.assertTrue(row["created_at"])

    def test_repeated_seeding_prevents_duplicates(self):
        first = seed_leverage_data(self.db_path)
        second = seed_leverage_data(self.db_path)
        third = seed_leverage_data(self.db_path)

        self.assertEqual(
            first,
            {
                "debt_records_inserted": 3,
                "threshold_records_inserted": 3,
            },
        )

        expected = {
            "debt_records_inserted": 0,
            "threshold_records_inserted": 0,
        }

        self.assertEqual(second, expected)
        self.assertEqual(third, expected)

        debt = self.fetch_all(
            "SELECT * FROM debt_balances"
        )

        thresholds = self.fetch_all(
            "SELECT * FROM risk_thresholds"
        )

        self.assertEqual(len(debt), 3)
        self.assertEqual(len(thresholds), 3)

    def test_existing_debt_preserved(self):
        seed_leverage_data(self.db_path)

        self.execute_sql(
            """
            UPDATE debt_balances
            SET debt_cents = ?
            WHERE property_id = ?
            """,
            (
                625_000_000,
                "hedges-avenue-22",
            ),
        )

        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT debt_cents
            FROM debt_balances
            WHERE property_id = ?
            """,
            ("hedges-avenue-22",),
        )

        self.assertEqual(len(rows), 1)

        self.assertEqual(
            rows[0]["debt_cents"],
            625_000_000,
        )

    def test_existing_threshold_preserved(self):
        seed_leverage_data(self.db_path)

        self.execute_sql(
            """
            UPDATE risk_thresholds
            SET ltv_threshold_bps = ?
            WHERE property_id = ?
            """,
            (
                6000,
                "hedges-avenue-22",
            ),
        )

        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT ltv_threshold_bps
            FROM risk_thresholds
            WHERE property_id = ?
            """,
            ("hedges-avenue-22",),
        )

        self.assertEqual(len(rows), 1)

        self.assertEqual(
            rows[0]["ltv_threshold_bps"],
            6000,
        )

    def test_existing_valuations_preserved(self):
        before = self.fetch_all(
            "SELECT * FROM valuations ORDER BY id"
        )

        seed_leverage_data(self.db_path)

        after = self.fetch_all(
            "SELECT * FROM valuations ORDER BY id"
        )

        self.assertEqual(before, after)

        self.assertEqual(
            sum(
                row["valuation_cents"]
                for row in after
            ),
            2_500_000_000,
        )

    def test_existing_properties_preserved(self):
        before = self.fetch_all(
            "SELECT * FROM properties ORDER BY id"
        )

        seed_leverage_data(self.db_path)

        after = self.fetch_all(
            "SELECT * FROM properties ORDER BY id"
        )

        self.assertEqual(before, after)

    def test_missing_portfolio_rejected(self):
        empty_db = (
            Path(self.temp_dir.name) / "empty.db"
        )

        initialize_database(empty_db)

        with self.assertRaisesRegex(
            ValueError,
            "Demonstration portfolio not found",
        ):
            seed_leverage_data(empty_db)

        with closing(
            get_connection(empty_db)
        ) as connection:

            debt_count = connection.execute(
                "SELECT COUNT(*) FROM debt_balances"
            ).fetchone()[0]

            threshold_count = connection.execute(
                "SELECT COUNT(*) FROM risk_thresholds"
            ).fetchone()[0]

        self.assertEqual(debt_count, 0)
        self.assertEqual(threshold_count, 0)

    def test_currency_mismatch_rejected(self):
        self.execute_sql(
            """
            UPDATE portfolios
            SET currency = ?
            WHERE id = ?
            """,
            (
                "USD",
                "australian-property-fund",
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Portfolio currency does not match",
        ):
            seed_leverage_data(self.db_path)

        self.assert_no_leverage_records()

    def test_missing_property_rejected(self):
        property_id = "hedges-avenue-22"

        self.execute_sql(
            """
            DELETE FROM valuations
            WHERE property_id = ?
            """,
            (property_id,),
        )

        self.execute_sql(
            """
            DELETE FROM properties
            WHERE id = ?
            """,
            (property_id,),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Required property not found",
        ):
            seed_leverage_data(self.db_path)

        self.assert_no_leverage_records()

    def test_incorrect_portfolio_ownership_rejected(self):
        self.execute_sql(
            """
            INSERT INTO portfolios (
                id,
                name,
                currency
            )
            VALUES (?, ?, ?)
            """,
            (
                "second-portfolio",
                "Second Portfolio",
                "AUD",
            ),
        )

        self.execute_sql(
            """
            UPDATE properties
            SET portfolio_id = ?
            WHERE id = ?
            """,
            (
                "second-portfolio",
                "hedges-avenue-22",
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "Required property not found",
        ):
            seed_leverage_data(self.db_path)

        self.assert_no_leverage_records()

    def test_transaction_rollback_on_invalid_debt(self):
        invalid_debt_balances = [
            ("hedges-avenue-22", 650_000_000),
            ("harbour-commercial-centre", -1),
            ("pacific-industrial-estate", 300_000_000),
        ]

        with patch(
            "seed_leverage_data.DEBT_BALANCES",
            invalid_debt_balances,
        ):
            with self.assertRaises(
                sqlite3.IntegrityError
            ):
                seed_leverage_data(self.db_path)

        self.assert_no_leverage_records()

    def test_transaction_rollback_on_invalid_threshold(self):
        invalid_thresholds = [
            ("hedges-avenue-22", 6500),
            ("harbour-commercial-centre", 10001),
            ("pacific-industrial-estate", 6500),
        ]

        with patch(
            "seed_leverage_data.RISK_THRESHOLDS",
            invalid_thresholds,
        ):
            with self.assertRaises(
                sqlite3.IntegrityError
            ):
                seed_leverage_data(self.db_path)

        self.assert_no_leverage_records()

    def test_historical_debt_preserved(self):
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
                "hedges-avenue-22",
                700_000_000,
                "AUD",
                "Simulated Debt Statement",
                "2026-11-25",
            ),
        )

        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT debt_cents
            FROM debt_balances
            WHERE property_id = ?
            ORDER BY balance_date DESC
            """,
            ("hedges-avenue-22",),
        )

        self.assertEqual(
            [row["debt_cents"] for row in rows],
            [650_000_000, 700_000_000],
        )

    def test_historical_threshold_preserved(self):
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
                "hedges-avenue-22",
                7000,
                "Simulated Lending Policy",
                "2026-11-25",
            ),
        )

        seed_leverage_data(self.db_path)

        rows = self.fetch_all(
            """
            SELECT ltv_threshold_bps
            FROM risk_thresholds
            WHERE property_id = ?
            ORDER BY effective_date DESC
            """,
            ("hedges-avenue-22",),
        )

        self.assertEqual(
            [
                row["ltv_threshold_bps"]
                for row in rows
            ],
            [6500, 7000],
        )


if __name__ == "__main__":
    unittest.main()