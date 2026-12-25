import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path

from database import get_connection, initialize_database


class TestDebtDatabase(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name) / "test_assets.db"
        )

        initialize_database(self.db_path)

        self.connection = get_connection(self.db_path)
        self.addCleanup(self.connection.close)

        self.property_id = "hedges-avenue-22"

        with self.connection:
            self.connection.execute(
                """
                INSERT INTO portfolios (id, name, currency)
                VALUES (?, ?, ?)
                """,
                (
                    "australian-property-fund",
                    "Australian Property Fund",
                    "AUD",
                ),
            )

            self.connection.execute(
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
                    self.property_id,
                    "australian-property-fund",
                    "22 Hedges Avenue",
                    "22 Hedges Avenue",
                    "Residential",
                ),
            )

    def insert_debt(
        self,
        debt_cents=650_000_000,
        currency="AUD",
        source="Simulated Debt Statement",
        balance_date="2026-12-25",
        property_id=None,
    ):
        if property_id is None:
            property_id = self.property_id

        with self.connection:
            self.connection.execute(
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
                    property_id,
                    debt_cents,
                    currency,
                    source,
                    balance_date,
                ),
            )

    def insert_threshold(
        self,
        threshold_bps=6500,
        source="Simulated Lending Policy",
        effective_date="2026-12-25",
        property_id=None,
    ):
        if property_id is None:
            property_id = self.property_id

        with self.connection:
            self.connection.execute(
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
                    property_id,
                    threshold_bps,
                    source,
                    effective_date,
                ),
            )

    def test_required_tables_exist(self):
        rows = self.connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

        tables = {row["name"] for row in rows}

        self.assertIn("debt_balances", tables)
        self.assertIn("risk_thresholds", tables)

    def test_required_indexes_exist(self):
        rows = self.connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'index'
            """
        ).fetchall()

        indexes = {row["name"] for row in rows}

        self.assertIn(
            "idx_debt_balances_property_date",
            indexes,
        )

        self.assertIn(
            "idx_risk_thresholds_property_date",
            indexes,
        )

    def test_valid_debt_balance(self):
        self.insert_debt()

        row = self.connection.execute(
            "SELECT * FROM debt_balances"
        ).fetchone()

        self.assertEqual(
            row["debt_cents"],
            650_000_000,
        )

        self.assertEqual(row["currency"], "AUD")

        self.assertEqual(
            row["source"],
            "Simulated Debt Statement",
        )

        self.assertEqual(
            row["balance_date"],
            "2026-12-25",
        )

        self.assertEqual(
            row["property_id"],
            self.property_id,
        )

    def test_zero_debt_accepted(self):
        self.insert_debt(debt_cents=0)

        row = self.connection.execute(
            "SELECT debt_cents FROM debt_balances"
        ).fetchone()

        self.assertEqual(row["debt_cents"], 0)

    def test_missing_debt_remains_missing(self):
        row = self.connection.execute(
            """
            SELECT *
            FROM debt_balances
            WHERE property_id = ?
            """,
            (self.property_id,),
        ).fetchone()

        self.assertIsNone(row)

    def test_negative_debt_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_debt(debt_cents=-1)

    def test_fractional_debt_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_debt(debt_cents=100.5)

    def test_null_debt_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_debt(debt_cents=None)

    def test_invalid_debt_property_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_debt(
                property_id="unknown-property"
            )

    def test_invalid_currency_length_rejected(self):
        for currency in ("AU", "AUDD", ""):
            with self.subTest(currency=currency):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_debt(currency=currency)

    def test_invalid_debt_date_rejected(self):
        invalid_dates = [
            "invalid-date",
            "2026-02-30",
            "2026-13-01",
            "2026-12-32",
            "2026-12-25 12:00:00",
        ]

        for invalid_date in invalid_dates:
            with self.subTest(date=invalid_date):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_debt(
                        balance_date=invalid_date
                    )

    def test_empty_debt_source_rejected(self):
        for source in ("", "   "):
            with self.subTest(source=source):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_debt(source=source)

    def test_valid_threshold_accepted(self):
        self.insert_threshold()

        row = self.connection.execute(
            "SELECT * FROM risk_thresholds"
        ).fetchone()

        self.assertEqual(
            row["ltv_threshold_bps"],
            6500,
        )

        self.assertEqual(
            row["source"],
            "Simulated Lending Policy",
        )

        self.assertEqual(
            row["effective_date"],
            "2026-12-25",
        )

    def test_threshold_boundaries_accepted(self):
        self.insert_threshold(threshold_bps=1)
        self.insert_threshold(threshold_bps=10000)

        rows = self.connection.execute(
            """
            SELECT ltv_threshold_bps
            FROM risk_thresholds
            ORDER BY id
            """
        ).fetchall()

        self.assertEqual(
            [row["ltv_threshold_bps"] for row in rows],
            [1, 10000],
        )

    def test_zero_threshold_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(threshold_bps=0)

    def test_negative_threshold_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(threshold_bps=-1)

    def test_threshold_above_100_percent_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(threshold_bps=10001)

    def test_fractional_threshold_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(threshold_bps=6500.5)

    def test_null_threshold_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(threshold_bps=None)

    def test_invalid_threshold_property_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_threshold(
                property_id="unknown-property"
            )

    def test_invalid_threshold_date_rejected(self):
        for invalid_date in (
            "invalid-date",
            "2026-02-30",
            "2026-13-01",
        ):
            with self.subTest(date=invalid_date):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_threshold(
                        effective_date=invalid_date
                    )

    def test_empty_threshold_source_rejected(self):
        for source in ("", "   "):
            with self.subTest(source=source):
                with self.assertRaises(
                    sqlite3.IntegrityError
                ):
                    self.insert_threshold(source=source)

    def test_historical_debt_records_preserved(self):
        self.insert_debt(
            debt_cents=700_000_000,
            balance_date="2026-11-25",
        )

        self.insert_debt(
            debt_cents=650_000_000,
            balance_date="2026-12-25",
        )

        rows = self.connection.execute(
            """
            SELECT debt_cents
            FROM debt_balances
            ORDER BY balance_date DESC
            """
        ).fetchall()

        self.assertEqual(
            [row["debt_cents"] for row in rows],
            [650_000_000, 700_000_000],
        )

    def test_historical_thresholds_preserved(self):
        self.insert_threshold(
            threshold_bps=7000,
            effective_date="2026-11-25",
        )

        self.insert_threshold(
            threshold_bps=6500,
            effective_date="2026-12-25",
        )

        rows = self.connection.execute(
            """
            SELECT ltv_threshold_bps
            FROM risk_thresholds
            ORDER BY effective_date DESC
            """
        ).fetchall()

        self.assertEqual(
            [row["ltv_threshold_bps"] for row in rows],
            [6500, 7000],
        )

    def test_reinitialization_preserves_records(self):
        self.insert_debt()
        self.insert_threshold()

        initialize_database(self.db_path)
        initialize_database(self.db_path)

        debt_count = self.connection.execute(
            "SELECT COUNT(*) FROM debt_balances"
        ).fetchone()[0]

        threshold_count = self.connection.execute(
            "SELECT COUNT(*) FROM risk_thresholds"
        ).fetchone()[0]

        self.assertEqual(debt_count, 1)
        self.assertEqual(threshold_count, 1)

    def test_records_persist_after_reopening(self):
        self.insert_debt()
        self.insert_threshold()

        with closing(
            get_connection(self.db_path)
        ) as reopened:

            debt = reopened.execute(
                "SELECT debt_cents FROM debt_balances"
            ).fetchone()

            threshold = reopened.execute(
                """
                SELECT ltv_threshold_bps
                FROM risk_thresholds
                """
            ).fetchone()

            self.assertEqual(
                debt["debt_cents"],
                650_000_000,
            )

            self.assertEqual(
                threshold["ltv_threshold_bps"],
                6500,
            )

    def test_property_deletion_restricted_by_debt(self):
        self.insert_debt()

        with self.assertRaises(sqlite3.IntegrityError):
            with self.connection:
                self.connection.execute(
                    "DELETE FROM properties WHERE id = ?",
                    (self.property_id,),
                )

    def test_property_deletion_restricted_by_threshold(self):
        self.insert_threshold()

        with self.assertRaises(sqlite3.IntegrityError):
            with self.connection:
                self.connection.execute(
                    "DELETE FROM properties WHERE id = ?",
                    (self.property_id,),
                )


if __name__ == "__main__":
    unittest.main()