import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from database import get_connection, initialize_database


class TestAssetDatabase(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = Path(self.temp_dir.name) / "test.db"

        initialize_database(self.db_path)

        self.conn = get_connection(self.db_path)
        self.addCleanup(self.conn.close)

    def insert_portfolio(self):
        self.conn.execute(
            """
            INSERT INTO portfolios (id, name, currency)
            VALUES (?, ?, ?)
            """,
            ("test-fund", "Test Property Fund", "AUD"),
        )

    def insert_property(self):
        self.conn.execute(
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
                "test-property",
                "test-fund",
                "Test Property",
                "22 Hedges Avenue",
                "Residential",
            ),
        )

    def insert_valuation(self, valuation_cents, confidence):
        self.conn.execute(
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
                "test-property",
                valuation_cents,
                "AUD",
                "Simulated Valuation",
                "2026-12-25",
                confidence,
            ),
        )

    def test_required_tables_exist(self):
        rows = self.conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            """
        ).fetchall()

        tables = {row["name"] for row in rows}

        self.assertTrue(
            {"portfolios", "properties", "valuations"}
            .issubset(tables)
        )

    def test_initialization_is_idempotent(self):
        self.insert_portfolio()
        self.conn.commit()

        initialize_database(self.db_path)

        count = self.conn.execute(
            "SELECT COUNT(*) FROM portfolios"
        ).fetchone()[0]

        self.assertEqual(count, 1)

    def test_insert_and_retrieve_property(self):
        self.insert_portfolio()
        self.insert_property()
        self.conn.commit()

        row = self.conn.execute(
            "SELECT * FROM properties WHERE id = ?",
            ("test-property",),
        ).fetchone()

        self.assertIsNotNone(row)
        self.assertEqual(row["portfolio_id"], "test-fund")
        self.assertEqual(row["address"], "22 Hedges Avenue")

    def test_invalid_portfolio_reference_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_property()

    def test_negative_valuation_rejected(self):
        self.insert_portfolio()
        self.insert_property()

        with self.assertRaises(sqlite3.IntegrityError):
            self.insert_valuation(-100, 0.95)

    def test_invalid_confidence_rejected(self):
        self.insert_portfolio()
        self.insert_property()

        for confidence in (-0.1, 1.1):
            with self.subTest(confidence=confidence):
                with self.assertRaises(sqlite3.IntegrityError):
                    self.insert_valuation(
                        950_000_000,
                        confidence,
                    )

    def test_data_persists_after_reopening(self):
        self.insert_portfolio()
        self.insert_property()
        self.insert_valuation(950_000_000, 0.95)

        self.conn.commit()
        self.conn.close()

        with closing(get_connection(self.db_path)) as reopened:
            row = reopened.execute(
                """
                SELECT *
                FROM valuations
                WHERE property_id = ?
                """,
                ("test-property",),
            ).fetchone()

            self.assertIsNotNone(row)
            self.assertEqual(
                row["valuation_cents"],
                950_000_000,
            )
            self.assertEqual(row["currency"], "AUD")
            self.assertEqual(row["confidence"], 0.95)


if __name__ == "__main__":
    unittest.main()