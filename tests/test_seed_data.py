import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from database import get_connection
from seed_data import seed_database


class TestSeedData(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = Path(self.temp_dir.name) / "test.db"

        seed_database(self.db_path)

        self.conn = get_connection(self.db_path)
        self.addCleanup(self.conn.close)

    def test_correct_record_counts(self):
        portfolios = self.conn.execute(
            "SELECT COUNT(*) FROM portfolios"
        ).fetchone()[0]

        properties = self.conn.execute(
            "SELECT COUNT(*) FROM properties"
        ).fetchone()[0]

        valuations = self.conn.execute(
            "SELECT COUNT(*) FROM valuations"
        ).fetchone()[0]

        self.assertEqual(portfolios, 1)
        self.assertEqual(properties, 3)
        self.assertEqual(valuations, 3)

    def test_total_portfolio_valuation(self):
        total = self.conn.execute(
            "SELECT SUM(valuation_cents) FROM valuations"
        ).fetchone()[0]

        self.assertEqual(total, 2_500_000_000)

    def test_repeated_seeding_prevents_duplicates(self):
        seed_database(self.db_path)
        seed_database(self.db_path)

        for table, expected in (
            ("portfolios", 1),
            ("properties", 3),
            ("valuations", 3),
        ):
            with self.subTest(table=table):
                count = self.conn.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]

                self.assertEqual(count, expected)

    def test_existing_valuation_is_preserved(self):
        self.conn.execute(
            """
            UPDATE valuations
            SET valuation_cents = ?
            WHERE property_id = ?
            """,
            (960_000_000, "hedges-avenue-22"),
        )

        self.conn.commit()

        seed_database(self.db_path)

        with closing(get_connection(self.db_path)) as conn:
            rows = conn.execute(
                """
                SELECT valuation_cents
                FROM valuations
                WHERE property_id = ?
                """,
                ("hedges-avenue-22",),
            ).fetchall()

            self.assertEqual(len(rows), 1)
            self.assertEqual(
                rows[0]["valuation_cents"],
                960_000_000,
            )

    def test_property_identifiers_and_metadata(self):
        rows = self.conn.execute(
            """
            SELECT
                p.id,
                p.portfolio_id,
                v.valuation_cents,
                v.currency,
                v.source,
                v.valuation_date,
                v.confidence
            FROM properties AS p
            JOIN valuations AS v
                ON v.property_id = p.id
            """
        ).fetchall()

        expected = {
            "hedges-avenue-22": 950_000_000,
            "harbour-commercial-centre": 800_000_000,
            "pacific-industrial-estate": 750_000_000,
        }

        actual = {
            row["id"]: row["valuation_cents"]
            for row in rows
        }

        self.assertEqual(actual, expected)

        for row in rows:
            with self.subTest(property_id=row["id"]):
                self.assertEqual(
                    row["portfolio_id"],
                    "australian-property-fund",
                )
                self.assertEqual(row["currency"], "AUD")
                self.assertEqual(
                    row["source"],
                    "Simulated Property Valuation",
                )
                self.assertEqual(
                    row["valuation_date"],
                    "2026-12-25",
                )
                self.assertEqual(row["confidence"], 0.95)


if __name__ == "__main__":
    unittest.main()