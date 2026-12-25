import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from portfolio_financial_snapshots import (
    get_portfolio_financial_snapshot,
)


class TestPortfolioFinancialSnapshots(unittest.TestCase):

    PORTFOLIO_ID = "australian-property-fund"
    PROPERTY_ID = "hedges-avenue-22"

    def setUp(self):

        temporary_directory = tempfile.TemporaryDirectory()

        self.addCleanup(temporary_directory.cleanup)

        self.db_path = (
            Path(temporary_directory.name)
            / "test_assets.db"
        )

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        date_patcher = patch(
            "portfolio_financial_snapshots.get_business_date",
            return_value="2026-12-25",
        )

        self.mock_date = date_patcher.start()

        self.addCleanup(date_patcher.stop)

    def snapshot(self):

        return get_portfolio_financial_snapshot(
            self.PORTFOLIO_ID,
            self.db_path,
        )

    def execute_sql(self, sql, parameters=()):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:

                connection.execute(sql, parameters)

    def find_property(self, snapshot, property_id=None):

        property_id = property_id or self.PROPERTY_ID

        return next(
            property_snapshot
            for property_snapshot
            in snapshot["property_snapshots"]
            if property_snapshot["property"]["id"]
            == property_id
        )

    def insert_valuation(
        self,
        amount,
        valuation_date="2026-12-25",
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
                self.PROPERTY_ID,
                amount,
                currency,
                "Test Valuation Source",
                valuation_date,
                0.90,
            ),
        )

    def insert_debt(
        self,
        amount,
        balance_date="2026-12-25",
        currency="AUD",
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
                self.PROPERTY_ID,
                amount,
                currency,
                "Test Debt Source",
                balance_date,
            ),
        )

    def insert_threshold(
        self,
        threshold_bps,
        effective_date="2026-12-25",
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
                self.PROPERTY_ID,
                threshold_bps,
                "Test Lending Policy",
                effective_date,
            ),
        )

    # Portfolio identity and financial completeness.

    def test_portfolio_identity(self):

        snapshot = self.snapshot()

        self.assertEqual(
            snapshot["portfolio"]["id"],
            self.PORTFOLIO_ID,
        )

        self.assertEqual(
            snapshot["portfolio"]["name"],
            "Australian Property Fund",
        )

        self.assertEqual(
            snapshot["portfolio"]["currency"],
            "AUD",
        )

    def test_complete_property_count(self):

        snapshot = self.snapshot()

        self.assertEqual(snapshot["property_count"], 3)

        self.assertEqual(
            len(snapshot["property_snapshots"]),
            3,
        )

    def test_all_financial_records_present(self):

        snapshot = self.snapshot()

        for property_snapshot in snapshot["property_snapshots"]:

            self.assertIsNotNone(
                property_snapshot["valuation"]
            )

            self.assertIsNotNone(
                property_snapshot["debt"]
            )

            self.assertIsNotNone(
                property_snapshot["risk_threshold"]
            )

    def test_total_retrieved_valuation(self):

        snapshot = self.snapshot()

        total = sum(
            p["valuation"]["valuation_cents"]
            for p in snapshot["property_snapshots"]
        )

        self.assertEqual(total, 2_500_000_000)

    def test_total_retrieved_debt(self):

        snapshot = self.snapshot()

        total = sum(
            p["debt"]["debt_cents"]
            for p in snapshot["property_snapshots"]
        )

        self.assertEqual(total, 1_350_000_000)

    def test_common_assessment_date(self):

        snapshot = self.snapshot()

        self.assertEqual(
            snapshot["assessment_date"],
            "2026-12-25",
        )

        for property_snapshot in snapshot["property_snapshots"]:

            self.assertEqual(
                property_snapshot["assessment_date"],
                snapshot["assessment_date"],
            )

        self.mock_date.assert_called_once_with()

    def test_financial_provenance_preserved(self):

        property_snapshot = self.find_property(
            self.snapshot()
        )

        valuation = property_snapshot["valuation"]
        debt = property_snapshot["debt"]
        threshold = property_snapshot["risk_threshold"]

        self.assertEqual(
            valuation["source"],
            "Simulated Property Valuation",
        )

        self.assertEqual(
            valuation["confidence"],
            0.95,
        )

        self.assertEqual(
            debt["source"],
            "Simulated Debt Statement",
        )

        self.assertEqual(
            threshold["source"],
            "Simulated Lending Policy",
        )

        self.assertEqual(
            valuation["valuation_date"],
            "2026-12-25",
        )

        self.assertEqual(
            debt["balance_date"],
            "2026-12-25",
        )

        self.assertEqual(
            threshold["effective_date"],
            "2026-12-25",
        )

        for record in (valuation, debt, threshold):

            self.assertEqual(
                record["property_id"],
                self.PROPERTY_ID,
            )

            self.assertIn("id", record)
            self.assertIn("created_at", record)

    # Missing financial records.

    def test_missing_valuation_preserved(self):

        self.execute_sql(
            """
            DELETE FROM valuations
            WHERE property_id = ?
            """,
            (self.PROPERTY_ID,),
        )

        snapshot = self.snapshot()

        property_snapshot = self.find_property(snapshot)

        self.assertEqual(snapshot["property_count"], 3)

        self.assertIsNone(
            property_snapshot["valuation"]
        )

        self.assertIsNotNone(
            property_snapshot["debt"]
        )

    def test_missing_debt_preserved(self):

        self.execute_sql(
            """
            DELETE FROM debt_balances
            WHERE property_id = ?
            """,
            (self.PROPERTY_ID,),
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertIsNone(property_snapshot["debt"])

        self.assertIsNotNone(
            property_snapshot["valuation"]
        )

    def test_missing_threshold_preserved(self):

        self.execute_sql(
            """
            DELETE FROM risk_thresholds
            WHERE property_id = ?
            """,
            (self.PROPERTY_ID,),
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertIsNone(
            property_snapshot["risk_threshold"]
        )

        self.assertIsNotNone(
            property_snapshot["valuation"]
        )

    def test_all_financial_records_missing(self):

        for table in (
            "valuations",
            "debt_balances",
            "risk_thresholds",
        ):

            self.execute_sql(
                f"DELETE FROM {table} WHERE property_id = ?",
                (self.PROPERTY_ID,),
            )

        snapshot = self.snapshot()

        property_snapshot = self.find_property(snapshot)

        self.assertEqual(snapshot["property_count"], 3)

        self.assertIsNone(property_snapshot["valuation"])
        self.assertIsNone(property_snapshot["debt"])
        self.assertIsNone(property_snapshot["risk_threshold"])

    def test_explicit_zero_debt_preserved(self):

        self.insert_debt(0)

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertIsNotNone(property_snapshot["debt"])

        self.assertEqual(
            property_snapshot["debt"]["debt_cents"],
            0,
        )

    # Temporal financial safeguards.

    def test_future_valuation_excluded(self):

        self.insert_valuation(
            1_000_000_000,
            "2026-12-26",
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["valuation"]["valuation_cents"],
            950_000_000,
        )

    def test_future_debt_excluded(self):

        self.insert_debt(
            700_000_000,
            "2026-12-26",
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["debt"]["debt_cents"],
            650_000_000,
        )

    def test_future_threshold_excluded(self):

        self.insert_threshold(
            6000,
            "2026-12-26",
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6500,
        )

    def test_historical_records_do_not_replace_latest(self):

        self.insert_valuation(
            800_000_000,
            "2026-12-24",
        )

        self.insert_debt(
            500_000_000,
            "2026-12-24",
        )

        self.insert_threshold(
            7000,
            "2026-12-24",
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["valuation"]["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            property_snapshot["debt"]["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            property_snapshot["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6500,
        )

    def test_same_day_latest_records_selected(self):

        self.insert_valuation(960_000_000)
        self.insert_debt(660_000_000)
        self.insert_threshold(6400)

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["valuation"]["valuation_cents"],
            960_000_000,
        )

        self.assertEqual(
            property_snapshot["debt"]["debt_cents"],
            660_000_000,
        )

        self.assertEqual(
            property_snapshot["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6400,
        )

    def test_multiple_records_do_not_duplicate_properties(self):

        self.insert_valuation(960_000_000)
        self.insert_valuation(970_000_000)

        self.insert_debt(660_000_000)
        self.insert_debt(670_000_000)

        self.insert_threshold(6400)
        self.insert_threshold(6300)

        snapshot = self.snapshot()

        property_ids = [
            p["property"]["id"]
            for p in snapshot["property_snapshots"]
        ]

        self.assertEqual(snapshot["property_count"], 3)

        self.assertEqual(
            len(property_ids),
            len(set(property_ids)),
        )

        total_valuation = sum(
            p["valuation"]["valuation_cents"]
            for p in snapshot["property_snapshots"]
        )

        total_debt = sum(
            p["debt"]["debt_cents"]
            for p in snapshot["property_snapshots"]
        )

        self.assertEqual(
            total_valuation,
            2_520_000_000,
        )

        self.assertEqual(
            total_debt,
            1_370_000_000,
        )

    def test_currency_mismatches_preserved(self):

        self.insert_valuation(
            960_000_000,
            currency="USD",
        )

        self.insert_debt(
            660_000_000,
            currency="USD",
        )

        property_snapshot = self.find_property(
            self.snapshot()
        )

        self.assertEqual(
            property_snapshot["valuation"]["currency"],
            "USD",
        )

        self.assertEqual(
            property_snapshot["debt"]["currency"],
            "USD",
        )

        self.assertEqual(
            property_snapshot["property"][
                "portfolio_currency"
            ],
            "AUD",
        )

    # Portfolio isolation.

    def test_unknown_portfolio_returns_none(self):

        result = get_portfolio_financial_snapshot(
            "unknown-portfolio",
            self.db_path,
        )

        self.assertIsNone(result)

    def test_empty_portfolio(self):

        self.execute_sql(
            """
            INSERT INTO portfolios (id, name, currency)
            VALUES (?, ?, ?)
            """,
            (
                "empty-portfolio",
                "Empty Portfolio",
                "AUD",
            ),
        )

        snapshot = get_portfolio_financial_snapshot(
            "empty-portfolio",
            self.db_path,
        )

        self.assertEqual(snapshot["property_count"], 0)

        self.assertEqual(
            snapshot["property_snapshots"],
            [],
        )

    def test_second_portfolio_isolation(self):

        self.execute_sql(
            """
            INSERT INTO portfolios (id, name, currency)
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
                "second-portfolio",
                "Second Property",
                "Simulated Address",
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
                "Simulated Valuation",
                "2026-12-25",
                0.95,
            ),
        )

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
                "second-property",
                200_000_000,
                "AUD",
                "Simulated Debt",
                "2026-12-25",
            ),
        )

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
                "second-property",
                6000,
                "Simulated Lending Policy",
                "2026-12-25",
            ),
        )

        original = self.snapshot()

        second = get_portfolio_financial_snapshot(
            "second-portfolio",
            self.db_path,
        )

        self.assertEqual(original["property_count"], 3)
        self.assertEqual(second["property_count"], 1)

        original_ids = [
            p["property"]["id"]
            for p in original["property_snapshots"]
        ]

        self.assertNotIn(
            "second-property",
            original_ids,
        )

        second_property = second["property_snapshots"][0]

        self.assertEqual(
            second_property["property"]["id"],
            "second-property",
        )

        self.assertEqual(
            second_property["valuation"]["valuation_cents"],
            500_000_000,
        )

        self.assertEqual(
            second_property["debt"]["debt_cents"],
            200_000_000,
        )

        self.assertEqual(
            second_property["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6000,
        )

    # Database transaction safety.

    def test_single_database_connection(self):

        with patch(
            "portfolio_financial_snapshots.get_connection",
            wraps=get_connection,
        ) as mock_connection:

            self.snapshot()

        mock_connection.assert_called_once_with(
            self.db_path
        )

    def test_read_only_transaction_enforced(self):

        observations = {
            "query_only": None,
            "write_blocked": False,
        }

        class ReadOnlyTestConnection(sqlite3.Connection):

            def execute(self, sql, parameters=()):

                cursor = super().execute(sql, parameters)

                if sql.strip().upper() == "BEGIN":

                    observations["query_only"] = (
                        super().execute(
                            "PRAGMA query_only"
                        ).fetchone()[0]
                    )

                    try:

                        super().execute(
                            """
                            UPDATE debt_balances
                            SET debt_cents = 0
                            """
                        )

                    except sqlite3.OperationalError as exc:

                        if "readonly" not in str(exc).lower():
                            raise

                        observations["write_blocked"] = True

                return cursor

        def connection_factory(db_path):

            connection = sqlite3.connect(
                db_path,
                factory=ReadOnlyTestConnection,
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            return connection

        with patch(
            "portfolio_financial_snapshots.get_connection",
            side_effect=connection_factory,
        ):

            snapshot = self.snapshot()

        self.assertEqual(
            observations["query_only"],
            1,
        )

        self.assertTrue(
            observations["write_blocked"]
        )

        property_snapshot = self.find_property(snapshot)

        self.assertEqual(
            property_snapshot["debt"]["debt_cents"],
            650_000_000,
        )

    def test_concurrent_updates_preserve_consistent_snapshot(self):

        # WAL allows a separate writer to commit while
        # the snapshot's read transaction remains open.

        with closing(
            get_connection(self.db_path)
        ) as connection:

            journal_mode = connection.execute(
                "PRAGMA journal_mode = WAL"
            ).fetchone()[0]

        self.assertEqual(journal_mode.lower(), "wal")

        db_path = self.db_path

        observations = {
            "writer_committed": False,
        }

        class ConcurrentTestConnection(sqlite3.Connection):

            def execute(self, sql, parameters=()):

                cursor = super().execute(sql, parameters)

                normalized_sql = " ".join(
                    sql.lower().split()
                )

                if (
                    "inner join debt_balances as d"
                    in normalized_sql
                    and not observations["writer_committed"]
                ):

                    with closing(
                        get_connection(db_path)
                    ) as writer:

                        with writer:

                            writer.execute(
                                """
                                UPDATE valuations
                                SET valuation_cents = ?
                                WHERE property_id = ?
                                """,
                                (
                                    1_000_000_000,
                                    "hedges-avenue-22",
                                ),
                            )

                            writer.execute(
                                """
                                UPDATE debt_balances
                                SET debt_cents = ?
                                WHERE property_id = ?
                                """,
                                (
                                    700_000_000,
                                    "hedges-avenue-22",
                                ),
                            )

                            writer.execute(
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

                    observations["writer_committed"] = True

                return cursor

        def connection_factory(path):

            connection = sqlite3.connect(
                path,
                factory=ConcurrentTestConnection,
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            return connection

        with patch(
            "portfolio_financial_snapshots.get_connection",
            side_effect=connection_factory,
        ):

            original_snapshot = self.snapshot()

        self.assertTrue(
            observations["writer_committed"]
        )

        original_property = self.find_property(
            original_snapshot
        )

        # The original transaction must retain the
        # financial state that existed before the update.

        self.assertEqual(
            original_property["valuation"]["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            original_property["debt"]["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            original_property["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6500,
        )

        # A new transaction must see the committed update.

        updated_snapshot = self.snapshot()

        updated_property = self.find_property(
            updated_snapshot
        )

        self.assertEqual(
            updated_property["valuation"]["valuation_cents"],
            1_000_000_000,
        )

        self.assertEqual(
            updated_property["debt"]["debt_cents"],
            700_000_000,
        )

        self.assertEqual(
            updated_property["risk_threshold"][
                "ltv_threshold_bps"
            ],
            6000,
        )


if __name__ == "__main__":
    unittest.main()