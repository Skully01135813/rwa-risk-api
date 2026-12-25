import sqlite3
import tempfile
import unittest

from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from database import get_connection
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_snapshots import (
    get_property_financial_snapshot,
)


class TestFinancialSnapshots(unittest.TestCase):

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
            "financial_snapshots.get_business_date",
            return_value="2026-12-25",
        )

        self.mock_business_date = self.date_patcher.start()
        self.addCleanup(self.date_patcher.stop)

    def execute_sql(self, sql, parameters=()):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            with connection:

                connection.execute(sql, parameters)

    def get_snapshot(self):

        return get_property_financial_snapshot(
            self.property_id,
            self.db_path,
        )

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
                self.property_id,
                valuation_cents,
                currency,
                "Test Valuation",
                valuation_date,
                0.95,
            ),
        )

    def insert_debt(
        self,
        debt_cents,
        balance_date,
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
                self.property_id,
                debt_cents,
                currency,
                "Test Debt Statement",
                balance_date,
            ),
        )

    def insert_threshold(
        self,
        threshold_bps,
        effective_date,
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
                "Test Lending Policy",
                effective_date,
            ),
        )

    def test_complete_snapshot(self):

        snapshot = self.get_snapshot()

        self.assertIsNotNone(snapshot)

        self.assertEqual(
            set(snapshot.keys()),
            {
                "assessment_date",
                "property",
                "valuation",
                "debt",
                "risk_threshold",
            },
        )

        self.assertEqual(
            snapshot["valuation"]["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            snapshot["risk_threshold"]["ltv_threshold_bps"],
            6500,
        )

    def test_property_identity(self):

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["property"]["id"],
            self.property_id,
        )

        self.assertEqual(
            snapshot["property"]["name"],
            "22 Hedges Avenue",
        )

        self.assertEqual(
            snapshot["property"]["property_type"],
            "Residential",
        )

    def test_portfolio_identity(self):

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["property"]["portfolio_id"],
            "australian-property-fund",
        )

        self.assertEqual(
            snapshot["property"]["portfolio_name"],
            "Australian Property Fund",
        )

        self.assertEqual(
            snapshot["property"]["portfolio_currency"],
            "AUD",
        )

    def test_common_assessment_date(self):

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["assessment_date"],
            "2026-12-25",
        )

        self.mock_business_date.assert_called_once_with()

    def test_valuation_source_metadata(self):

        valuation = self.get_snapshot()["valuation"]

        self.assertEqual(
            valuation["source"],
            "Simulated Property Valuation",
        )

        self.assertEqual(
            valuation["valuation_date"],
            "2026-12-25",
        )

        self.assertEqual(valuation["confidence"], 0.95)
        self.assertEqual(valuation["currency"], "AUD")
        self.assertTrue(valuation["created_at"])

    def test_debt_source_metadata(self):

        debt = self.get_snapshot()["debt"]

        self.assertEqual(
            debt["source"],
            "Simulated Debt Statement",
        )

        self.assertEqual(
            debt["balance_date"],
            "2026-12-25",
        )

        self.assertEqual(debt["currency"], "AUD")
        self.assertTrue(debt["created_at"])

    def test_threshold_source_metadata(self):

        threshold = self.get_snapshot()["risk_threshold"]

        self.assertEqual(
            threshold["source"],
            "Simulated Lending Policy",
        )

        self.assertEqual(
            threshold["effective_date"],
            "2026-12-25",
        )

        self.assertTrue(threshold["created_at"])

    def test_missing_valuation(self):

        self.execute_sql(
            "DELETE FROM valuations WHERE property_id = ?",
            (self.property_id,),
        )

        snapshot = self.get_snapshot()

        self.assertIsNone(snapshot["valuation"])
        self.assertIsNotNone(snapshot["debt"])
        self.assertIsNotNone(snapshot["risk_threshold"])

    def test_missing_debt(self):

        self.execute_sql(
            "DELETE FROM debt_balances WHERE property_id = ?",
            (self.property_id,),
        )

        snapshot = self.get_snapshot()

        self.assertIsNone(snapshot["debt"])
        self.assertIsNotNone(snapshot["valuation"])
        self.assertIsNotNone(snapshot["risk_threshold"])

    def test_missing_threshold(self):

        self.execute_sql(
            "DELETE FROM risk_thresholds WHERE property_id = ?",
            (self.property_id,),
        )

        snapshot = self.get_snapshot()

        self.assertIsNone(snapshot["risk_threshold"])
        self.assertIsNotNone(snapshot["valuation"])
        self.assertIsNotNone(snapshot["debt"])

    def test_all_financial_records_missing(self):

        for table in (
            "valuations",
            "debt_balances",
            "risk_thresholds",
        ):

            self.execute_sql(
                f"DELETE FROM {table} WHERE property_id = ?",
                (self.property_id,),
            )

        snapshot = self.get_snapshot()

        self.assertIsNotNone(snapshot["property"])
        self.assertIsNone(snapshot["valuation"])
        self.assertIsNone(snapshot["debt"])
        self.assertIsNone(snapshot["risk_threshold"])

    def test_explicit_zero_debt(self):

        self.insert_debt(
            0,
            "2026-12-25",
        )

        snapshot = self.get_snapshot()

        self.assertIsNotNone(snapshot["debt"])

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            0,
        )

    def test_explicit_zero_valuation(self):

        self.insert_valuation(
            0,
            "2026-12-25",
        )

        snapshot = self.get_snapshot()

        self.assertIsNotNone(snapshot["valuation"])

        self.assertEqual(
            snapshot["valuation"]["valuation_cents"],
            0,
        )

    def test_future_valuation_excluded(self):

        self.insert_valuation(
            1_100_000_000,
            "2027-01-01",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["valuation"]["valuation_cents"],
            950_000_000,
        )

    def test_future_debt_excluded(self):

        self.insert_debt(
            800_000_000,
            "2027-01-01",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            650_000_000,
        )

    def test_future_threshold_excluded(self):

        self.insert_threshold(
            5000,
            "2027-01-01",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["risk_threshold"]["ltv_threshold_bps"],
            6500,
        )

    def test_same_date_latest_records_selected(self):

        self.insert_valuation(
            960_000_000,
            "2026-12-25",
        )

        self.insert_debt(
            625_000_000,
            "2026-12-25",
        )

        self.insert_threshold(
            6000,
            "2026-12-25",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["valuation"]["valuation_cents"],
            960_000_000,
        )

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            625_000_000,
        )

        self.assertEqual(
            snapshot["risk_threshold"]["ltv_threshold_bps"],
            6000,
        )

    def test_valuation_currency_mismatch_preserved(self):

        self.insert_valuation(
            950_000_000,
            "2026-12-25",
            currency="USD",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["property"]["portfolio_currency"],
            "AUD",
        )

        self.assertEqual(
            snapshot["valuation"]["currency"],
            "USD",
        )

    def test_debt_currency_mismatch_preserved(self):

        self.insert_debt(
            650_000_000,
            "2026-12-25",
            currency="USD",
        )

        snapshot = self.get_snapshot()

        self.assertEqual(
            snapshot["valuation"]["currency"],
            "AUD",
        )

        self.assertEqual(
            snapshot["debt"]["currency"],
            "USD",
        )

    def test_unknown_property(self):

        snapshot = get_property_financial_snapshot(
            "unknown-property",
            self.db_path,
        )

        self.assertIsNone(snapshot)

    def test_property_isolation(self):

        snapshot = get_property_financial_snapshot(
            "harbour-commercial-centre",
            self.db_path,
        )

        self.assertEqual(
            snapshot["property"]["id"],
            "harbour-commercial-centre",
        )

        self.assertEqual(
            snapshot["valuation"]["valuation_cents"],
            800_000_000,
        )

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            400_000_000,
        )

        self.assertEqual(
            snapshot["risk_threshold"]["ltv_threshold_bps"],
            6500,
        )

    def test_single_database_connection(self):

        with patch(
            "financial_snapshots.get_connection",
            wraps=get_connection,
        ) as mock_connection:

            snapshot = self.get_snapshot()

            self.assertIsNotNone(snapshot)

            mock_connection.assert_called_once_with(
                self.db_path
            )

    def test_read_only_transaction_enforced(self):

        test_case = self
        write_blocked = []

        class ReadOnlyTestConnection(sqlite3.Connection):

            def execute(self, sql, parameters=()):

                cursor = super().execute(
                    sql,
                    parameters,
                )

                if sql.strip().upper() == "BEGIN":

                    query_only = super().execute(
                        "PRAGMA query_only"
                    ).fetchone()[0]

                    test_case.assertEqual(query_only, 1)

                    with test_case.assertRaises(
                        sqlite3.OperationalError
                    ):

                        super().execute(
                            """
                            UPDATE debt_balances
                            SET debt_cents = 0
                            WHERE property_id = ?
                            """,
                            (test_case.property_id,),
                        )

                    write_blocked.append(True)

                return cursor

        def create_test_connection(db_path):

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
            "financial_snapshots.get_connection",
            side_effect=create_test_connection,
        ):

            snapshot = self.get_snapshot()

        self.assertEqual(write_blocked, [True])

        self.assertEqual(
            snapshot["debt"]["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            self.get_snapshot()["debt"]["debt_cents"],
            650_000_000,
        )

    def test_concurrent_database_update_consistency(self):

        with closing(
            get_connection(self.db_path)
        ) as connection:

            journal_mode = connection.execute(
                "PRAGMA journal_mode = WAL"
            ).fetchone()[0]

            self.assertEqual(
                journal_mode.lower(),
                "wal",
            )

        test_case = self
        update_committed = []

        class ConcurrentTestConnection(sqlite3.Connection):

            def execute(self, sql, parameters=()):

                cursor = super().execute(
                    sql,
                    parameters,
                )

                normalized_sql = " ".join(
                    sql.lower().split()
                )

                if (
                    "from debt_balances" in normalized_sql
                    and not update_committed
                ):

                    with closing(
                        get_connection(test_case.db_path)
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
                                    test_case.property_id,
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
                                    test_case.property_id,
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
                                    test_case.property_id,
                                ),
                            )

                    update_committed.append(True)

                return cursor

        def create_test_connection(db_path):

            connection = sqlite3.connect(
                db_path,
                factory=ConcurrentTestConnection,
            )

            connection.row_factory = sqlite3.Row

            connection.execute(
                "PRAGMA foreign_keys = ON"
            )

            return connection

        with patch(
            "financial_snapshots.get_connection",
            side_effect=create_test_connection,
        ):

            original_snapshot = self.get_snapshot()

        self.assertEqual(update_committed, [True])

        self.assertEqual(
            original_snapshot["valuation"]["valuation_cents"],
            950_000_000,
        )

        self.assertEqual(
            original_snapshot["debt"]["debt_cents"],
            650_000_000,
        )

        self.assertEqual(
            original_snapshot["risk_threshold"]["ltv_threshold_bps"],
            6500,
        )

        updated_snapshot = self.get_snapshot()

        self.assertEqual(
            updated_snapshot["valuation"]["valuation_cents"],
            1_000_000_000,
        )

        self.assertEqual(
            updated_snapshot["debt"]["debt_cents"],
            700_000_000,
        )

        self.assertEqual(
            updated_snapshot["risk_threshold"]["ltv_threshold_bps"],
            6000,
        )


if __name__ == "__main__":
    unittest.main()