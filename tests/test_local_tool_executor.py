import json
import sqlite3
import tempfile
import unittest

from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from property_risk_assessment import assess_property_risk

from ai_intelligence.local_tool_executor import (
    LocalToolExecutor,
    execute_local_tool,
    serialize_financial_response,
    serialize_financial_value,
)

from ai_intelligence.tool_executor import ToolExecutionError


MODULE = "ai_intelligence.local_tool_executor"

PORTFOLIO_ID = "australian-property-fund"
PROPERTY_ID = "hedges-avenue-22"
ASSESSMENT_DATE = "2026-12-26"


class TestLocalToolExecutor(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = Path(self.temp_dir.name) / "test_assets.db"

        seed_database(self.db_path)
        seed_leverage_data(self.db_path)

        for module in (
            "financial_snapshots",
            "portfolio_financial_snapshots",
        ):
            date_patch = patch(
                f"{module}.get_business_date",
                return_value=ASSESSMENT_DATE,
            )
            date_patch.start()
            self.addCleanup(date_patch.stop)

        self.executor = LocalToolExecutor(self.db_path)

    def assert_failure(self, result, error_code):
        self.assertFalse(result["success"])
        self.assertIsNone(result["data"])
        self.assertEqual(result["error"]["code"], error_code)
        self.assertTrue(
            result["error"]["human_review_required"]
        )

    # --------------------------------------------------
    # Successful financial retrieval
    # --------------------------------------------------

    def test_list_portfolios(self):
        result = self.executor("list_portfolios", {})

        self.assertTrue(result["success"])
        self.assertIsNone(result["error"])
        self.assertEqual(len(result["data"]), 1)
        self.assertEqual(
            result["data"][0]["id"], PORTFOLIO_ID
        )

    def test_list_properties(self):
        result = self.executor(
            "list_properties",
            {"portfolio_id": PORTFOLIO_ID},
        )

        self.assertTrue(result["success"])
        self.assertEqual(len(result["data"]), 3)

        for property_record in result["data"]:
            self.assertEqual(
                property_record["portfolio_id"],
                PORTFOLIO_ID,
            )

    def test_portfolio_risk(self):
        result = self.executor(
            "get_portfolio_risk",
            {"portfolio_id": PORTFOLIO_ID},
        )

        self.assertTrue(result["success"])

        data = result["data"]

        self.assertEqual(data["portfolio_id"], PORTFOLIO_ID)
        self.assertEqual(data["currency"], "AUD")
        self.assertEqual(data["property_count"], 3)
        self.assertEqual(
            data["total_valuation_cents"], 2500000000
        )
        self.assertEqual(
            data["total_debt_cents"], 1350000000
        )
        self.assertEqual(
            data["total_equity_cents"], 1150000000
        )
        self.assertEqual(
            data["aggregate_ltv_percentage"], "54.00"
        )
        self.assertEqual(data["threshold_breach_count"], 1)
        self.assertTrue(data["human_review_required"])

    def test_property_risk(self):
        result = self.executor(
            "get_property_risk",
            {"property_id": PROPERTY_ID},
        )

        self.assertTrue(result["success"])

        data = result["data"]

        self.assertEqual(data["property_id"], PROPERTY_ID)
        self.assertEqual(data["valuation_cents"], 950000000)
        self.assertEqual(data["debt_cents"], 650000000)
        self.assertEqual(data["equity_cents"], 300000000)
        self.assertEqual(data["ltv_percentage"], "68.42")
        self.assertEqual(
            data["ltv_threshold_percentage"], "65.00"
        )
        self.assertEqual(
            data["threshold_deviation_percentage_points"],
            "3.42",
        )
        self.assertTrue(data["threshold_breached"])
        self.assertTrue(data["human_review_required"])

    def test_property_provenance_preserved(self):
        result = self.executor(
            "get_property_risk",
            {"property_id": PROPERTY_ID},
        )

        self.assertTrue(result["success"])

        provenance = result["data"]["provenance"]

        self.assertEqual(
            provenance["valuation"]["source"],
            "Simulated Property Valuation",
        )
        self.assertEqual(
            provenance["debt"]["source"],
            "Simulated Debt Statement",
        )
        self.assertEqual(
            provenance["risk_threshold"]["source"],
            "Simulated Lending Policy",
        )

    # --------------------------------------------------
    # Tool and argument validation
    # --------------------------------------------------

    def test_unknown_tool_rejected(self):
        result = self.executor("transfer_funds", {})

        self.assert_failure(result, "UNKNOWN_TOOL")
        self.assertIsNone(result["tool"])

    def test_missing_required_argument(self):
        result = self.executor("get_property_risk", {})

        self.assert_failure(result, "INVALID_ARGUMENTS")

    def test_unexpected_argument_rejected(self):
        result = self.executor(
            "get_property_risk",
            {
                "property_id": PROPERTY_ID,
                "override_threshold": 90,
            },
        )

        self.assert_failure(result, "INVALID_ARGUMENTS")

    def test_unexpected_discovery_argument(self):
        result = self.executor(
            "list_portfolios",
            {"include_private_data": True},
        )

        self.assert_failure(result, "INVALID_ARGUMENTS")

    def test_invalid_identifier_rejected(self):
        result = self.executor(
            "get_property_risk",
            {"property_id": "hedges-avenue-22 OR 1=1"},
        )

        self.assert_failure(result, "INVALID_IDENTIFIER")

    def test_invalid_identifier_variants(self):
        identifiers = [
            "",
            " ",
            "../assets.db",
            "property/name",
            "property;name",
            "property'name",
            "a" * 129,
        ]

        for identifier in identifiers:
            with self.subTest(identifier=identifier):
                result = self.executor(
                    "get_property_risk",
                    {"property_id": identifier},
                )

                self.assert_failure(
                    result, "INVALID_IDENTIFIER"
                )

    def test_invalid_request_prevents_retrieval(self):
        with patch(
            f"{MODULE}.retrieve_local_financial_data"
        ) as retrieve:
            result = self.executor(
                "get_property_risk",
                {"property_id": "invalid identifier"},
            )

        self.assert_failure(result, "INVALID_IDENTIFIER")
        retrieve.assert_not_called()

    # --------------------------------------------------
    # Unknown assets
    # --------------------------------------------------

    def test_unknown_property(self):
        result = self.executor(
            "get_property_risk",
            {"property_id": "nonexistent-property"},
        )

        self.assert_failure(result, "ASSET_NOT_FOUND")

    def test_unknown_portfolio(self):
        result = self.executor(
            "get_portfolio_risk",
            {"portfolio_id": "nonexistent-portfolio"},
        )

        self.assert_failure(result, "ASSET_NOT_FOUND")

    def test_unknown_portfolio_property_discovery(self):
        result = self.executor(
            "list_properties",
            {"portfolio_id": "nonexistent-portfolio"},
        )

        self.assert_failure(result, "ASSET_NOT_FOUND")

    # --------------------------------------------------
    # Database failure handling
    # --------------------------------------------------

    def test_missing_database(self):
        missing_path = (
            Path(self.temp_dir.name) / "missing.db"
        )

        result = execute_local_tool(
            "list_portfolios",
            {},
            db_path=missing_path,
        )

        self.assert_failure(
            result, "FINANCIAL_DATA_UNAVAILABLE"
        )
        self.assertFalse(missing_path.exists())

    def test_directory_is_not_database(self):
        result = execute_local_tool(
            "list_portfolios",
            {},
            db_path=Path(self.temp_dir.name),
        )

        self.assert_failure(
            result, "FINANCIAL_DATA_UNAVAILABLE"
        )

    def test_corrupted_database(self):
        corrupt_path = (
            Path(self.temp_dir.name) / "corrupt.db"
        )

        corrupt_path.write_bytes(b"not a sqlite database")

        with self.assertLogs(MODULE, level="ERROR"):
            result = execute_local_tool(
                "list_portfolios",
                {},
                db_path=corrupt_path,
            )

        self.assert_failure(
            result, "FINANCIAL_EXECUTION_FAILED"
        )

    def test_database_without_required_tables(self):
        empty_path = (
            Path(self.temp_dir.name) / "empty.db"
        )

        connection = sqlite3.connect(empty_path)
        connection.close()

        with self.assertLogs(MODULE, level="ERROR"):
            result = execute_local_tool(
                "list_portfolios",
                {},
                db_path=empty_path,
            )

        self.assert_failure(
            result, "FINANCIAL_EXECUTION_FAILED"
        )

    def test_internal_exception_is_sanitized(self):
        private_detail = "private-internal-database-detail"

        with patch(
            f"{MODULE}.list_portfolios",
            side_effect=RuntimeError(private_detail),
        ):
            with self.assertLogs(
                MODULE, level="ERROR"
            ) as logs:
                result = self.executor(
                    "list_portfolios", {}
                )

        self.assert_failure(
            result, "FINANCIAL_EXECUTION_FAILED"
        )

        self.assertNotIn(
            private_detail, json.dumps(result)
        )
        self.assertNotIn(
            private_detail, "\n".join(logs.output)
        )

    # --------------------------------------------------
    # Financial integrity and identity
    # --------------------------------------------------

    def test_inconsistent_equity_rejected(self):
        assessment = assess_property_risk(
            PROPERTY_ID, self.db_path
        )

        assessment["equity_cents"] = 999999999

        with patch(
            f"{MODULE}.assess_property_risk",
            return_value=assessment,
        ):
            result = self.executor(
                "get_property_risk",
                {"property_id": PROPERTY_ID},
            )

        self.assert_failure(
            result, "RESPONSE_VALIDATION_FAILED"
        )

    def test_inconsistent_ltv_rejected(self):
        assessment = assess_property_risk(
            PROPERTY_ID, self.db_path
        )

        assessment["ltv_percentage"] = Decimal("10.00")

        with patch(
            f"{MODULE}.assess_property_risk",
            return_value=assessment,
        ):
            result = self.executor(
                "get_property_risk",
                {"property_id": PROPERTY_ID},
            )

        self.assert_failure(
            result, "RESPONSE_VALIDATION_FAILED"
        )

    def test_suppressed_human_review_rejected(self):
        assessment = assess_property_risk(
            PROPERTY_ID, self.db_path
        )

        assessment["human_review_required"] = False

        with patch(
            f"{MODULE}.assess_property_risk",
            return_value=assessment,
        ):
            result = self.executor(
                "get_property_risk",
                {"property_id": PROPERTY_ID},
            )

        self.assert_failure(
            result, "RESPONSE_VALIDATION_FAILED"
        )

    def test_wrong_property_identity_rejected(self):
        assessment = assess_property_risk(
            "harbour-commercial-centre",
            self.db_path,
        )

        with patch(
            f"{MODULE}.assess_property_risk",
            return_value=assessment,
        ):
            result = self.executor(
                "get_property_risk",
                {"property_id": PROPERTY_ID},
            )

        self.assertFalse(result["success"])
        self.assertIsNone(result["data"])
        self.assertTrue(
            result["error"]["human_review_required"]
        )

    def test_invalid_response_structure_rejected(self):
        with patch(
            f"{MODULE}.list_portfolios",
            return_value={"unexpected": "structure"},
        ):
            result = self.executor("list_portfolios", {})

        self.assert_failure(
            result, "RESPONSE_VALIDATION_FAILED"
        )

    # --------------------------------------------------
    # Serialization and response limits
    # --------------------------------------------------

    def test_decimal_precision_preserved(self):
        self.assertEqual(
            serialize_financial_value(Decimal("54.00")),
            "54.00",
        )

        self.assertEqual(
            serialize_financial_value(Decimal("68.42")),
            "68.42",
        )

    def test_nonfinite_decimal_rejected(self):
        for value in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    serialize_financial_value(
                        Decimal(value)
                    )

    def test_unsupported_value_rejected(self):
        with self.assertRaises(TypeError):
            serialize_financial_value(object())

    def test_financial_response_serialization(self):
        body = serialize_financial_response(
            {
                "valuation_cents": 950000000,
                "ltv_percentage": Decimal("68.42"),
            }
        )

        self.assertIsInstance(body, bytes)

        decoded = json.loads(body)

        self.assertEqual(
            decoded["valuation_cents"], 950000000
        )
        self.assertEqual(
            decoded["ltv_percentage"], "68.42"
        )

    def test_nonfinite_float_response_rejected(self):
        with self.assertRaises(ToolExecutionError):
            serialize_financial_response(
                {"value": float("nan")}
            )

    def test_nonfinite_decimal_response_rejected(self):
        with self.assertRaises(ToolExecutionError):
            serialize_financial_response(
                {"value": Decimal("Infinity")}
            )

    def test_oversized_response_rejected(self):
        with patch(f"{MODULE}.MAX_RESPONSE_BYTES", 10):
            result = self.executor("list_portfolios", {})

        self.assert_failure(result, "RESPONSE_TOO_LARGE")

    # --------------------------------------------------
    # Database isolation and executor integration
    # --------------------------------------------------

    def test_successful_reads_do_not_modify_database(self):
        before = self.db_path.read_bytes()

        requests = [
            ("list_portfolios", {}),
            (
                "list_properties",
                {"portfolio_id": PORTFOLIO_ID},
            ),
            (
                "get_portfolio_risk",
                {"portfolio_id": PORTFOLIO_ID},
            ),
            (
                "get_property_risk",
                {"property_id": PROPERTY_ID},
            ),
        ]

        for tool_name, arguments in requests:
            result = self.executor(tool_name, arguments)
            self.assertTrue(result["success"])

        after = self.db_path.read_bytes()

        self.assertEqual(before, after)

    def test_executor_uses_bound_database(self):
        missing_path = (
            Path(self.temp_dir.name) / "isolated.db"
        )

        isolated_executor = LocalToolExecutor(
            missing_path
        )

        result = isolated_executor("list_portfolios", {})

        self.assert_failure(
            result, "FINANCIAL_DATA_UNAVAILABLE"
        )

        self.assertFalse(missing_path.exists())

        valid_result = self.executor(
            "list_portfolios", {}
        )

        self.assertTrue(valid_result["success"])

    def test_callable_matches_direct_execution(self):
        arguments = {"property_id": PROPERTY_ID}

        callable_result = self.executor(
            "get_property_risk", arguments
        )

        direct_result = execute_local_tool(
            "get_property_risk",
            arguments,
            db_path=self.db_path,
        )

        self.assertEqual(callable_result, direct_result)


if __name__ == "__main__":
    unittest.main()