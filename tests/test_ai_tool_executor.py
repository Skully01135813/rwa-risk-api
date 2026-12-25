"""Automated safety tests for controlled AI tool execution."""

import copy
import json
import tempfile
import unittest

from email.message import Message
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError, URLError

from ai_intelligence import tool_executor as executor

from database import initialize_database
from seed_data import seed_database
from seed_leverage_data import seed_leverage_data

from financial_models import (
    PortfolioRiskResponse,
    PropertyRiskResponse,
)

from portfolio_risk_assessment import assess_portfolio_risk
from property_risk_assessment import assess_property_risk


PORTFOLIO_ID = "australian-property-fund"
PROPERTY_ID = "hedges-avenue-22"

PORTFOLIO_ARGUMENTS = {
    "portfolio_id": PORTFOLIO_ID,
}

PROPERTY_ARGUMENTS = {
    "property_id": PROPERTY_ID,
}


class ToolExecutorTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        temporary_directory = tempfile.TemporaryDirectory()

        cls.addClassCleanup(
            temporary_directory.cleanup
        )

        db_path = (
            Path(temporary_directory.name)
            / "executor-tests.db"
        )

        initialize_database(db_path)
        seed_database(db_path)
        seed_leverage_data(db_path)

        with patch(
            "financial_snapshots.get_business_date",
            return_value="2026-12-26",
        ), patch(
            "portfolio_financial_snapshots.get_business_date",
            return_value="2026-12-26",
        ):
            cls.property_data = (
                PropertyRiskResponse.model_validate(
                    assess_property_risk(
                        PROPERTY_ID,
                        db_path,
                    )
                ).model_dump(mode="json")
            )

            cls.portfolio_data = (
                PortfolioRiskResponse.model_validate(
                    assess_portfolio_risk(
                        PORTFOLIO_ID,
                        db_path,
                    )
                ).model_dump(mode="json")
            )

        cls.portfolios = [
            {
                "id": PORTFOLIO_ID,
                "name": "Australian Property Fund",
                "currency": "AUD",
                "created_at": "2026-12-25 00:00:00",
            }
        ]

        cls.properties = [
            {
                "id": PROPERTY_ID,
                "portfolio_id": PORTFOLIO_ID,
                "name": "22 Hedges Avenue",
                "address": "22 Hedges Avenue",
                "property_type": "Residential",
                "created_at": "2026-12-25 00:00:00",
            }
        ]

    def execute_with_data(self, tool, arguments, data):
        body = json.dumps(data).encode("utf-8")

        with patch.object(
            executor,
            "request_financial_data",
            return_value=body,
        ):
            return executor.execute_tool(
                tool,
                arguments,
            )

    def assert_failure(self, result, code):
        self.assertIs(result["success"], False)
        self.assertIsNone(result["data"])
        self.assertEqual(result["error"]["code"], code)
        self.assertIs(
            result["error"]["human_review_required"],
            True,
        )

    def assert_rejected_before_http(
        self,
        tool,
        arguments,
        code,
    ):
        with patch.object(
            executor,
            "request_financial_data",
        ) as request:
            result = executor.execute_tool(
                tool,
                arguments,
            )

            self.assert_failure(result, code)
            request.assert_not_called()

    def test_unknown_tool_rejected(self):
        self.assert_rejected_before_http(
            "execute_sql",
            {},
            "UNKNOWN_TOOL",
        )

    def test_non_string_tool_rejected(self):
        self.assert_rejected_before_http(
            None,
            {},
            "UNKNOWN_TOOL",
        )

    def test_case_sensitive_tool_names(self):
        self.assert_rejected_before_http(
            "LIST_PORTFOLIOS",
            {},
            "UNKNOWN_TOOL",
        )

    def test_write_operations_rejected(self):
        for tool in (
            "update_property",
            "delete_portfolio",
            "transfer_funds",
            "sign_transaction",
        ):
            with self.subTest(tool=tool):
                self.assert_rejected_before_http(
                    tool,
                    {},
                    "UNKNOWN_TOOL",
                )

    def test_missing_argument_rejected(self):
        self.assert_rejected_before_http(
            "get_property_risk",
            {},
            "INVALID_ARGUMENTS",
        )

    def test_extra_argument_rejected(self):
        self.assert_rejected_before_http(
            "get_property_risk",
            {
                "property_id": PROPERTY_ID,
                "url": "http://example.com",
            },
            "INVALID_ARGUMENTS",
        )

    def test_discovery_arguments_rejected(self):
        self.assert_rejected_before_http(
            "list_portfolios",
            {"unexpected": True},
            "INVALID_ARGUMENTS",
        )

    def test_non_object_arguments_rejected(self):
        for arguments in (None, [], "{}", 123):
            with self.subTest(arguments=arguments):
                self.assert_rejected_before_http(
                    "list_portfolios",
                    arguments,
                    "INVALID_ARGUMENTS",
                )

    def test_invalid_identifier_types(self):
        for value in (None, 123, True, [], {}):
            with self.subTest(value=value):
                self.assert_rejected_before_http(
                    "get_property_risk",
                    {"property_id": value},
                    "INVALID_IDENTIFIER",
                )

    def test_malicious_identifiers_rejected(self):
        identifiers = (
            "../admin",
            "https://example.com",
            "asset?admin=true",
            "asset#fragment",
            "%2e%2e",
            "asset/other",
            "asset\\other",
            "asset name",
            " asset",
            "",
            "-asset",
            "_asset",
            "a" * 129,
        )

        for identifier in identifiers:
            with self.subTest(identifier=identifier):
                self.assert_rejected_before_http(
                    "get_property_risk",
                    {"property_id": identifier},
                    "INVALID_IDENTIFIER",
                )

    def test_maximum_identifier_length(self):
        identifier = "a" * 128

        self.assertEqual(
            executor.build_tool_path(
                "get_property_risk",
                {"property_id": identifier},
            ),
            f"/properties/{identifier}/risk",
        )

    def test_approved_paths(self):
        cases = (
            (
                "list_portfolios",
                {},
                "/portfolios",
            ),
            (
                "list_properties",
                PORTFOLIO_ARGUMENTS,
                f"/portfolios/{PORTFOLIO_ID}/properties",
            ),
            (
                "get_portfolio_risk",
                PORTFOLIO_ARGUMENTS,
                f"/portfolios/{PORTFOLIO_ID}/risk",
            ),
            (
                "get_property_risk",
                PROPERTY_ARGUMENTS,
                f"/properties/{PROPERTY_ID}/risk",
            ),
        )

        for tool, arguments, expected in cases:
            with self.subTest(tool=tool):
                self.assertEqual(
                    executor.build_tool_path(
                        tool,
                        arguments,
                    ),
                    expected,
                )

    def test_portfolio_discovery_success(self):
        result = self.execute_with_data(
            "list_portfolios",
            {},
            self.portfolios,
        )

        self.assertIs(result["success"], True)
        self.assertIsNone(result["error"])
        self.assertEqual(
            result["data"],
            self.portfolios,
        )

    def test_property_discovery_success(self):
        result = self.execute_with_data(
            "list_properties",
            PORTFOLIO_ARGUMENTS,
            self.properties,
        )

        self.assertIs(result["success"], True)
        self.assertEqual(
            result["data"],
            self.properties,
        )

    def test_empty_portfolio_discovery(self):
        result = self.execute_with_data(
            "list_portfolios",
            {},
            [],
        )

        self.assertIs(result["success"], True)
        self.assertEqual(result["data"], [])

    def test_property_risk_success(self):
        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            self.property_data,
        )

        self.assertIs(result["success"], True)
        self.assertEqual(
            result["data"],
            self.property_data,
        )

    def test_portfolio_risk_success(self):
        result = self.execute_with_data(
            "get_portfolio_risk",
            PORTFOLIO_ARGUMENTS,
            self.portfolio_data,
        )

        self.assertIs(result["success"], True)
        self.assertEqual(
            result["data"],
            self.portfolio_data,
        )

    def test_property_financial_precision(self):
        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            self.property_data,
        )

        self.assertIs(result["success"], True)

        data = result["data"]

        self.assertEqual(
            data["valuation_cents"],
            950000000,
        )
        self.assertEqual(
            data["ltv_percentage"],
            "68.42",
        )
        self.assertEqual(
            data["threshold_deviation_percentage_points"],
            "3.42",
        )

    def test_portfolio_financial_precision(self):
        result = self.execute_with_data(
            "get_portfolio_risk",
            PORTFOLIO_ARGUMENTS,
            self.portfolio_data,
        )

        self.assertIs(result["success"], True)

        data = result["data"]

        self.assertEqual(
            data["total_valuation_cents"],
            2500000000,
        )
        self.assertEqual(
            data["total_debt_cents"],
            1350000000,
        )
        self.assertEqual(
            data["total_equity_cents"],
            1150000000,
        )
        self.assertEqual(
            data["aggregate_ltv_percentage"],
            "54.00",
        )

    def test_human_review_preserved(self):
        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            self.property_data,
        )

        self.assertIs(result["success"], True)
        self.assertIs(
            result["data"]["human_review_required"],
            True,
        )
        self.assertIs(
            result["data"]["threshold_breached"],
            True,
        )

    def test_provenance_preserved(self):
        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            self.property_data,
        )

        self.assertIs(result["success"], True)
        self.assertEqual(
            result["data"]["provenance"],
            self.property_data["provenance"],
        )

    def test_incorrect_equity_rejected(self):
        data = copy.deepcopy(self.property_data)
        data["equity_cents"] += 1

        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            data,
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_incorrect_ltv_rejected(self):
        data = copy.deepcopy(self.property_data)
        data["ltv_percentage"] = "40.00"

        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            data,
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_incorrect_portfolio_total_rejected(self):
        data = copy.deepcopy(self.portfolio_data)
        data["total_valuation_cents"] += 1

        result = self.execute_with_data(
            "get_portfolio_risk",
            PORTFOLIO_ARGUMENTS,
            data,
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_modified_provenance_rejected(self):
        data = copy.deepcopy(self.property_data)

        data["provenance"]["valuation"][
            "valuation_cents"
        ] += 1

        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            data,
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_suppressed_review_rejected(self):
        data = copy.deepcopy(self.property_data)
        data["human_review_required"] = False

        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            data,
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_property_identity_mismatch(self):
        result = self.execute_with_data(
            "get_property_risk",
            {"property_id": "another-property"},
            self.property_data,
        )

        self.assert_failure(
            result,
            "RESPONSE_IDENTITY_MISMATCH",
        )

    def test_portfolio_identity_mismatch(self):
        result = self.execute_with_data(
            "get_portfolio_risk",
            {"portfolio_id": "another-portfolio"},
            self.portfolio_data,
        )

        self.assert_failure(
            result,
            "RESPONSE_IDENTITY_MISMATCH",
        )

    def test_property_membership_mismatch(self):
        result = self.execute_with_data(
            "list_properties",
            {"portfolio_id": "another-portfolio"},
            self.properties,
        )

        self.assert_failure(
            result,
            "RESPONSE_IDENTITY_MISMATCH",
        )

    def test_malformed_json_rejected(self):
        with patch.object(
            executor,
            "request_financial_data",
            return_value=b"{invalid",
        ):
            result = executor.execute_tool(
                "list_portfolios",
                {},
            )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_duplicate_json_keys_rejected(self):
        body = b'[{"id":"first","id":"second"}]'

        with patch.object(
            executor,
            "request_financial_data",
            return_value=body,
        ):
            result = executor.execute_tool(
                "list_portfolios",
                {},
            )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_nonfinite_json_rejected(self):
        for body in (b"NaN", b"Infinity", b"-Infinity"):
            with self.subTest(body=body):
                with patch.object(
                    executor,
                    "request_financial_data",
                    return_value=body,
                ):
                    result = executor.execute_tool(
                        "list_portfolios",
                        {},
                    )

                self.assert_failure(
                    result,
                    "RESPONSE_VALIDATION_FAILED",
                )

    def test_wrong_response_shape_rejected(self):
        result = self.execute_with_data(
            "list_portfolios",
            {},
            {"unexpected": "object"},
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_missing_response_fields_rejected(self):
        result = self.execute_with_data(
            "get_property_risk",
            PROPERTY_ARGUMENTS,
            {"property_id": PROPERTY_ID},
        )

        self.assert_failure(
            result,
            "RESPONSE_VALIDATION_FAILED",
        )

    def test_controlled_error_does_not_leak_data(self):
        with patch.object(
            executor,
            "request_financial_data",
            side_effect=executor.ToolExecutionError(
                "API_UNAVAILABLE",
                "The financial API is unavailable.",
            ),
        ):
            result = executor.execute_tool(
                "list_portfolios",
                {},
            )

        self.assert_failure(
            result,
            "API_UNAVAILABLE",
        )


class HTTPTransportTests(unittest.TestCase):

    def mock_response(
        self,
        body=b"[]",
        status=200,
        content_type="application/json",
    ):
        opener = MagicMock()

        response = (
            opener.open.return_value
            .__enter__.return_value
        )

        response.status = status
        response.headers = Message()

        response.headers["Content-Type"] = (
            content_type
        )

        response.read.return_value = body

        return opener, response

    def test_fixed_destination_and_get_method(self):
        opener, response = self.mock_response()

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            body = executor.request_financial_data(
                "/portfolios"
            )

        request = opener.open.call_args.args[0]

        self.assertEqual(
            request.full_url,
            "http://127.0.0.1:8000/portfolios",
        )
        self.assertEqual(request.get_method(), "GET")
        self.assertIsNone(request.data)
        self.assertEqual(
            request.get_header("Accept"),
            "application/json",
        )
        self.assertEqual(body, b"[]")

    def test_request_timeout(self):
        opener, response = self.mock_response()

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            executor.request_financial_data(
                "/portfolios"
            )

        self.assertEqual(
            opener.open.call_args.kwargs["timeout"],
            10,
        )

    def test_response_read_is_bounded(self):
        opener, response = self.mock_response()

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            executor.request_financial_data(
                "/portfolios"
            )

        response.read.assert_called_once_with(
            executor.MAX_RESPONSE_BYTES + 1
        )

    def test_oversized_response_rejected(self):
        opener, response = self.mock_response(
            body=b"x" * (
                executor.MAX_RESPONSE_BYTES + 1
            )
        )

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            with self.assertRaises(
                executor.ToolExecutionError
            ) as context:
                executor.request_financial_data(
                    "/portfolios"
                )

        self.assertEqual(
            context.exception.code,
            "RESPONSE_TOO_LARGE",
        )

    def test_non_json_response_rejected(self):
        opener, response = self.mock_response(
            content_type="text/html"
        )

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            with self.assertRaises(
                executor.ToolExecutionError
            ) as context:
                executor.request_financial_data(
                    "/portfolios"
                )

        self.assertEqual(
            context.exception.code,
            "INVALID_API_RESPONSE",
        )

    def test_unexpected_success_status_rejected(self):
        opener, response = self.mock_response(
            status=201
        )

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            with self.assertRaises(
                executor.ToolExecutionError
            ) as context:
                executor.request_financial_data(
                    "/portfolios"
                )

        self.assertEqual(
            context.exception.code,
            "UNEXPECTED_API_RESPONSE",
        )

    def test_http_errors_are_controlled(self):
        cases = (
            (404, "ASSET_NOT_FOUND"),
            (500, "FINANCIAL_API_ERROR"),
            (403, "API_REQUEST_FAILED"),
            (302, "API_REQUEST_FAILED"),
        )

        for status, expected in cases:
            with self.subTest(status=status):
                opener = MagicMock()

                opener.open.side_effect = HTTPError(
                    "http://127.0.0.1:8000/portfolios",
                    status,
                    "HTTP error",
                    Message(),
                    None,
                )

                with patch.object(
                    executor,
                    "build_opener",
                    return_value=opener,
                ):
                    with self.assertRaises(
                        executor.ToolExecutionError
                    ) as context:
                        executor.request_financial_data(
                            "/portfolios"
                        )

                self.assertEqual(
                    context.exception.code,
                    expected,
                )

    def test_connection_failure_is_controlled(self):
        opener = MagicMock()

        opener.open.side_effect = URLError(
            "Connection refused"
        )

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            result = executor.execute_tool(
                "list_portfolios",
                {},
            )

        self.assertIs(result["success"], False)
        self.assertIsNone(result["data"])
        self.assertEqual(
            result["error"]["code"],
            "API_UNAVAILABLE",
        )

    def test_timeout_is_controlled(self):
        opener = MagicMock()

        opener.open.side_effect = TimeoutError(
            "Request timed out"
        )

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ):
            result = executor.execute_tool(
                "list_portfolios",
                {},
            )

        self.assertIs(result["success"], False)
        self.assertEqual(
            result["error"]["code"],
            "API_UNAVAILABLE",
        )

    def test_redirect_handler_rejects_redirects(self):
        handler = executor.NoRedirectHandler()

        result = handler.redirect_request(
            None,
            None,
            302,
            "Redirect",
            Message(),
            "http://example.com",
        )

        self.assertIsNone(result)

    def test_proxy_and_redirect_safeguards(self):
        opener, response = self.mock_response()

        with patch.object(
            executor,
            "build_opener",
            return_value=opener,
        ) as builder:
            executor.request_financial_data(
                "/portfolios"
            )

        handlers = builder.call_args.args

        self.assertIsInstance(
            handlers[0],
            executor.ProxyHandler,
        )
        self.assertEqual(handlers[0].proxies, {})

        self.assertIsInstance(
            handlers[1],
            executor.NoRedirectHandler,
        )


if __name__ == "__main__":
    unittest.main()
