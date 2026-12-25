"""Tests for the read-only asset intelligence service."""

import unittest

from copy import deepcopy
from unittest.mock import patch, call

from ai_intelligence.asset_service import (
    get_portfolio_assessment,
    get_property_assessment,
)


PORTFOLIO_ID = "australian-property-fund"
PORTFOLIO_NAME = "Australian Property Fund"
PROPERTY_ID = "hedges-avenue-22"
PROPERTY_NAME = "22 Hedges Avenue"


def successful_tool(tool, data):
    return {
        "success": True,
        "tool": tool,
        "data": deepcopy(data),
        "error": None,
    }


def failed_tool(tool, code="API_UNAVAILABLE"):
    return {
        "success": False,
        "tool": tool,
        "data": None,
        "error": {
            "code": code,
            "message": "Financial API request failed.",
            "human_review_required": True,
        },
    }


class AssetServiceTests(unittest.TestCase):

    def setUp(self):

        self.portfolios = [
            {
                "id": PORTFOLIO_ID,
                "name": PORTFOLIO_NAME,
            }
        ]

        self.properties = [
            {
                "id": PROPERTY_ID,
                "name": PROPERTY_NAME,
                "address": PROPERTY_NAME,
                "portfolio_id": PORTFOLIO_ID,
            },
            {
                "id": "harbour-commercial-centre",
                "name": "Harbour Commercial Centre",
                "address": "Simulated Commercial Location",
                "portfolio_id": PORTFOLIO_ID,
            },
        ]

        self.portfolio_assessment = {
            "portfolio_id": PORTFOLIO_ID,
            "portfolio_name": PORTFOLIO_NAME,
            "currency": "AUD",
            "total_valuation_cents": 2500000000,
            "total_debt_cents": 1350000000,
            "total_equity_cents": 1150000000,
            "aggregate_ltv_percentage": "54.00",
            "threshold_breach_count": 1,
            "assessment_status": "PROPERTY_THRESHOLD_BREACHES",
            "human_review_required": True,
        }

        self.property_assessment = {
            "property_id": PROPERTY_ID,
            "property_name": PROPERTY_NAME,
            "portfolio_id": PORTFOLIO_ID,
            "portfolio_name": PORTFOLIO_NAME,
            "currency": "AUD",
            "valuation_cents": 950000000,
            "debt_cents": 650000000,
            "equity_cents": 300000000,
            "ltv_percentage": "68.42",
            "threshold_breached": True,
            "assessment_status": "THRESHOLD_BREACHED",
            "human_review_required": True,
            "provenance": {
                "valuation": {
                    "source": "Simulated Property Valuation",
                    "valuation_date": "2026-12-25",
                }
            },
        }

        patcher = patch(
            "ai_intelligence.asset_service.execute_tool"
        )

        self.executor = patcher.start()
        self.addCleanup(patcher.stop)

    def prepare_portfolio(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "get_portfolio_risk",
                self.portfolio_assessment,
            ),
        ]

    def prepare_property(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "list_properties",
                self.properties,
            ),
            successful_tool(
                "get_property_risk",
                self.property_assessment,
            ),
        ]

    def test_portfolio_success(self):

        self.prepare_portfolio()

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertTrue(result["success"])
        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(
            result["assessment"],
            self.portfolio_assessment,
        )
        self.assertIsNone(result["error"])

    def test_portfolio_call_sequence(self):

        self.prepare_portfolio()

        get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertEqual(
            self.executor.call_args_list,
            [
                call("list_portfolios", {}),
                call(
                    "get_portfolio_risk",
                    {"portfolio_id": PORTFOLIO_ID},
                ),
            ],
        )

    def test_portfolio_identifier(self):

        self.prepare_portfolio()

        result = get_portfolio_assessment(PORTFOLIO_ID)

        self.assertTrue(result["success"])
        self.assertEqual(
            result["portfolio_resolution"]["match_method"],
            "EXACT_IDENTIFIER",
        )

    def test_portfolio_human_review_preserved(self):

        self.prepare_portfolio()

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertTrue(result["human_review_required"])
        self.assertFalse(result["clarification_required"])

    def test_invalid_portfolio_reference(self):

        result = get_portfolio_assessment("")

        self.assertFalse(result["success"])
        self.assertEqual(
            result["portfolio_resolution"]["status"],
            "INVALID_QUERY",
        )
        self.assertTrue(result["clarification_required"])
        self.executor.assert_not_called()

    def test_unknown_portfolio(self):

        self.executor.return_value = successful_tool(
            "list_portfolios",
            self.portfolios,
        )

        result = get_portfolio_assessment("Unknown Fund")

        self.assertFalse(result["success"])
        self.assertEqual(
            result["portfolio_resolution"]["status"],
            "NOT_FOUND",
        )
        self.assertIsNone(result["assessment"])
        self.executor.assert_called_once_with(
            "list_portfolios",
            {},
        )

    def test_ambiguous_portfolio(self):

        self.portfolios.append({
            "id": "another-fund",
            "name": "Australian Commercial Fund",
        })

        self.executor.return_value = successful_tool(
            "list_portfolios",
            self.portfolios,
        )

        result = get_portfolio_assessment("Australian")

        self.assertFalse(result["success"])
        self.assertEqual(
            result["portfolio_resolution"]["status"],
            "AMBIGUOUS",
        )
        self.assertTrue(result["clarification_required"])
        self.assertIsNone(result["assessment"])
        self.executor.assert_called_once()

    def test_portfolio_discovery_failure(self):

        self.executor.return_value = failed_tool(
            "list_portfolios"
        )

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertFalse(result["success"])
        self.assertEqual(
            result["status"],
            "TOOL_EXECUTION_FAILED",
        )
        self.assertEqual(
            result["error"]["code"],
            "API_UNAVAILABLE",
        )
        self.assertTrue(result["human_review_required"])
        self.executor.assert_called_once()

    def test_portfolio_assessment_failure(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            failed_tool(
                "get_portfolio_risk",
                "FINANCIAL_API_ERROR",
            ),
        ]

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertFalse(result["success"])
        self.assertIsNone(result["assessment"])
        self.assertEqual(
            result["error"]["code"],
            "FINANCIAL_API_ERROR",
        )
        self.assertTrue(result["human_review_required"])

    def test_portfolio_identity_mismatch(self):

        self.portfolio_assessment["portfolio_id"] = "wrong-fund"
        self.prepare_portfolio()

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

    def test_portfolio_name_mismatch(self):

        self.portfolio_assessment["portfolio_name"] = "Wrong Fund"
        self.prepare_portfolio()

        result = get_portfolio_assessment(PORTFOLIO_NAME)

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])

    def test_property_success(self):

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["assessment"],
            self.property_assessment,
        )
        self.assertIsNone(result["error"])

    def test_property_call_sequence(self):

        self.prepare_property()

        get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            self.executor.call_args_list,
            [
                call("list_portfolios", {}),
                call(
                    "list_properties",
                    {"portfolio_id": PORTFOLIO_ID},
                ),
                call(
                    "get_property_risk",
                    {"property_id": PROPERTY_ID},
                ),
            ],
        )

    def test_abbreviated_property_reference(self):

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            "22 Hedges Ave.",
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["property_resolution"]["asset_id"],
            PROPERTY_ID,
        )
        self.assertEqual(
            result["property_resolution"]["match_method"],
            "EXACT_REFERENCE",
        )

    def test_partial_property_reference(self):

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            "Hedges Avenue",
        )

        self.assertTrue(result["success"])
        self.assertEqual(
            result["property_resolution"]["match_method"],
            "PARTIAL_REFERENCE",
        )

    def test_property_provenance_preserved(self):

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["assessment"]["provenance"],
            self.property_assessment["provenance"],
        )

    def test_property_breach_preserved(self):

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertTrue(
            result["assessment"]["threshold_breached"]
        )
        self.assertTrue(result["human_review_required"])

    def test_property_without_human_review(self):

        self.property_assessment.update({
            "debt_cents": 475000000,
            "equity_cents": 475000000,
            "ltv_percentage": "50.00",
            "human_review_required": False,
            "threshold_breached": False,
            "assessment_status": "THRESHOLD_NOT_BREACHED",
        })

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertTrue(result["success"])
        self.assertFalse(result["human_review_required"])

    def test_insufficient_financial_data_preserved(self):

        self.property_assessment.update({
            "debt_cents": None,
            "equity_cents": None,
            "ltv_percentage": None,
            "threshold_breached": None,
            "assessment_status": "INSUFFICIENT_DATA",
            "human_review_required": True,
            "missing_data": ["DEBT_BALANCE"],
        })

        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertTrue(result["success"])
        self.assertTrue(result["human_review_required"])
        self.assertIsNone(
            result["assessment"]["ltv_percentage"]
        )
        self.assertEqual(
            result["assessment"]["assessment_status"],
            "INSUFFICIENT_DATA",
        )

    def test_invalid_property_reference(self):

        result = get_property_assessment(
            PORTFOLIO_NAME,
            "",
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["property_resolution"]["status"],
            "INVALID_QUERY",
        )
        self.assertTrue(result["clarification_required"])
        self.executor.assert_not_called()

    def test_unknown_property(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "list_properties",
                self.properties,
            ),
        ]

        result = get_property_assessment(
            PORTFOLIO_NAME,
            "99 Unknown Street",
        )

        self.assertEqual(
            result["property_resolution"]["status"],
            "NOT_FOUND",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["clarification_required"])
        self.assertEqual(self.executor.call_count, 2)

    def test_ambiguous_property(self):

        self.properties.append({
            "id": "hedges-avenue-24",
            "name": "24 Hedges Avenue",
            "address": "24 Hedges Avenue",
            "portfolio_id": PORTFOLIO_ID,
        })

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "list_properties",
                self.properties,
            ),
        ]

        result = get_property_assessment(
            PORTFOLIO_NAME,
            "Hedges Avenue",
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["property_resolution"]["status"],
            "AMBIGUOUS",
        )
        self.assertTrue(result["clarification_required"])
        self.assertIsNone(result["assessment"])
        self.assertEqual(self.executor.call_count, 2)

    def test_cross_portfolio_catalogue_rejected(self):

        self.properties[0]["portfolio_id"] = "wrong-fund"

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "list_properties",
                self.properties,
            ),
        ]

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["property_resolution"]["status"],
            "INVALID_ASSET_DATA",
        )
        self.assertTrue(result["human_review_required"])
        self.assertIsNone(result["assessment"])
        self.assertEqual(self.executor.call_count, 2)

    def test_property_catalogue_failure(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            failed_tool("list_properties"),
        ]

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "TOOL_EXECUTION_FAILED",
        )
        self.assertEqual(
            result["error"]["tool"],
            "list_properties",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

    def test_property_assessment_failure(self):

        self.executor.side_effect = [
            successful_tool(
                "list_portfolios",
                self.portfolios,
            ),
            successful_tool(
                "list_properties",
                self.properties,
            ),
            failed_tool(
                "get_property_risk",
                "ASSET_NOT_FOUND",
            ),
        ]

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "TOOL_EXECUTION_FAILED",
        )
        self.assertEqual(
            result["error"]["code"],
            "ASSET_NOT_FOUND",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

    def test_property_identity_mismatch(self):

        self.property_assessment["property_id"] = "wrong-property"
        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

    def test_property_portfolio_mismatch(self):

        self.property_assessment["portfolio_id"] = "wrong-fund"
        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])
        self.assertTrue(result["human_review_required"])

    def test_property_name_mismatch(self):

        self.property_assessment["property_name"] = "Wrong Property"
        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])

    def test_property_portfolio_name_mismatch(self):

        self.property_assessment["portfolio_name"] = "Wrong Fund"
        self.prepare_property()

        result = get_property_assessment(
            PORTFOLIO_NAME,
            PROPERTY_NAME,
        )

        self.assertEqual(
            result["status"],
            "ASSET_IDENTITY_MISMATCH",
        )
        self.assertIsNone(result["assessment"])

    def test_property_discovery_stops_on_unknown_portfolio(self):

        self.executor.return_value = successful_tool(
            "list_portfolios",
            self.portfolios,
        )

        result = get_property_assessment(
            "Unknown Fund",
            PROPERTY_NAME,
        )

        self.assertFalse(result["success"])
        self.assertEqual(
            result["portfolio_resolution"]["status"],
            "NOT_FOUND",
        )
        self.assertIsNone(result["property_resolution"])
        self.assertIsNone(result["assessment"])
        self.executor.assert_called_once()


if __name__ == "__main__":
    unittest.main()
