"""Tests for the read-only AI financial tool registry."""

import json
import unittest

from ai_intelligence.tool_definitions import (
    get_tool_definitions,
    get_tool_names,
    get_tool_definition,
)


class TestAIToolDefinitions(unittest.TestCase):

    def setUp(self):
        self.expected_names = (
            "list_portfolios",
            "list_properties",
            "get_portfolio_risk",
            "get_property_risk",
        )

        self.expected_parameters = {
            "list_portfolios": [],
            "list_properties": ["portfolio_id"],
            "get_portfolio_risk": ["portfolio_id"],
            "get_property_risk": ["property_id"],
        }

    def test_exact_tool_count(self):
        self.assertEqual(len(get_tool_definitions()), 4)

    def test_exact_permitted_tool_names(self):
        self.assertEqual(
            get_tool_names(),
            self.expected_names,
        )

    def test_tool_names_are_unique(self):
        names = get_tool_names()
        self.assertEqual(len(names), len(set(names)))

    def test_registry_names_match_definitions(self):
        names = tuple(
            tool["name"]
            for tool in get_tool_definitions()
        )
        self.assertEqual(names, get_tool_names())

    def test_tool_names_return_immutable_tuple(self):
        self.assertIsInstance(get_tool_names(), tuple)

    def test_definitions_return_list(self):
        self.assertIsInstance(
            get_tool_definitions(),
            list,
        )

    def test_all_tools_have_expected_fields(self):
        expected_fields = {
            "name",
            "description",
            "parameters",
            "strict",
        }

        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertEqual(
                    set(tool),
                    expected_fields,
                )

    def test_all_tools_have_descriptions(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertIsInstance(
                    tool["description"],
                    str,
                )
                self.assertTrue(
                    tool["description"].strip()
                )

    def test_all_tools_enable_strict_mode(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertIs(tool["strict"], True)

    def test_all_parameter_schemas_are_objects(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertEqual(
                    tool["parameters"]["type"],
                    "object",
                )

    def test_additional_properties_are_disabled(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertIs(
                    tool["parameters"]["additionalProperties"],
                    False,
                )

    def test_exact_required_parameters(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertEqual(
                    tool["parameters"]["required"],
                    self.expected_parameters[tool["name"]],
                )

    def test_all_declared_parameters_are_required(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                schema = tool["parameters"]

                self.assertEqual(
                    set(schema["properties"]),
                    set(schema["required"]),
                )

    def test_identifier_parameters_are_strings(self):
        for tool in get_tool_definitions():
            for name, parameter in (
                tool["parameters"]["properties"].items()
            ):
                with self.subTest(
                    tool=tool["name"],
                    parameter=name,
                ):
                    self.assertEqual(
                        parameter["type"],
                        "string",
                    )

    def test_parameters_have_descriptions(self):
        for tool in get_tool_definitions():
            for parameter in (
                tool["parameters"]["properties"].values()
            ):
                self.assertTrue(
                    parameter["description"].strip()
                )

    def test_list_portfolios_accepts_no_parameters(self):
        tool = get_tool_definition("list_portfolios")

        self.assertEqual(
            tool["parameters"]["properties"],
            {},
        )
        self.assertEqual(
            tool["parameters"]["required"],
            [],
        )

    def test_list_properties_requires_portfolio_id(self):
        tool = get_tool_definition("list_properties")

        self.assertEqual(
            list(tool["parameters"]["properties"]),
            ["portfolio_id"],
        )

    def test_portfolio_risk_requires_portfolio_id(self):
        tool = get_tool_definition("get_portfolio_risk")

        self.assertEqual(
            list(tool["parameters"]["properties"]),
            ["portfolio_id"],
        )

    def test_property_risk_requires_property_id(self):
        tool = get_tool_definition("get_property_risk")

        self.assertEqual(
            list(tool["parameters"]["properties"]),
            ["property_id"],
        )

    def test_lookup_returns_matching_definition(self):
        for tool in get_tool_definitions():
            with self.subTest(tool=tool["name"]):
                self.assertEqual(
                    get_tool_definition(tool["name"]),
                    tool,
                )

    def test_unknown_tool_returns_none(self):
        self.assertIsNone(
            get_tool_definition("unknown_tool")
        )

    def test_empty_tool_name_returns_none(self):
        self.assertIsNone(get_tool_definition(""))

    def test_tool_lookup_is_case_sensitive(self):
        self.assertIsNone(
            get_tool_definition("GET_PROPERTY_RISK")
        )

    def test_unapproved_operations_are_not_registered(self):
        unapproved = (
            "execute_sql",
            "execute_command",
            "update_valuation",
            "delete_property",
            "transfer_funds",
            "sign_transaction",
            "send_transaction",
        )

        for name in unapproved:
            with self.subTest(tool=name):
                self.assertIsNone(
                    get_tool_definition(name)
                )

    def test_definitions_are_json_serialisable(self):
        definitions = get_tool_definitions()

        encoded = json.dumps(
            definitions,
            allow_nan=False,
        )

        self.assertEqual(
            json.loads(encoded),
            definitions,
        )

    def test_returned_list_cannot_modify_registry(self):
        definitions = get_tool_definitions()
        definitions.clear()

        self.assertEqual(
            len(get_tool_definitions()),
            4,
        )

    def test_returned_tool_name_cannot_modify_registry(self):
        definitions = get_tool_definitions()
        definitions[0]["name"] = "execute_sql"

        self.assertEqual(
            get_tool_names(),
            self.expected_names,
        )

        self.assertIsNone(
            get_tool_definition("execute_sql")
        )

    def test_nested_schema_cannot_modify_registry(self):
        definitions = get_tool_definitions()

        definitions[1]["parameters"]["properties"][
            "portfolio_id"
        ]["type"] = "integer"

        original = get_tool_definition("list_properties")

        self.assertEqual(
            original["parameters"]["properties"][
                "portfolio_id"
            ]["type"],
            "string",
        )

    def test_single_tool_lookup_returns_defensive_copy(self):
        tool = get_tool_definition("get_property_risk")

        tool["parameters"]["required"].clear()
        tool["strict"] = False

        original = get_tool_definition("get_property_risk")

        self.assertEqual(
            original["parameters"]["required"],
            ["property_id"],
        )

        self.assertIs(original["strict"], True)

    def test_separate_registry_calls_are_independent(self):
        first = get_tool_definitions()
        second = get_tool_definitions()

        first[0]["description"] = "Modified description"

        self.assertNotEqual(
            first[0]["description"],
            second[0]["description"],
        )


if __name__ == "__main__":
    unittest.main()
