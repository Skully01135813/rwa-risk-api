"""Automated tests for deterministic asset resolution."""

import copy
import unittest

from ai_intelligence.asset_resolver import (
    normalize_reference,
    valid_identifier,
    contains_token_sequence,
    resolve_portfolio,
    resolve_property,
    resolve_asset,
)


PORTFOLIO_ID = "australian-property-fund"


class NormalizationTests(unittest.TestCase):

    def test_case_normalization(self):
        self.assertEqual(
            normalize_reference("HEDGES AVENUE"),
            "hedges avenue",
        )

    def test_whitespace_normalization(self):
        self.assertEqual(
            normalize_reference("  Hedges   Avenue  "),
            "hedges avenue",
        )

    def test_punctuation_normalization(self):
        self.assertEqual(
            normalize_reference("22, Hedges Ave."),
            "22 hedges avenue",
        )

    def test_address_abbreviations(self):
        cases = {
            "Ave": "avenue",
            "St": "street",
            "Rd": "road",
            "Dr": "drive",
            "Ct": "court",
            "Cres": "crescent",
            "Blvd": "boulevard",
            "Ln": "lane",
            "Pl": "place",
            "Pde": "parade",
            "Tce": "terrace",
            "Hwy": "highway",
            "Cct": "circuit",
        }

        for abbreviation, expected in cases.items():
            with self.subTest(abbreviation=abbreviation):
                self.assertEqual(
                    normalize_reference(abbreviation),
                    expected,
                )

    def test_unicode_normalization(self):
        self.assertEqual(
            normalize_reference("\uff12\uff12 Hedges Avenue"),
            "22 hedges avenue",
        )

    def test_non_string_normalization(self):
        for value in (None, 123, True, [], {}):
            with self.subTest(value=value):
                self.assertEqual(
                    normalize_reference(value),
                    "",
                )

    def test_valid_identifiers(self):
        for value in (
            "hedges-avenue-22",
            "asset_123",
            "A",
            "a" * 128,
        ):
            with self.subTest(value=value):
                self.assertTrue(valid_identifier(value))

    def test_invalid_identifiers(self):
        for value in (
            None,
            "",
            "../admin",
            "asset/name",
            "asset name",
            "-asset",
            "a" * 129,
        ):
            with self.subTest(value=value):
                self.assertFalse(valid_identifier(value))

    def test_complete_token_matching(self):
        self.assertTrue(
            contains_token_sequence(
                "hedges avenue",
                "22 hedges avenue",
            )
        )

    def test_substring_matching_rejected(self):
        self.assertFalse(
            contains_token_sequence(
                "hedge",
                "22 hedges avenue",
            )
        )

    def test_nonconsecutive_tokens_rejected(self):
        self.assertFalse(
            contains_token_sequence(
                "22 avenue",
                "22 hedges avenue",
            )
        )

    def test_empty_token_sequence_rejected(self):
        self.assertFalse(
            contains_token_sequence(
                "",
                "22 hedges avenue",
            )
        )


class AssetResolverTests(unittest.TestCase):

    def setUp(self):
        self.portfolios = [
            {
                "id": PORTFOLIO_ID,
                "name": "Australian Property Fund",
            },
            {
                "id": "commercial-property-fund",
                "name": "Commercial Property Fund",
            },
        ]

        self.properties = [
            {
                "id": "hedges-avenue-22",
                "name": "22 Hedges Avenue",
                "address": "22 Hedges Avenue",
                "portfolio_id": PORTFOLIO_ID,
            },
            {
                "id": "harbour-commercial-centre",
                "name": "Harbour Commercial Centre",
                "address": "Simulated Commercial Location",
                "portfolio_id": PORTFOLIO_ID,
            },
            {
                "id": "pacific-industrial-estate",
                "name": "Pacific Industrial Estate",
                "address": "Simulated Industrial Location",
                "portfolio_id": PORTFOLIO_ID,
            },
        ]

    def resolve(self, query, properties=None):
        return resolve_property(
            query,
            self.properties
            if properties is None
            else properties,
            PORTFOLIO_ID,
        )

    def assert_resolved(self, result, asset_id, method):
        self.assertEqual(result["status"], "RESOLVED")
        self.assertEqual(result["asset_id"], asset_id)
        self.assertEqual(result["asset"]["id"], asset_id)
        self.assertEqual(result["match_method"], method)
        self.assertEqual(len(result["candidates"]), 1)
        self.assertFalse(result["clarification_required"])
        self.assertFalse(result["human_review_required"])

    def assert_unresolved(self, result, status):
        self.assertEqual(result["status"], status)
        self.assertIsNone(result["asset_id"])
        self.assertIsNone(result["asset"])

    def test_exact_property_name(self):
        self.assert_resolved(
            self.resolve("22 Hedges Avenue"),
            "hedges-avenue-22",
            "EXACT_REFERENCE",
        )

    def test_case_insensitive_property_name(self):
        self.assert_resolved(
            self.resolve("22 HEDGES AVENUE"),
            "hedges-avenue-22",
            "EXACT_REFERENCE",
        )

    def test_abbreviated_property_address(self):
        self.assert_resolved(
            self.resolve("22 Hedges Ave."),
            "hedges-avenue-22",
            "EXACT_REFERENCE",
        )

    def test_exact_property_identifier(self):
        self.assert_resolved(
            self.resolve("hedges-avenue-22"),
            "hedges-avenue-22",
            "EXACT_IDENTIFIER",
        )

    def test_case_insensitive_identifier(self):
        self.assert_resolved(
            self.resolve("HEDGES-AVENUE-22"),
            "hedges-avenue-22",
            "EXACT_IDENTIFIER",
        )

    def test_partial_property_reference(self):
        self.assert_resolved(
            self.resolve("Hedges Avenue"),
            "hedges-avenue-22",
            "PARTIAL_REFERENCE",
        )

    def test_partial_commercial_reference(self):
        self.assert_resolved(
            self.resolve("Harbour Commercial"),
            "harbour-commercial-centre",
            "PARTIAL_REFERENCE",
        )

    def test_address_field_matching(self):
        self.assert_resolved(
            self.resolve("Simulated Industrial Location"),
            "pacific-industrial-estate",
            "EXACT_REFERENCE",
        )

    def test_unknown_property(self):
        result = self.resolve("99 Unknown Street")

        self.assert_unresolved(result, "NOT_FOUND")
        self.assertTrue(result["clarification_required"])
        self.assertEqual(result["candidates"], [])

    def test_empty_catalogue(self):
        result = self.resolve("22 Hedges Avenue", [])

        self.assert_unresolved(result, "NOT_FOUND")
        self.assertTrue(result["clarification_required"])

    def test_invalid_queries(self):
        for query in (
            None,
            "",
            "   ",
            "...",
            123,
            [],
            {},
            "a" * 257,
        ):
            with self.subTest(query=query):
                result = self.resolve(query)

                self.assert_unresolved(
                    result,
                    "INVALID_QUERY",
                )
                self.assertTrue(
                    result["clarification_required"]
                )

    def test_ambiguous_partial_reference(self):
        properties = copy.deepcopy(self.properties)

        properties.append({
            "id": "hedges-avenue-24",
            "name": "24 Hedges Avenue",
            "address": "24 Hedges Avenue",
            "portfolio_id": PORTFOLIO_ID,
        })

        result = self.resolve(
            "Hedges Avenue",
            properties,
        )

        self.assert_unresolved(result, "AMBIGUOUS")
        self.assertTrue(result["clarification_required"])

        self.assertEqual(
            [asset["id"] for asset in result["candidates"]],
            ["hedges-avenue-22", "hedges-avenue-24"],
        )

    def test_duplicate_names_are_ambiguous(self):
        properties = copy.deepcopy(self.properties)

        duplicate = copy.deepcopy(properties[0])
        duplicate["id"] = "another-hedges-property"
        properties.append(duplicate)

        result = self.resolve(
            "22 Hedges Avenue",
            properties,
        )

        self.assert_unresolved(result, "AMBIGUOUS")
        self.assertEqual(len(result["candidates"]), 2)

    def test_exact_match_precedes_partial_match(self):
        properties = copy.deepcopy(self.properties)

        properties.append({
            "id": "hedges-avenue-24",
            "name": "24 Hedges Avenue",
            "address": "24 Hedges Avenue",
            "portfolio_id": PORTFOLIO_ID,
        })

        self.assert_resolved(
            self.resolve("22 Hedges Avenue", properties),
            "hedges-avenue-22",
            "EXACT_REFERENCE",
        )

    def test_identifier_name_collision_is_ambiguous(self):
        properties = copy.deepcopy(self.properties)

        properties.append({
            "id": "another-property",
            "name": "hedges-avenue-22",
            "address": "Another Address",
            "portfolio_id": PORTFOLIO_ID,
        })

        result = self.resolve(
            "hedges-avenue-22",
            properties,
        )

        self.assert_unresolved(result, "AMBIGUOUS")
        self.assertEqual(len(result["candidates"]), 2)

    def test_duplicate_identifiers_rejected(self):
        properties = copy.deepcopy(self.properties)
        properties.append(copy.deepcopy(properties[0]))

        result = self.resolve(
            "22 Hedges Avenue",
            properties,
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )
        self.assertTrue(result["human_review_required"])

    def test_case_insensitive_duplicate_ids_rejected(self):
        properties = copy.deepcopy(self.properties)

        duplicate = copy.deepcopy(properties[0])
        duplicate["id"] = duplicate["id"].upper()
        properties.append(duplicate)

        result = self.resolve(
            "22 Hedges Avenue",
            properties,
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )

    def test_cross_portfolio_property_rejected(self):
        properties = copy.deepcopy(self.properties)
        properties[0]["portfolio_id"] = "another-portfolio"

        result = self.resolve(
            "22 Hedges Avenue",
            properties,
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )
        self.assertTrue(result["human_review_required"])

    def test_invalid_portfolio_scope_rejected(self):
        result = resolve_property(
            "22 Hedges Avenue",
            self.properties,
            "../admin",
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )

    def test_missing_property_fields_rejected(self):
        for field in (
            "id",
            "name",
            "address",
            "portfolio_id",
        ):
            with self.subTest(field=field):
                properties = copy.deepcopy(self.properties)
                del properties[0][field]

                result = self.resolve(
                    "22 Hedges Avenue",
                    properties,
                )

                self.assert_unresolved(
                    result,
                    "INVALID_ASSET_DATA",
                )

    def test_invalid_catalogue_types(self):
        for catalogue in (None, {}, "invalid", 123):
            with self.subTest(catalogue=catalogue):
                result = resolve_property(
                    "22 Hedges Avenue",
                    catalogue,
                    PORTFOLIO_ID,
                )

                self.assert_unresolved(
                    result,
                    "INVALID_ASSET_DATA",
                )

    def test_invalid_catalogue_record(self):
        result = self.resolve(
            "22 Hedges Avenue",
            [None],
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )

    def test_catalogue_not_mutated(self):
        original = copy.deepcopy(self.properties)

        self.resolve("22 Hedges Avenue")

        self.assertEqual(self.properties, original)

    def test_candidate_fields_are_restricted(self):
        properties = copy.deepcopy(self.properties)
        properties[0]["internal_note"] = "Private note"

        result = self.resolve(
            "22 Hedges Avenue",
            properties,
        )

        self.assertEqual(
            result["status"],
            "RESOLVED",
        )
        self.assertNotIn(
            "internal_note",
            result["asset"],
        )

    def test_candidate_order_is_deterministic(self):
        properties = copy.deepcopy(self.properties)

        properties.append({
            "id": "hedges-avenue-24",
            "name": "24 Hedges Avenue",
            "address": "24 Hedges Avenue",
            "portfolio_id": PORTFOLIO_ID,
        })

        first = self.resolve(
            "Hedges Avenue",
            properties,
        )

        second = self.resolve(
            "Hedges Avenue",
            list(reversed(properties)),
        )

        self.assertEqual(first, second)

    def test_exact_portfolio_name(self):
        self.assert_resolved(
            resolve_portfolio(
                "Australian Property Fund",
                self.portfolios,
            ),
            PORTFOLIO_ID,
            "EXACT_REFERENCE",
        )

    def test_exact_portfolio_identifier(self):
        self.assert_resolved(
            resolve_portfolio(
                PORTFOLIO_ID,
                self.portfolios,
            ),
            PORTFOLIO_ID,
            "EXACT_IDENTIFIER",
        )

    def test_partial_portfolio_name(self):
        self.assert_resolved(
            resolve_portfolio(
                "Australian Property",
                self.portfolios,
            ),
            PORTFOLIO_ID,
            "PARTIAL_REFERENCE",
        )

    def test_ambiguous_portfolio_name(self):
        result = resolve_portfolio(
            "Property Fund",
            self.portfolios,
        )

        self.assert_unresolved(result, "AMBIGUOUS")
        self.assertTrue(result["clarification_required"])
        self.assertEqual(len(result["candidates"]), 2)

    def test_unknown_portfolio(self):
        result = resolve_portfolio(
            "Unknown Investment Fund",
            self.portfolios,
        )

        self.assert_unresolved(result, "NOT_FOUND")

    def test_duplicate_portfolio_identifiers(self):
        portfolios = copy.deepcopy(self.portfolios)
        portfolios.append(copy.deepcopy(portfolios[0]))

        result = resolve_portfolio(
            "Australian Property Fund",
            portfolios,
        )

        self.assert_unresolved(
            result,
            "INVALID_ASSET_DATA",
        )

    def test_unsupported_asset_type(self):
        with self.assertRaises(ValueError):
            resolve_asset(
                "Australian Property Fund",
                self.portfolios,
                "unsupported",
            )


if __name__ == "__main__":
    unittest.main()
