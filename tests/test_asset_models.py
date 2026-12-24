import unittest

from datetime import date

from pydantic import ValidationError

from asset_models import (
    PortfolioResponse,
    PropertyResponse,
    ValuationResponse,
    PortfolioPropertyResponse,
    PortfolioSummaryResponse,
    ErrorResponse,
)

from main import app


class TestAssetModels(unittest.TestCase):

    def setUp(self):
        self.valuation_data = {
            "id": 1,
            "property_id": "hedges-avenue-22",
            "valuation_cents": 950_000_000,
            "currency": "AUD",
            "source": "Simulated Property Valuation",
            "valuation_date": "2026-12-25",
            "confidence": 0.95,
            "created_at": "2026-12-24 21:20:09",
        }

        self.property_data = {
            "id": "hedges-avenue-22",
            "name": "22 Hedges Avenue",
            "address": "22 Hedges Avenue",
            "property_type": "Residential",
            "valuation_cents": 950_000_000,
            "valuation_currency": "AUD",
            "valuation_date": "2026-12-25",
            "source": "Simulated Property Valuation",
            "confidence": 0.95,
        }

        self.summary_data = {
            "portfolio_id": "australian-property-fund",
            "portfolio_name": "Australian Property Fund",
            "currency": "AUD",
            "as_of_date": "2026-12-25",
            "property_count": 1,
            "valued_property_count": 1,
            "total_valuation_cents": 950_000_000,
            "subtotal_valuation_cents": 950_000_000,
            "valuation_complete": True,
            "missing_valuations": [],
            "currency_mismatches": [],
            "properties": [self.property_data],
        }

    def test_valid_portfolio_response(self):
        model = PortfolioResponse(
            id="australian-property-fund",
            name="Australian Property Fund",
            currency="AUD",
            created_at="2026-12-24 21:20:09",
        )

        self.assertEqual(model.currency, "AUD")

    def test_valid_property_response(self):
        model = PropertyResponse(
            id="hedges-avenue-22",
            portfolio_id="australian-property-fund",
            name="22 Hedges Avenue",
            address="22 Hedges Avenue",
            property_type="Residential",
            created_at="2026-12-24 21:20:09",
        )

        self.assertEqual(model.name, "22 Hedges Avenue")

    def test_valid_valuation_response(self):
        model = ValuationResponse(
            **self.valuation_data
        )

        self.assertEqual(
            model.valuation_cents,
            950_000_000
        )

        self.assertEqual(
            model.valuation_date,
            date(2026, 12, 25)
        )

        self.assertEqual(model.confidence, 0.95)

    def test_negative_valuation_rejected(self):
        self.valuation_data["valuation_cents"] = -1

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_zero_valuation_accepted(self):
        self.valuation_data["valuation_cents"] = 0

        model = ValuationResponse(
            **self.valuation_data
        )

        self.assertEqual(model.valuation_cents, 0)

    def test_confidence_above_one_rejected(self):
        self.valuation_data["confidence"] = 1.1

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_negative_confidence_rejected(self):
        self.valuation_data["confidence"] = -0.1

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_null_confidence_accepted(self):
        self.valuation_data["confidence"] = None

        model = ValuationResponse(
            **self.valuation_data
        )

        self.assertIsNone(model.confidence)

    def test_confidence_boundaries_accepted(self):
        for confidence in (0.0, 1.0):
            with self.subTest(confidence=confidence):
                self.valuation_data["confidence"] = confidence

                model = ValuationResponse(
                    **self.valuation_data
                )

                self.assertEqual(
                    model.confidence,
                    confidence
                )

    def test_invalid_currency_length_rejected(self):
        for currency in ("AU", "AUDD", ""):
            with self.subTest(currency=currency):
                self.valuation_data["currency"] = currency

                with self.assertRaises(ValidationError):
                    ValuationResponse(
                        **self.valuation_data
                    )

    def test_invalid_valuation_date_rejected(self):
        self.valuation_data["valuation_date"] = (
            "2026-02-30"
        )

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_missing_required_source_rejected(self):
        del self.valuation_data["source"]

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_missing_confidence_field_rejected(self):
        del self.valuation_data["confidence"]

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_fractional_cents_rejected(self):
        self.valuation_data["valuation_cents"] = 100.5

        with self.assertRaises(ValidationError):
            ValuationResponse(**self.valuation_data)

    def test_property_without_valuation_accepted(self):
        self.property_data.update({
            "valuation_cents": None,
            "valuation_currency": None,
            "valuation_date": None,
            "source": None,
            "confidence": None,
        })

        model = PortfolioPropertyResponse(
            **self.property_data
        )

        self.assertIsNone(model.valuation_cents)
        self.assertIsNone(model.valuation_date)
        self.assertIsNone(model.source)

    def test_valid_portfolio_summary(self):
        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertTrue(model.valuation_complete)

        self.assertEqual(
            model.total_valuation_cents,
            950_000_000
        )

        self.assertEqual(len(model.properties), 1)

    def test_negative_portfolio_total_rejected(self):
        self.summary_data["total_valuation_cents"] = -1

        with self.assertRaises(ValidationError):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_negative_portfolio_subtotal_rejected(self):
        self.summary_data["subtotal_valuation_cents"] = -1

        with self.assertRaises(ValidationError):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_negative_property_count_rejected(self):
        self.summary_data["property_count"] = -1

        with self.assertRaises(ValidationError):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incomplete_portfolio_summary_accepted(self):
        self.property_data.update({
            "valuation_cents": None,
            "valuation_currency": None,
            "valuation_date": None,
            "source": None,
            "confidence": None,
        })

        self.summary_data.update({
            "valued_property_count": 0,
            "total_valuation_cents": None,
            "subtotal_valuation_cents": 0,
            "valuation_complete": False,
            "missing_valuations": [
                "hedges-avenue-22"
            ],
        })

        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertFalse(model.valuation_complete)
        self.assertIsNone(model.total_valuation_cents)

        self.assertEqual(
            model.subtotal_valuation_cents,
            0
        )

    def test_valid_error_response(self):
        model = ErrorResponse(
            detail="Property not found"
        )

        self.assertEqual(
            model.detail,
            "Property not found"
        )

    def test_json_serialization(self):
        model = ValuationResponse(
            **self.valuation_data
        )

        data = model.model_dump(mode="json")

        self.assertEqual(
            data["valuation_date"],
            "2026-12-25"
        )

        self.assertEqual(
            data["valuation_cents"],
            950_000_000
        )

        self.assertIsInstance(
            data["valuation_cents"],
            int
        )


class TestAssetOpenAPI(unittest.TestCase):

    def setUp(self):
        self.schema = app.openapi()

    def test_all_response_models_registered(self):
        expected_models = {
            "PortfolioResponse",
            "PropertyResponse",
            "ValuationResponse",
            "PortfolioPropertyResponse",
            "PortfolioSummaryResponse",
            "ErrorResponse",
        }

        registered_models = set(
            self.schema["components"]["schemas"]
        )

        self.assertTrue(
            expected_models.issubset(
                registered_models
            )
        )

    def test_all_success_response_schemas(self):
        expected = {
            "/portfolios": (
                "PortfolioResponse", True
            ),
            "/portfolios/{portfolio_id}/summary": (
                "PortfolioSummaryResponse", False
            ),
            "/portfolios/{portfolio_id}/properties": (
                "PropertyResponse", True
            ),
            "/properties/{property_id}": (
                "PropertyResponse", False
            ),
            "/properties/{property_id}/valuation": (
                "ValuationResponse", False
            ),
            "/properties/{property_id}/valuations": (
                "ValuationResponse", True
            ),
        }

        for path, (model_name, is_array) in expected.items():
            with self.subTest(path=path):
                response_schema = (
                    self.schema["paths"][path]["get"]
                    ["responses"]["200"]["content"]
                    ["application/json"]["schema"]
                )

                expected_ref = (
                    f"#/components/schemas/{model_name}"
                )

                if is_array:
                    self.assertEqual(
                        response_schema["type"],
                        "array"
                    )

                    self.assertEqual(
                        response_schema["items"]["$ref"],
                        expected_ref
                    )
                else:
                    self.assertEqual(
                        response_schema["$ref"],
                        expected_ref
                    )

    def test_documented_not_found_responses(self):
        paths = [
            "/portfolios/{portfolio_id}/summary",
            "/portfolios/{portfolio_id}/properties",
            "/properties/{property_id}",
            "/properties/{property_id}/valuation",
            "/properties/{property_id}/valuations",
        ]

        for path in paths:
            with self.subTest(path=path):
                response_schema = (
                    self.schema["paths"][path]["get"]
                    ["responses"]["404"]["content"]
                    ["application/json"]["schema"]
                )

                self.assertEqual(
                    response_schema["$ref"],
                    "#/components/schemas/ErrorResponse"
                )


if __name__ == "__main__":
    unittest.main()