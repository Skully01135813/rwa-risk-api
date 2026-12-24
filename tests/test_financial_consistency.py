import unittest

from pydantic import ValidationError

from asset_models import PortfolioSummaryResponse


class TestFinancialConsistency(unittest.TestCase):

    def setUp(self):
        self.summary_data = {
            "portfolio_id": "australian-property-fund",
            "portfolio_name": "Australian Property Fund",
            "currency": "AUD",
            "as_of_date": "2026-12-25",
            "property_count": 3,
            "valued_property_count": 3,
            "total_valuation_cents": 2_500_000_000,
            "subtotal_valuation_cents": 2_500_000_000,
            "valuation_complete": True,
            "missing_valuations": [],
            "currency_mismatches": [],
            "properties": [
                {
                    "id": "hedges-avenue-22",
                    "name": "22 Hedges Avenue",
                    "address": "22 Hedges Avenue",
                    "property_type": "Residential",
                    "valuation_cents": 950_000_000,
                    "valuation_currency": "AUD",
                    "valuation_date": "2026-12-25",
                    "source": "Simulated Property Valuation",
                    "confidence": 0.95,
                },
                {
                    "id": "harbour-commercial-centre",
                    "name": "Harbour Commercial Centre",
                    "address": "Simulated Commercial Location",
                    "property_type": "Commercial",
                    "valuation_cents": 800_000_000,
                    "valuation_currency": "AUD",
                    "valuation_date": "2026-12-25",
                    "source": "Simulated Property Valuation",
                    "confidence": 0.95,
                },
                {
                    "id": "pacific-industrial-estate",
                    "name": "Pacific Industrial Estate",
                    "address": "Simulated Industrial Location",
                    "property_type": "Industrial",
                    "valuation_cents": 750_000_000,
                    "valuation_currency": "AUD",
                    "valuation_date": "2026-12-25",
                    "source": "Simulated Property Valuation",
                    "confidence": 0.95,
                },
            ],
        }

    def make_incomplete_portfolio(self):
        """Create a correctly reported missing valuation."""

        self.summary_data["properties"][0].update({
            "valuation_cents": None,
            "valuation_currency": None,
            "valuation_date": None,
            "source": None,
            "confidence": None,
        })

        self.summary_data.update({
            "valued_property_count": 2,
            "total_valuation_cents": None,
            "subtotal_valuation_cents": 1_550_000_000,
            "valuation_complete": False,
            "missing_valuations": [
                "hedges-avenue-22"
            ],
        })

    def make_currency_mismatch(self):
        """Create a correctly reported currency mismatch."""

        self.summary_data["properties"][0][
            "valuation_currency"
        ] = "USD"

        self.summary_data.update({
            "valued_property_count": 2,
            "total_valuation_cents": None,
            "subtotal_valuation_cents": 1_550_000_000,
            "valuation_complete": False,
            "currency_mismatches": [
                "hedges-avenue-22"
            ],
        })

    def test_valid_complete_portfolio(self):
        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertTrue(model.valuation_complete)

        self.assertEqual(
            model.total_valuation_cents,
            2_500_000_000
        )

        self.assertEqual(
            model.valued_property_count,
            3
        )

    def test_valid_incomplete_portfolio(self):
        self.make_incomplete_portfolio()

        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertFalse(model.valuation_complete)
        self.assertIsNone(model.total_valuation_cents)

        self.assertEqual(
            model.subtotal_valuation_cents,
            1_550_000_000
        )

        self.assertEqual(
            model.valued_property_count,
            2
        )

    def test_valid_empty_portfolio(self):
        self.summary_data.update({
            "property_count": 0,
            "valued_property_count": 0,
            "total_valuation_cents": None,
            "subtotal_valuation_cents": 0,
            "valuation_complete": False,
            "properties": [],
        })

        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertFalse(model.valuation_complete)
        self.assertIsNone(model.total_valuation_cents)
        self.assertEqual(model.property_count, 0)

    def test_valid_currency_mismatch(self):
        self.make_currency_mismatch()

        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertFalse(model.valuation_complete)
        self.assertIsNone(model.total_valuation_cents)

        self.assertEqual(
            model.subtotal_valuation_cents,
            1_550_000_000
        )

        self.assertEqual(
            model.currency_mismatches,
            ["hedges-avenue-22"]
        )

    def test_incorrect_property_count_rejected(self):
        self.summary_data["property_count"] = 4

        with self.assertRaisesRegex(
            ValidationError,
            "Property count does not match property records"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incorrect_valued_count_rejected(self):
        self.summary_data["valued_property_count"] = 2

        with self.assertRaisesRegex(
            ValidationError,
            "Valued property count is inconsistent"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incorrect_subtotal_rejected(self):
        self.summary_data[
            "subtotal_valuation_cents"
        ] = 2_600_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio subtotal does not match applicable valuations"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incorrect_complete_total_rejected(self):
        self.summary_data[
            "total_valuation_cents"
        ] = 2_600_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "Complete portfolio total must equal the subtotal"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_duplicate_property_ids_rejected(self):
        self.summary_data["properties"][1]["id"] = (
            "hedges-avenue-22"
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Duplicate property IDs are not permitted"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_unreported_missing_valuation_rejected(self):
        self.make_incomplete_portfolio()

        self.summary_data["missing_valuations"] = []

        with self.assertRaisesRegex(
            ValidationError,
            "Missing valuations do not match property records"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_unreported_currency_mismatch_rejected(self):
        self.make_currency_mismatch()

        self.summary_data["currency_mismatches"] = []

        with self.assertRaisesRegex(
            ValidationError,
            "Currency mismatches do not match property records"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incorrect_completeness_rejected(self):
        self.make_incomplete_portfolio()

        self.summary_data["valuation_complete"] = True

        with self.assertRaisesRegex(
            ValidationError,
            "Portfolio valuation completeness is inconsistent"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_incomplete_portfolio_with_total_rejected(self):
        self.make_incomplete_portfolio()

        self.summary_data[
            "total_valuation_cents"
        ] = 1_550_000_000

        with self.assertRaisesRegex(
            ValidationError,
            "Incomplete portfolio must not report a complete total"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_complete_portfolio_without_total_rejected(self):
        self.summary_data["total_valuation_cents"] = None

        with self.assertRaisesRegex(
            ValidationError,
            "Complete portfolio total must equal the subtotal"
        ):
            PortfolioSummaryResponse(
                **self.summary_data
            )

    def test_valid_zero_valuation(self):
        self.summary_data["properties"][0][
            "valuation_cents"
        ] = 0

        self.summary_data.update({
            "total_valuation_cents": 1_550_000_000,
            "subtotal_valuation_cents": 1_550_000_000,
        })

        model = PortfolioSummaryResponse(
            **self.summary_data
        )

        self.assertTrue(model.valuation_complete)

        self.assertEqual(
            model.valued_property_count,
            3
        )

        self.assertEqual(
            model.total_valuation_cents,
            1_550_000_000
        )


if __name__ == "__main__":
    unittest.main()