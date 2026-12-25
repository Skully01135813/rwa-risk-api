import unittest

from decimal import Decimal

from financial_calculations import (
    validate_monetary_amount,
    validate_currency,
    validate_matching_currencies,
    validate_ltv_threshold,
    calculate_equity_cents,
    calculate_ltv_percentage,
    calculate_threshold_percentage,
    is_ltv_threshold_breached,
    calculate_threshold_deviation,
)


class TestFinancialCalculations(unittest.TestCase):

    def setUp(self):

        self.valuation = 950_000_000
        self.debt = 650_000_000
        self.threshold = 6500
        self.currency = "AUD"

    def test_equity_calculation(self):

        result = calculate_equity_cents(
            self.valuation,
            self.debt,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, 300_000_000)
        self.assertIs(type(result), int)

    def test_ltv_calculation(self):

        result = calculate_ltv_percentage(
            self.valuation,
            self.debt,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("68.42"))
        self.assertIsInstance(result, Decimal)

    def test_threshold_percentage_conversion(self):

        result = calculate_threshold_percentage(6500)

        self.assertEqual(result, Decimal("65.00"))

    def test_fractional_threshold_conversion(self):

        result = calculate_threshold_percentage(6525)

        self.assertEqual(result, Decimal("65.25"))

    def test_threshold_breach_detected(self):

        result = is_ltv_threshold_breached(
            self.valuation,
            self.debt,
            self.threshold,
            "AUD",
            "AUD",
        )

        self.assertIs(result, True)

    def test_threshold_not_breached(self):

        result = is_ltv_threshold_breached(
            800_000_000,
            400_000_000,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIs(result, False)

    def test_positive_threshold_deviation(self):

        result = calculate_threshold_deviation(
            self.valuation,
            self.debt,
            self.threshold,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("3.42"))

    def test_negative_threshold_deviation(self):

        result = calculate_threshold_deviation(
            800_000_000,
            400_000_000,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("-15.00"))

    def test_exact_threshold_not_breached(self):

        result = is_ltv_threshold_breached(
            100_000_000,
            65_000_000,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIs(result, False)

    def test_exact_threshold_deviation(self):

        result = calculate_threshold_deviation(
            100_000_000,
            65_000_000,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("0.00"))

    def test_marginal_breach_hidden_by_rounding(self):

        valuation = 100_000_000
        debt = 65_001_000

        displayed_ltv = calculate_ltv_percentage(
            valuation,
            debt,
            "AUD",
            "AUD",
        )

        breached = is_ltv_threshold_breached(
            valuation,
            debt,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(
            displayed_ltv,
            Decimal("65.00"),
        )

        self.assertIs(breached, True)

    def test_marginal_non_breach_hidden_by_rounding(self):

        valuation = 100_000_000
        debt = 64_999_000

        displayed_ltv = calculate_ltv_percentage(
            valuation,
            debt,
            "AUD",
            "AUD",
        )

        breached = is_ltv_threshold_breached(
            valuation,
            debt,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(
            displayed_ltv,
            Decimal("65.00"),
        )

        self.assertIs(breached, False)

    def test_one_cent_threshold_breach(self):

        result = is_ltv_threshold_breached(
            100_000_000,
            65_000_001,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIs(result, True)

    def test_marginal_deviation_rounds_to_zero(self):

        result = calculate_threshold_deviation(
            100_000_000,
            65_000_001,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("0.00"))

        self.assertIs(
            is_ltv_threshold_breached(
                100_000_000,
                65_000_001,
                6500,
                "AUD",
                "AUD",
            ),
            True,
        )

    def test_negative_equity_preserved(self):

        result = calculate_equity_cents(
            500_000_000,
            600_000_000,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, -100_000_000)

    def test_ltv_above_one_hundred_percent(self):

        result = calculate_ltv_percentage(
            500_000_000,
            600_000_000,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("120.00"))

    def test_zero_debt_equity(self):

        result = calculate_equity_cents(
            self.valuation,
            0,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, self.valuation)

    def test_zero_debt_ltv(self):

        result = calculate_ltv_percentage(
            self.valuation,
            0,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("0.00"))

    def test_zero_debt_no_breach(self):

        result = is_ltv_threshold_breached(
            self.valuation,
            0,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIs(result, False)

    def test_zero_valuation_equity(self):

        result = calculate_equity_cents(
            0,
            self.debt,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, -self.debt)

    def test_zero_valuation_ltv_unavailable(self):

        result = calculate_ltv_percentage(
            0,
            self.debt,
            "AUD",
            "AUD",
        )

        self.assertIsNone(result)

    def test_zero_valuation_breach_unavailable(self):

        result = is_ltv_threshold_breached(
            0,
            self.debt,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIsNone(result)

    def test_zero_valuation_deviation_unavailable(self):

        result = calculate_threshold_deviation(
            0,
            self.debt,
            6500,
            "AUD",
            "AUD",
        )

        self.assertIsNone(result)

    def test_zero_valuation_and_zero_debt(self):

        self.assertEqual(
            calculate_equity_cents(
                0, 0, "AUD", "AUD"
            ),
            0,
        )

        self.assertIsNone(
            calculate_ltv_percentage(
                0, 0, "AUD", "AUD"
            )
        )

        self.assertIsNone(
            is_ltv_threshold_breached(
                0, 0, 6500, "AUD", "AUD"
            )
        )

        self.assertIsNone(
            calculate_threshold_deviation(
                0, 0, 6500, "AUD", "AUD"
            )
        )

    def test_currency_mismatch_rejected(self):

        with self.assertRaises(ValueError):

            validate_matching_currencies(
                "AUD",
                "USD",
            )

        calculations = (
            (
                calculate_equity_cents,
                (self.valuation, self.debt, "AUD", "USD"),
            ),
            (
                calculate_ltv_percentage,
                (self.valuation, self.debt, "AUD", "USD"),
            ),
            (
                is_ltv_threshold_breached,
                (
                    self.valuation,
                    self.debt,
                    6500,
                    "AUD",
                    "USD",
                ),
            ),
            (
                calculate_threshold_deviation,
                (
                    self.valuation,
                    self.debt,
                    6500,
                    "AUD",
                    "USD",
                ),
            ),
        )

        for function, arguments in calculations:

            with self.subTest(function=function.__name__):

                with self.assertRaises(ValueError):

                    function(*arguments)

    def test_invalid_currency_formats(self):

        invalid_currencies = (
            None,
            "",
            "aud",
            "AuD",
            "AU",
            "AUDD",
            "123",
            "A1D",
            " AUD",
            "AU ",
            "ÄUD",
            123,
        )

        for currency in invalid_currencies:

            with self.subTest(currency=currency):

                with self.assertRaises(ValueError):

                    validate_currency(currency)

    def test_valid_currency_formats(self):

        for currency in ("AUD", "USD", "EUR", "GBP"):

            with self.subTest(currency=currency):

                validate_currency(currency)

    def test_negative_monetary_amount_rejected(self):

        with self.assertRaises(ValueError):

            validate_monetary_amount(-1, "Valuation")

    def test_floating_point_amount_rejected(self):

        for amount in (100.0, 100.50, 0.0):

            with self.subTest(amount=amount):

                with self.assertRaises(ValueError):

                    validate_monetary_amount(
                        amount,
                        "Debt",
                    )

    def test_boolean_amount_rejected(self):

        for amount in (True, False):

            with self.subTest(amount=amount):

                with self.assertRaises(ValueError):

                    validate_monetary_amount(
                        amount,
                        "Debt",
                    )

    def test_missing_amount_rejected(self):

        with self.assertRaises(ValueError):

            validate_monetary_amount(None, "Debt")

    def test_invalid_amount_types_rejected(self):

        invalid_amounts = (
            "100000",
            Decimal("100"),
            [],
            {},
        )

        for amount in invalid_amounts:

            with self.subTest(amount=amount):

                with self.assertRaises(ValueError):

                    validate_monetary_amount(
                        amount,
                        "Valuation",
                    )

    def test_invalid_threshold_values_rejected(self):

        invalid_thresholds = (
            -1,
            0,
            10001,
            6500.0,
            "6500",
            Decimal("6500"),
            None,
            True,
            False,
        )

        for threshold in invalid_thresholds:

            with self.subTest(threshold=threshold):

                with self.assertRaises(ValueError):

                    validate_ltv_threshold(threshold)

    def test_valid_threshold_boundaries(self):

        validate_ltv_threshold(1)
        validate_ltv_threshold(10000)

        self.assertEqual(
            calculate_threshold_percentage(1),
            Decimal("0.01"),
        )

        self.assertEqual(
            calculate_threshold_percentage(10000),
            Decimal("100.00"),
        )

    def test_large_financial_amount_precision(self):

        valuation = 9_000_000_000_000_000_000
        debt = 5_850_000_000_000_000_001

        equity = calculate_equity_cents(
            valuation,
            debt,
            "AUD",
            "AUD",
        )

        ltv = calculate_ltv_percentage(
            valuation,
            debt,
            "AUD",
            "AUD",
        )

        breached = is_ltv_threshold_breached(
            valuation,
            debt,
            6500,
            "AUD",
            "AUD",
        )

        self.assertEqual(
            equity,
            3_149_999_999_999_999_999,
        )

        self.assertEqual(ltv, Decimal("65.00"))

        self.assertIs(breached, True)

    def test_half_up_percentage_rounding(self):

        result = calculate_ltv_percentage(
            100_000,
            65_005,
            "AUD",
            "AUD",
        )

        self.assertEqual(result, Decimal("65.01"))


if __name__ == "__main__":
    unittest.main()