from decimal import Decimal, ROUND_HALF_UP, localcontext


PERCENTAGE_PRECISION = Decimal("0.01")
BASIS_POINTS_SCALE = 10_000


def validate_monetary_amount(amount, field_name):
    """Validate a non-negative integer monetary amount."""

    if type(amount) is not int:
        raise ValueError(
            f"{field_name} must be an integer number of cents"
        )

    if amount < 0:
        raise ValueError(
            f"{field_name} cannot be negative"
        )


def validate_currency(currency):
    """Validate the format of a currency code."""

    if (
        not isinstance(currency, str)
        or len(currency) != 3
        or not currency.isascii()
        or not currency.isalpha()
        or not currency.isupper()
    ):
        raise ValueError(
            "Currency must be a three-letter uppercase code"
        )


def validate_matching_currencies(
    valuation_currency,
    debt_currency,
):
    """Prevent calculations using incompatible currencies."""

    validate_currency(valuation_currency)
    validate_currency(debt_currency)

    if valuation_currency != debt_currency:
        raise ValueError(
            "Valuation and debt currencies do not match"
        )


def validate_ltv_threshold(threshold_bps):
    """Validate an LTV threshold expressed in basis points."""

    if type(threshold_bps) is not int:
        raise ValueError(
            "LTV threshold must be an integer number "
            "of basis points"
        )

    if not 1 <= threshold_bps <= BASIS_POINTS_SCALE:
        raise ValueError(
            "LTV threshold must be between "
            "1 and 10000 basis points"
        )


def calculate_equity_cents(
    valuation_cents,
    debt_cents,
    valuation_currency,
    debt_currency,
):
    """Calculate property equity in integer cents."""

    validate_monetary_amount(
        valuation_cents,
        "Valuation",
    )

    validate_monetary_amount(
        debt_cents,
        "Debt",
    )

    validate_matching_currencies(
        valuation_currency,
        debt_currency,
    )

    return valuation_cents - debt_cents


def calculate_ltv_percentage(
    valuation_cents,
    debt_cents,
    valuation_currency,
    debt_currency,
):
    """Calculate LTV as a percentage for reporting."""

    validate_monetary_amount(
        valuation_cents,
        "Valuation",
    )

    validate_monetary_amount(
        debt_cents,
        "Debt",
    )

    validate_matching_currencies(
        valuation_currency,
        debt_currency,
    )

    if valuation_cents == 0:
        return None

    with localcontext() as context:

        context.prec = max(
            50,
            len(str(debt_cents))
            + len(str(valuation_cents))
            + 10,
        )

        ltv = (
            Decimal(debt_cents)
            / Decimal(valuation_cents)
            * Decimal("100")
        )

        return ltv.quantize(
            PERCENTAGE_PRECISION,
            rounding=ROUND_HALF_UP,
        )


def calculate_threshold_percentage(threshold_bps):
    """Convert basis points into a reporting percentage."""

    validate_ltv_threshold(threshold_bps)

    return (
        Decimal(threshold_bps) / Decimal("100")
    ).quantize(PERCENTAGE_PRECISION)


def is_ltv_threshold_breached(
    valuation_cents,
    debt_cents,
    threshold_bps,
    valuation_currency,
    debt_currency,
):
    """
    Detect an LTV threshold breach using exact arithmetic.

    Reporting percentage rounding is not used.
    """

    validate_monetary_amount(
        valuation_cents,
        "Valuation",
    )

    validate_monetary_amount(
        debt_cents,
        "Debt",
    )

    validate_ltv_threshold(threshold_bps)

    validate_matching_currencies(
        valuation_currency,
        debt_currency,
    )

    if valuation_cents == 0:
        return None

    return (
        debt_cents * BASIS_POINTS_SCALE
        > valuation_cents * threshold_bps
    )


def calculate_threshold_deviation(
    valuation_cents,
    debt_cents,
    threshold_bps,
    valuation_currency,
    debt_currency,
):
    """
    Calculate the difference between actual LTV and
    the applicable threshold in percentage points.
    """

    validate_monetary_amount(
        valuation_cents,
        "Valuation",
    )

    validate_monetary_amount(
        debt_cents,
        "Debt",
    )

    validate_ltv_threshold(threshold_bps)

    validate_matching_currencies(
        valuation_currency,
        debt_currency,
    )

    if valuation_cents == 0:
        return None

    with localcontext() as context:

        context.prec = max(
            50,
            len(str(debt_cents))
            + len(str(valuation_cents))
            + 10,
        )

        difference = (
            Decimal(
                debt_cents * BASIS_POINTS_SCALE
                - valuation_cents * threshold_bps
            )
            / Decimal(valuation_cents * 100)
        )

        rounded_difference = difference.quantize(
            PERCENTAGE_PRECISION,
            rounding=ROUND_HALF_UP,
        )

        if rounded_difference == 0:
            return Decimal("0.00")

        return rounded_difference