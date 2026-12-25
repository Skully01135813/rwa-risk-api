from contextlib import closing

from database import (
    DATABASE_PATH,
    get_connection,
    initialize_database,
)


PORTFOLIO_ID = "australian-property-fund"

BALANCE_DATE = "2026-12-25"
EFFECTIVE_DATE = "2026-12-25"

CURRENCY = "AUD"

DEBT_SOURCE = "Simulated Debt Statement"
THRESHOLD_SOURCE = "Simulated Lending Policy"


# All debt balances are stored in integer cents.

DEBT_BALANCES = [
    ("hedges-avenue-22", 650_000_000),
    ("harbour-commercial-centre", 400_000_000),
    ("pacific-industrial-estate", 300_000_000),
]


# LTV thresholds are stored in basis points.
# 6500 basis points = 65.00%.

RISK_THRESHOLDS = [
    ("hedges-avenue-22", 6500),
    ("harbour-commercial-centre", 6500),
    ("pacific-industrial-estate", 6500),
]


def seed_leverage_data(db_path=DATABASE_PATH):
    """Seed simulated debt balances and LTV thresholds."""

    initialize_database(db_path)

    debt_inserted = 0
    thresholds_inserted = 0

    with closing(get_connection(db_path)) as connection:

        with connection:

            connection.execute("BEGIN IMMEDIATE")

            portfolio = connection.execute(
                """
                SELECT id, currency
                FROM portfolios
                WHERE id = ?
                """,
                (PORTFOLIO_ID,),
            ).fetchone()

            if portfolio is None:
                raise ValueError(
                    "Demonstration portfolio not found. "
                    "Run seed_data.py first."
                )

            if portfolio["currency"] != CURRENCY:
                raise ValueError(
                    "Portfolio currency does not match "
                    "the simulated debt currency."
                )

            required_properties = {
                property_id
                for property_id, _ in (
                    DEBT_BALANCES + RISK_THRESHOLDS
                )
            }

            for property_id in sorted(required_properties):

                property_record = connection.execute(
                    """
                    SELECT id
                    FROM properties
                    WHERE id = ?
                    AND portfolio_id = ?
                    """,
                    (property_id, PORTFOLIO_ID),
                ).fetchone()

                if property_record is None:
                    raise ValueError(
                        f"Required property not found "
                        f"in demonstration portfolio: "
                        f"{property_id}"
                    )

            for property_id, debt_cents in DEBT_BALANCES:

                cursor = connection.execute(
                    """
                    INSERT INTO debt_balances (
                        property_id,
                        debt_cents,
                        currency,
                        source,
                        balance_date
                    )
                    SELECT ?, ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM debt_balances
                        WHERE property_id = ?
                        AND balance_date = ?
                        AND source = ?
                    )
                    """,
                    (
                        property_id,
                        debt_cents,
                        CURRENCY,
                        DEBT_SOURCE,
                        BALANCE_DATE,
                        property_id,
                        BALANCE_DATE,
                        DEBT_SOURCE,
                    ),
                )

                debt_inserted += cursor.rowcount

            for property_id, threshold_bps in RISK_THRESHOLDS:

                cursor = connection.execute(
                    """
                    INSERT INTO risk_thresholds (
                        property_id,
                        ltv_threshold_bps,
                        source,
                        effective_date
                    )
                    SELECT ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM risk_thresholds
                        WHERE property_id = ?
                        AND effective_date = ?
                        AND source = ?
                    )
                    """,
                    (
                        property_id,
                        threshold_bps,
                        THRESHOLD_SOURCE,
                        EFFECTIVE_DATE,
                        property_id,
                        EFFECTIVE_DATE,
                        THRESHOLD_SOURCE,
                    ),
                )

                thresholds_inserted += cursor.rowcount

    result = {
        "debt_records_inserted": debt_inserted,
        "threshold_records_inserted": thresholds_inserted,
    }

    return result


if __name__ == "__main__":

    result = seed_leverage_data()

    print("Simulated leverage data seeded successfully.")

    print(
        "Debt records inserted:",
        result["debt_records_inserted"],
    )

    print(
        "Risk thresholds inserted:",
        result["threshold_records_inserted"],
    )