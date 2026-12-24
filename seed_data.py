from contextlib import closing

from database import (
    DATABASE_PATH,
    get_connection,
    initialize_database,
)


PORTFOLIO = (
    "australian-property-fund",
    "Australian Property Fund",
    "AUD",
)

PROPERTIES = [
    (
        "hedges-avenue-22",
        "australian-property-fund",
        "22 Hedges Avenue",
        "22 Hedges Avenue",
        "Residential",
    ),
    (
        "harbour-commercial-centre",
        "australian-property-fund",
        "Harbour Commercial Centre",
        "Simulated Commercial Location",
        "Commercial",
    ),
    (
        "pacific-industrial-estate",
        "australian-property-fund",
        "Pacific Industrial Estate",
        "Simulated Industrial Location",
        "Industrial",
    ),
]

VALUATIONS = [
    ("hedges-avenue-22", 950_000_000),
    ("harbour-commercial-centre", 800_000_000),
    ("pacific-industrial-estate", 750_000_000),
]

VALUATION_DATE = "2026-12-25"
VALUATION_SOURCE = "Simulated Property Valuation"


def seed_database(db_path=DATABASE_PATH):
    """Populate the database with demonstration data."""

    initialize_database(db_path)

    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.execute("BEGIN IMMEDIATE")

            conn.execute(
                """
                INSERT INTO portfolios (
                    id, name, currency
                )
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                PORTFOLIO,
            )

            conn.executemany(
                """
                INSERT INTO properties (
                    id,
                    portfolio_id,
                    name,
                    address,
                    property_type
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                PROPERTIES,
            )

            for property_id, valuation_cents in VALUATIONS:
                conn.execute(
                    """
                    INSERT INTO valuations (
                        property_id,
                        valuation_cents,
                        currency,
                        source,
                        valuation_date,
                        confidence
                    )
                    SELECT ?, ?, ?, ?, ?, ?
                    WHERE NOT EXISTS (
                        SELECT 1
                        FROM valuations
                        WHERE property_id = ?
                          AND valuation_date = ?
                          AND source = ?
                    )
                    """,
                    (
                        property_id,
                        valuation_cents,
                        "AUD",
                        VALUATION_SOURCE,
                        VALUATION_DATE,
                        0.95,
                        property_id,
                        VALUATION_DATE,
                        VALUATION_SOURCE,
                    ),
                )

    print("Demonstration portfolio seeded successfully.")


if __name__ == "__main__":
    seed_database()