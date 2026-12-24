from contextlib import closing
from datetime import datetime
from zoneinfo import ZoneInfo
from database import DATABASE_PATH, get_connection
BUSINESS_TIMEZONE = "Australia/Brisbane"


def get_business_date():
    """Return the current date in the business timezone."""

    return datetime.now(
        ZoneInfo(BUSINESS_TIMEZONE)
    ).date().isoformat()


def list_portfolios(db_path=DATABASE_PATH):
    """Retrieve all available portfolios."""

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM portfolios
            ORDER BY name, id
            """
        ).fetchall()

        return [dict(row) for row in rows]


def list_properties(portfolio_id, db_path=DATABASE_PATH):
    """Retrieve all properties within a portfolio."""

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM properties
            WHERE portfolio_id = ?
            ORDER BY name, id
            """,
            (portfolio_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def get_property(property_id, db_path=DATABASE_PATH):
    """Retrieve an individual property."""

    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM properties
            WHERE id = ?
            """,
            (property_id,),
        ).fetchone()

        return dict(row) if row else None


def get_latest_valuation(property_id, db_path=DATABASE_PATH):
    """Retrieve the latest applicable property valuation."""

    today = get_business_date()

    with closing(get_connection(db_path)) as conn:
        row = conn.execute(
            """
            SELECT *
            FROM valuations
            WHERE property_id = ?
              AND valuation_date <= ?
            ORDER BY valuation_date DESC, id DESC
            LIMIT 1
            """,
            (property_id, today),
        ).fetchone()

        return dict(row) if row else None


def get_valuation_history(property_id, db_path=DATABASE_PATH):
    """Retrieve historical valuations for a property."""

    with closing(get_connection(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM valuations
            WHERE property_id = ?
            ORDER BY valuation_date DESC, id DESC
            """,
            (property_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def get_portfolio_summary(portfolio_id, db_path=DATABASE_PATH):
    """Calculate a portfolio summary using latest valuations."""

    today = get_business_date()

    with closing(get_connection(db_path)) as conn:

        conn.execute("BEGIN")

        portfolio = conn.execute(
            """
            SELECT *
            FROM portfolios
            WHERE id = ?
            """,
            (portfolio_id,),
        ).fetchone()

        if portfolio is None:
            return None

        properties = conn.execute(
            """
            SELECT
                p.id,
                p.name,
                p.address,
                p.property_type,
                v.valuation_cents,
                v.currency AS valuation_currency,
                v.valuation_date,
                v.source,
                v.confidence
            FROM properties AS p
            LEFT JOIN valuations AS v
                ON v.id = (
                    SELECT v2.id
                    FROM valuations AS v2
                    WHERE v2.property_id = p.id
                      AND v2.valuation_date <= ?
                    ORDER BY
                        v2.valuation_date DESC,
                        v2.id DESC
                    LIMIT 1
                )
            WHERE p.portfolio_id = ?
            ORDER BY p.name, p.id
            """,
            (today, portfolio_id),
        ).fetchall()

        total_valuation_cents = 0
        valued_properties = 0
        missing_valuations = []
        currency_mismatches = []

        for property_row in properties:

            if property_row["valuation_cents"] is None:
                missing_valuations.append(property_row["id"])
                continue

            if (
                property_row["valuation_currency"]
                != portfolio["currency"]
            ):
                currency_mismatches.append(property_row["id"])
                continue

            total_valuation_cents += property_row["valuation_cents"]
            valued_properties += 1

        valuation_complete = (
            len(properties) > 0
            and not missing_valuations
            and not currency_mismatches
        )

        return {
            "portfolio_id": portfolio["id"],
            "portfolio_name": portfolio["name"],
            "currency": portfolio["currency"],
            "as_of_date": today,
            "property_count": len(properties),
            "valued_property_count": valued_properties,
            "total_valuation_cents": (
                total_valuation_cents
                if valuation_complete
                else None
            ),
            "subtotal_valuation_cents": total_valuation_cents,
            "valuation_complete": valuation_complete,
            "missing_valuations": missing_valuations,
            "currency_mismatches": currency_mismatches,
            "properties": [dict(row) for row in properties],
        }