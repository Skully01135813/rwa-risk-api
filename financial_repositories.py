from contextlib import closing

from database import DATABASE_PATH, get_connection
from repositories import get_business_date


def get_latest_debt_balance(
    property_id,
    db_path=DATABASE_PATH,
):
    """Return the latest applicable debt balance."""

    today = get_business_date()

    with closing(get_connection(db_path)) as connection:

        row = connection.execute(
            """
            SELECT *
            FROM debt_balances
            WHERE property_id = ?
            AND balance_date <= ?
            ORDER BY balance_date DESC, id DESC
            LIMIT 1
            """,
            (property_id, today),
        ).fetchone()

        return dict(row) if row else None


def get_debt_history(
    property_id,
    db_path=DATABASE_PATH,
):
    """Return all recorded debt balances."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM debt_balances
            WHERE property_id = ?
            ORDER BY balance_date DESC, id DESC
            """,
            (property_id,),
        ).fetchall()

        return [dict(row) for row in rows]


def get_active_risk_threshold(
    property_id,
    db_path=DATABASE_PATH,
):
    """Return the currently applicable LTV threshold."""

    today = get_business_date()

    with closing(get_connection(db_path)) as connection:

        row = connection.execute(
            """
            SELECT *
            FROM risk_thresholds
            WHERE property_id = ?
            AND effective_date <= ?
            ORDER BY effective_date DESC, id DESC
            LIMIT 1
            """,
            (property_id, today),
        ).fetchone()

        return dict(row) if row else None


def get_risk_threshold_history(
    property_id,
    db_path=DATABASE_PATH,
):
    """Return all recorded LTV thresholds."""

    with closing(get_connection(db_path)) as connection:

        rows = connection.execute(
            """
            SELECT *
            FROM risk_thresholds
            WHERE property_id = ?
            ORDER BY effective_date DESC, id DESC
            """,
            (property_id,),
        ).fetchall()

        return [dict(row) for row in rows]