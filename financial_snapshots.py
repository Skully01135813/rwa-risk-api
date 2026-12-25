from contextlib import closing

from database import DATABASE_PATH, get_connection
from repositories import get_business_date


def get_property_financial_snapshot(
    property_id,
    db_path=DATABASE_PATH,
):
    """
    Retrieve a consistent financial snapshot for a property.

    All financial records are retrieved within a single
    read transaction using a common assessment date.
    """

    assessment_date = get_business_date()

    with closing(get_connection(db_path)) as connection:

        connection.execute("PRAGMA query_only = ON")

        connection.execute("BEGIN")

        property_record = connection.execute(
            """
            SELECT
                p.id,
                p.name,
                p.address,
                p.property_type,
                p.portfolio_id,
                p.created_at,
                pf.name AS portfolio_name,
                pf.currency AS portfolio_currency
            FROM properties AS p
            INNER JOIN portfolios AS pf
                ON pf.id = p.portfolio_id
            WHERE p.id = ?
            """,
            (property_id,),
        ).fetchone()

        if property_record is None:
            return None

        valuation_record = connection.execute(
            """
            SELECT *
            FROM valuations
            WHERE property_id = ?
            AND valuation_date <= ?
            ORDER BY valuation_date DESC, id DESC
            LIMIT 1
            """,
            (
                property_id,
                assessment_date,
            ),
        ).fetchone()

        debt_record = connection.execute(
            """
            SELECT *
            FROM debt_balances
            WHERE property_id = ?
            AND balance_date <= ?
            ORDER BY balance_date DESC, id DESC
            LIMIT 1
            """,
            (
                property_id,
                assessment_date,
            ),
        ).fetchone()

        threshold_record = connection.execute(
            """
            SELECT *
            FROM risk_thresholds
            WHERE property_id = ?
            AND effective_date <= ?
            ORDER BY effective_date DESC, id DESC
            LIMIT 1
            """,
            (
                property_id,
                assessment_date,
            ),
        ).fetchone()

        return {
            "assessment_date": assessment_date,

            "property": dict(property_record),

            "valuation": (
                dict(valuation_record)
                if valuation_record is not None
                else None
            ),

            "debt": (
                dict(debt_record)
                if debt_record is not None
                else None
            ),

            "risk_threshold": (
                dict(threshold_record)
                if threshold_record is not None
                else None
            ),
        }