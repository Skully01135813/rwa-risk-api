from contextlib import closing

from database import (
    DATABASE_PATH,
    get_connection,
)

from repositories import get_business_date


def get_portfolio_financial_snapshot(
    portfolio_id,
    db_path=DATABASE_PATH,
):
    """Retrieve a consistent, read-only portfolio financial snapshot."""

    assessment_date = get_business_date()

    with closing(get_connection(db_path)) as connection:

        # Prevent database modifications during retrieval.

        connection.execute("PRAGMA query_only = ON")

        # Establish a consistent read transaction.

        connection.execute("BEGIN")

        # Retrieve portfolio identity.

        portfolio = connection.execute(
            """
            SELECT *
            FROM portfolios
            WHERE id = ?
            """,
            (portfolio_id,),
        ).fetchone()

        if portfolio is None:
            return None

        # Retrieve all properties belonging to the portfolio.

        properties = connection.execute(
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
            WHERE p.portfolio_id = ?
            ORDER BY p.name, p.id
            """,
            (portfolio_id,),
        ).fetchall()

        # Retrieve the latest applicable valuation for each property.

        valuations = connection.execute(
            """
            SELECT v.*
            FROM properties AS p
            INNER JOIN valuations AS v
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
            """,
            (assessment_date, portfolio_id),
        ).fetchall()

        # Retrieve the latest applicable debt balance for each property.

        debt_balances = connection.execute(
            """
            SELECT d.*
            FROM properties AS p
            INNER JOIN debt_balances AS d
                ON d.id = (
                    SELECT d2.id
                    FROM debt_balances AS d2
                    WHERE d2.property_id = p.id
                        AND d2.balance_date <= ?
                    ORDER BY
                        d2.balance_date DESC,
                        d2.id DESC
                    LIMIT 1
                )
            WHERE p.portfolio_id = ?
            """,
            (assessment_date, portfolio_id),
        ).fetchall()

        # Retrieve the active lending threshold for each property.

        risk_thresholds = connection.execute(
            """
            SELECT r.*
            FROM properties AS p
            INNER JOIN risk_thresholds AS r
                ON r.id = (
                    SELECT r2.id
                    FROM risk_thresholds AS r2
                    WHERE r2.property_id = p.id
                        AND r2.effective_date <= ?
                    ORDER BY
                        r2.effective_date DESC,
                        r2.id DESC
                    LIMIT 1
                )
            WHERE p.portfolio_id = ?
            """,
            (assessment_date, portfolio_id),
        ).fetchall()

        # Index financial records by property identifier.

        valuations_by_property = {
            row["property_id"]: dict(row)
            for row in valuations
        }

        debt_by_property = {
            row["property_id"]: dict(row)
            for row in debt_balances
        }

        thresholds_by_property = {
            row["property_id"]: dict(row)
            for row in risk_thresholds
        }

        # Construct individual property financial snapshots.

        property_snapshots = []

        for property_record in properties:

            property_id = property_record["id"]

            property_snapshots.append(
                {
                    "assessment_date": assessment_date,

                    "property": dict(property_record),

                    "valuation": valuations_by_property.get(
                        property_id
                    ),

                    "debt": debt_by_property.get(
                        property_id
                    ),

                    "risk_threshold": thresholds_by_property.get(
                        property_id
                    ),
                }
            )

        # Return the complete portfolio financial snapshot.

        return {
            "assessment_date": assessment_date,
            "portfolio": dict(portfolio),
            "property_count": len(property_snapshots),
            "property_snapshots": property_snapshots,
        }