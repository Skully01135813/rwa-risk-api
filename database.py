import sqlite3
from contextlib import closing
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = BASE_DIR / "assets.db"


def get_connection(db_path=DATABASE_PATH):
    """Create a connection to the asset database."""

    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database(db_path=DATABASE_PATH):
    """Create the core asset database tables."""

    with closing(get_connection(db_path)) as connection:
        with connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS portfolios (
                    id TEXT PRIMARY KEY NOT NULL,
                    name TEXT NOT NULL,
                    currency TEXT NOT NULL
                        CHECK (length(currency) = 3),
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS properties (
                    id TEXT PRIMARY KEY NOT NULL,
                    portfolio_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    address TEXT NOT NULL,
                    property_type TEXT NOT NULL,
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (portfolio_id)
                        REFERENCES portfolios(id)
                        ON DELETE RESTRICT
                );

                CREATE TABLE IF NOT EXISTS valuations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    property_id TEXT NOT NULL,
                    valuation_cents INTEGER NOT NULL
                        CHECK (valuation_cents >= 0),
                    currency TEXT NOT NULL
                        CHECK (length(currency) = 3),
                    source TEXT NOT NULL,
                    valuation_date TEXT NOT NULL,
                    confidence REAL
                        CHECK (
                            confidence >= 0
                            AND confidence <= 1
                        ),
                    created_at TEXT NOT NULL
                        DEFAULT CURRENT_TIMESTAMP,

                    FOREIGN KEY (property_id)
                        REFERENCES properties(id)
                        ON DELETE RESTRICT
                );

                CREATE INDEX IF NOT EXISTS
                    idx_properties_portfolio
                ON properties(portfolio_id);

                CREATE INDEX IF NOT EXISTS
                    idx_valuations_property_date
                ON valuations(property_id, valuation_date);
                """
            )


if __name__ == "__main__":
    initialize_database()
    print(f"Database initialized: {DATABASE_PATH}")