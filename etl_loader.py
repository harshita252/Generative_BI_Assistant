import logging
import os
from pathlib import Path

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from psycopg2.extensions import ISOLATION_LEVEL_AUTOCOMMIT
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("etl_loader")

PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = os.getenv("PG_PORT", "5432")
PG_DB = os.getenv("PG_DB", "olist_warehouse")
PG_ADMIN_USER = os.getenv("PG_ADMIN_USER", "postgres")
PG_ADMIN_PASSWORD = os.getenv("PG_ADMIN_PASSWORD", "postgres")
PG_READONLY_USER = os.getenv("PG_READONLY_USER", "olist_readonly")
PG_READONLY_PASSWORD = os.getenv("PG_READONLY_PASSWORD", "change_me_readonly")
PG_SSLMODE = os.getenv("PG_SSLMODE", "")
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))

FILE_TABLE_MAP: dict[str, tuple[str, list[str]]] = {
    "olist_customers_dataset.csv": ("customers", []),
    "olist_orders_dataset.csv": (
        "orders",
        [
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    ),
    "olist_order_items_dataset.csv": ("order_items", ["shipping_limit_date"]),
    "olist_order_payments_dataset.csv": ("order_payments", []),
    "olist_order_reviews_dataset.csv": (
        "order_reviews",
        ["review_creation_date", "review_answer_timestamp"],
    ),
    "olist_products_dataset.csv": ("products", []),
    "olist_sellers_dataset.csv": ("sellers", []),
    "olist_geolocation_dataset.csv": ("geolocation", []),
    "product_category_name_translation.csv": ("product_category_name_translation", []),
}

PRIMARY_KEYS: dict[str, list[str]] = {
    "customers": ["customer_id"],
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "order_payments": ["order_id", "payment_sequential"],
    "products": ["product_id"],
    "sellers": ["seller_id"],
    "product_category_name_translation": ["product_category_name"],
}

FOREIGN_KEYS: list[tuple[str, list[str], str, list[str]]] = [
    ("orders", ["customer_id"], "customers", ["customer_id"]),
    ("order_items", ["order_id"], "orders", ["order_id"]),
    ("order_items", ["product_id"], "products", ["product_id"]),
    ("order_items", ["seller_id"], "sellers", ["seller_id"]),
    ("order_payments", ["order_id"], "orders", ["order_id"]),
    ("order_reviews", ["order_id"], "orders", ["order_id"]),
]


def ensure_database_exists() -> None:
    connect_kwargs = dict(
        host=PG_HOST,
        port=PG_PORT,
        dbname="postgres",
        user=PG_ADMIN_USER,
        password=PG_ADMIN_PASSWORD,
    )
    if PG_SSLMODE:
        connect_kwargs["sslmode"] = PG_SSLMODE
    try:
        connection = psycopg2.connect(**connect_kwargs)
    except psycopg2.OperationalError as exc:
        logger.warning(
            "Could not connect to the 'postgres' maintenance database to check/create "
            "%s (%s). Assuming %s already exists, as it does on managed providers like Neon.",
            PG_DB,
            exc,
            PG_DB,
        )
        return
    connection.set_isolation_level(ISOLATION_LEVEL_AUTOCOMMIT)
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_database WHERE datname = %s", (PG_DB,))
            if cursor.fetchone() is None:
                cursor.execute(f'CREATE DATABASE "{PG_DB}"')
                logger.info("Created database %s", PG_DB)
            else:
                logger.info("Database %s already exists", PG_DB)
    finally:
        connection.close()


def build_engine() -> Engine:
    url = f"postgresql+psycopg2://{PG_ADMIN_USER}:{PG_ADMIN_PASSWORD}@{PG_HOST}:{PG_PORT}/{PG_DB}"
    return create_engine(url, pool_pre_ping=True)


def load_table(engine: Engine, csv_path: Path, table_name: str, datetime_columns: list[str]) -> None:
    logger.info("Loading %s into table %s", csv_path.name, table_name)
    df = pd.read_csv(csv_path)
    for column in datetime_columns:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    df.to_sql(table_name, engine, if_exists="replace", index=False, method="multi", chunksize=5000)
    logger.info("Loaded %d rows into %s", len(df), table_name)


def apply_primary_keys(engine: Engine) -> None:
    for table_name, columns in PRIMARY_KEYS.items():
        constraint_name = f"pk_{table_name}"
        column_list = ", ".join(f'"{column}"' for column in columns)
        statement = (
            f'ALTER TABLE "{table_name}" '
            f'ADD CONSTRAINT "{constraint_name}" PRIMARY KEY ({column_list})'
        )
        try:
            with engine.begin() as connection:
                connection.execute(text(statement))
            logger.info("Applied primary key on %s", table_name)
        except SQLAlchemyError as exc:
            logger.warning("Skipped primary key on %s: %s", table_name, exc)


def apply_foreign_keys(engine: Engine) -> None:
    for table_name, columns, ref_table, ref_columns in FOREIGN_KEYS:
        constraint_name = f"fk_{table_name}_{'_'.join(columns)}"
        column_list = ", ".join(f'"{column}"' for column in columns)
        ref_column_list = ", ".join(f'"{column}"' for column in ref_columns)
        statement = (
            f'ALTER TABLE "{table_name}" '
            f'ADD CONSTRAINT "{constraint_name}" FOREIGN KEY ({column_list}) '
            f'REFERENCES "{ref_table}" ({ref_column_list})'
        )
        try:
            with engine.begin() as connection:
                connection.execute(text(statement))
            logger.info("Applied foreign key %s", constraint_name)
        except SQLAlchemyError as exc:
            logger.warning("Skipped foreign key %s: %s", constraint_name, exc)


def ensure_readonly_role(engine: Engine) -> None:
    with engine.connect() as connection:
        role_exists = connection.execute(
            text("SELECT 1 FROM pg_roles WHERE rolname = :role_name"),
            {"role_name": PG_READONLY_USER},
        ).fetchone()

    if role_exists is None:
        try:
            with engine.begin() as connection:
                connection.execute(
                    text(f'CREATE ROLE "{PG_READONLY_USER}" LOGIN PASSWORD :password'),
                    {"password": PG_READONLY_PASSWORD},
                )
            logger.info("Created read-only role %s", PG_READONLY_USER)
        except SQLAlchemyError as exc:
            logger.warning("Could not create read-only role: %s", exc)

    grant_statements = [
        f'GRANT CONNECT ON DATABASE "{PG_DB}" TO "{PG_READONLY_USER}"',
        f'GRANT USAGE ON SCHEMA public TO "{PG_READONLY_USER}"',
        f'GRANT SELECT ON ALL TABLES IN SCHEMA public TO "{PG_READONLY_USER}"',
        f'ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO "{PG_READONLY_USER}"',
    ]
    for statement in grant_statements:
        try:
            with engine.begin() as connection:
                connection.execute(text(statement))
        except SQLAlchemyError as exc:
            logger.warning("Grant statement failed: %s", exc)

    logger.info("Read-only privileges ensured for %s", PG_READONLY_USER)


def main() -> None:
    ensure_database_exists()
    engine = build_engine()

    for csv_filename, (table_name, datetime_columns) in FILE_TABLE_MAP.items():
        csv_path = DATA_DIR / csv_filename
        if not csv_path.exists():
            logger.warning("Missing CSV file, skipping: %s", csv_path)
            continue
        load_table(engine, csv_path, table_name, datetime_columns)

    apply_primary_keys(engine)
    apply_foreign_keys(engine)
    ensure_readonly_role(engine)
    logger.info("ETL load complete")


if __name__ == "__main__":
    main()
