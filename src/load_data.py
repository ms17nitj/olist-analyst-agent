import sqlite3
from pathlib import Path

import kagglehub
import pandas as pd
import yaml

DATASET_HANDLE = "olistbr/brazilian-ecommerce/versions/2"
SRC_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SRC_DIR.parent / "semantic" / "tables.yaml"
DB_PATH = SRC_DIR.parent / "data" / "olist.db"


CSV_FILES = [
    "olist_customers_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
]


def load_kaggle_csvs(dataset_handle: str, files: list[str]) -> dict[str, pd.DataFrame]:
    """Download a KaggleHub dataset and load the given CSV files into a dict of DataFrames."""
    dataset_path = Path(kagglehub.dataset_download(dataset_handle))
    return {name: pd.read_csv(dataset_path / name) for name in files}


def load_schema_from_yaml(schema_path: Path) -> dict[str, str]:
    """Convert YAML table definitions into CREATE TABLE DDL strings."""
    tables = yaml.safe_load(schema_path.read_text(encoding="utf-8"))["tables"]
    schemas: dict[str, str] = {}

    for table_name, config in tables.items():
        lines = [
            f"{col_name} {col['type']}" + ("" if col["nullable"] else " NOT NULL")
            for col_name, col in config["columns"].items()
        ]

        if pk := config.get("primary_key"):
            lines.append(f"PRIMARY KEY ({', '.join(pk)})")

        body = ",\n".join(lines)
        schemas[table_name] = f"CREATE TABLE {table_name} (\n{body}\n);"

    return schemas


def write_to_db(
    db_conn: sqlite3.Connection,
    table_name: str,
    schemas: dict[str, str],
    data: pd.DataFrame,
) -> None:
    """Recreate a table from its schema, validate columns, and insert rows."""

    # 1. Recreate table from schema
    if table_name not in schemas:
        raise KeyError(f"{table_name}: not defined in {SCHEMA_PATH.name}")

    db_conn.execute(f"DROP TABLE IF EXISTS {table_name}")
    db_conn.execute(schemas[table_name])

    # 2. Validate DataFrame columns against schema
    expected_col = [
        row[1] for row in db_conn.execute(f'PRAGMA table_info("{table_name}")')
    ]
    actual_col = data.columns.tolist()
    if set(expected_col) != set(actual_col):
        missing = set(expected_col) - set(actual_col)
        extra = set(actual_col) - set(expected_col)
        raise ValueError(
            f"{table_name}: column mismatch (missing={missing or None}, extra={extra or None})"
        )

    # 3. Insert rows in schema column order
    data[expected_col].to_sql(table_name, db_conn, if_exists="append", index=False)


def build_tables(
    db_conn: sqlite3.Connection,
    raw_data: dict[str, pd.DataFrame],
    table_schema: dict[str, str],
) -> None:
    """Select and clean each table's columns, then write it to the database."""

    # 1. customers data
    customers_df = raw_data["olist_customers_dataset.csv"]
    customers_df = customers_df[
        ["customer_id", "customer_unique_id", "customer_city", "customer_state"]
    ]
    write_to_db(db_conn, "customers", table_schema, customers_df)

    # 2. seller data
    sellers_df = raw_data["olist_sellers_dataset.csv"][
        ["seller_id", "seller_city", "seller_state"]
    ]
    write_to_db(db_conn, "sellers", table_schema, sellers_df)

    # 3. product data
    products_df = raw_data["olist_products_dataset.csv"]
    product_category_name_translation = raw_data[
        "product_category_name_translation.csv"
    ]

    products_df = products_df.merge(
        product_category_name_translation,
        how="left",
        on="product_category_name",
        validate="many_to_one",
    )
    products_df["category"] = products_df["product_category_name_english"].fillna(
        products_df["product_category_name"]
    )
    products_df = products_df[
        [
            "product_id",
            "category",
            "product_photos_qty",
            "product_weight_g",
            "product_length_cm",
            "product_height_cm",
            "product_width_cm",
        ]
    ].copy()
    write_to_db(db_conn, "products", table_schema, products_df)

    # 4. orders data
    orders_df = raw_data["olist_orders_dataset.csv"]
    orders_df = orders_df[
        [
            "order_id",
            "customer_id",
            "order_status",
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ]
    ]
    write_to_db(db_conn, "orders", table_schema, orders_df)

    # 5. order_items data
    order_items_df = raw_data["olist_order_items_dataset.csv"][
        [
            "order_id",
            "order_item_id",
            "product_id",
            "seller_id",
            "shipping_limit_date",
            "price",
            "freight_value",
        ]
    ]
    write_to_db(db_conn, "order_items", table_schema, order_items_df)

    # 6. payment data
    payment_df = raw_data["olist_order_payments_dataset.csv"]
    payment_df = payment_df[
        [
            "order_id",
            "payment_sequential",
            "payment_type",
            "payment_installments",
            "payment_value",
        ]
    ]
    write_to_db(db_conn, "order_payments", table_schema, payment_df)

    # 7. reviews data
    reviews_df = raw_data["olist_order_reviews_dataset.csv"]
    reviews_df = reviews_df[
        [
            "review_id",
            "order_id",
            "review_score",
            "review_comment_message",
            "review_creation_date",
            "review_answer_timestamp",
        ]
    ]
    write_to_db(db_conn, "reviews", table_schema, reviews_df)


# ---------- Main ----------
def main():

    # 1. Load the CSVs
    raw_data = load_kaggle_csvs(DATASET_HANDLE, CSV_FILES)
    table_schema = load_schema_from_yaml(SCHEMA_PATH)

    # 2. Load data into database
    DB_PATH.parent.mkdir(exist_ok=True)
    db_conn = sqlite3.connect(DB_PATH)
    try:
        build_tables(db_conn, raw_data, table_schema)
        db_conn.commit()
    finally:
        db_conn.close()


if __name__ == "__main__":
    main()
