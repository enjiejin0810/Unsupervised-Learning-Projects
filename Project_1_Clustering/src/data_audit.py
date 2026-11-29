from pathlib import Path
import pandas as pd


EXPECTED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
]


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load the original UCI Excel workbook without modifying source values."""
    df = pd.read_excel(path, engine="openpyxl")

    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Unexpected dataset schema; missing columns: {missing}")

    return df


def audit_data(df: pd.DataFrame) -> dict:
    """Return descriptive data-quality counts; does not drop any rows."""
    invoice = df["InvoiceNo"].astype("string").str.upper().str.startswith("C", na=False)

    audit = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows_exact": int(df.duplicated().sum()),
        "missing_customer_id": int(df["CustomerID"].isna().sum()),
        "missing_description": int(df["Description"].isna().sum()),
        "cancellation_invoice_rows": int(invoice.sum()),
        "non_positive_quantity_rows": int((df["Quantity"] <= 0).sum()),
        "non_positive_unit_price_rows": int((df["UnitPrice"] <= 0).sum()),
        "unique_customers_non_missing": int(df["CustomerID"].nunique(dropna=True)),
        "unique_invoices": int(df["InvoiceNo"].nunique(dropna=True)),
        "unique_countries": int(df["Country"].nunique(dropna=True)),
        "date_min": str(pd.to_datetime(df["InvoiceDate"], errors="coerce").min()),
        "date_max": str(pd.to_datetime(df["InvoiceDate"], errors="coerce").max()),
    }
    return audit


def prepare_positive_sales_sample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a separate customer-segmentation candidate sample.

    This explicit rule excludes cancellations, missing customer IDs,
    non-positive quantities/prices, and exact duplicate rows.
    Keep the raw data and audit results to document the impact.
    """
    data = df.copy()
    data["InvoiceNo"] = data["InvoiceNo"].astype("string")
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")

    is_cancellation = data["InvoiceNo"].str.upper().str.startswith("C", na=False)
    data = data.loc[~is_cancellation].copy()
    data = data.dropna(subset=["CustomerID", "InvoiceDate"])
    data = data.loc[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)].copy()
    data = data.drop_duplicates().copy()

    data["CustomerID"] = data["CustomerID"].astype("Int64")
    data["LineRevenue"] = data["Quantity"] * data["UnitPrice"]
    return data
