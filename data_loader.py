"""In-memory CSV loading, validation, cleaning, and financial reconciliation."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

NUMERIC_COLUMNS: list[str] = [
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

REQUIRED_NON_NULL_NUMERIC: list[str] = [
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Contribution_Profit_INR",
]

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "calcutta": "Kolkata",
    "madras": "Chennai",
}


@dataclass
class DataQualityReport:
    """Summary of dataset validation and cleaning actions performed in memory."""

    raw_rows: int
    clean_rows: int
    dropped_invalid_rows: int
    duplicate_order_ids: int
    city_standardized_count: int
    whitespace_trimmed_cells: int
    missing_ratings_count: int
    missing_ratings_pct: float
    date_min: str
    date_max: str
    max_profit_reconciliation_diff: float
    notes: list[str] = field(default_factory=list)


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


def _read_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Decode CSV bytes in memory using UTF-8 with Latin-1 fallback."""
    if not file_bytes:
        raise DataValidationError("The uploaded file is empty. Please upload a valid CSV file.")

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            return pd.read_csv(io.StringIO(text))
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError("The uploaded CSV contains no columns or rows.") from exc
        except pd.errors.ParserError as exc:
            raise DataValidationError(
                f"Could not parse the uploaded file as a valid CSV: {exc}"
            ) from exc

    raise DataValidationError("Could not decode the uploaded CSV file. Please use UTF-8 encoding.")


def load_and_clean_csv(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Validate, clean, and enrich an uploaded e-commerce orders CSV in memory.

    Args:
        file_bytes: Raw bytes of the uploaded CSV file.

    Returns:
        Tuple of (cleaned DataFrame, DataQualityReport).

    Raises:
        DataValidationError: If required columns are missing or data is unusable.
    """
    raw_df = _read_csv_bytes(file_bytes)
    raw_df.columns = [str(c).strip() for c in raw_df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    if len(raw_df) == 0:
        raise DataValidationError("The uploaded CSV has headers but contains 0 data rows.")

    df = raw_df.copy()
    raw_rows = len(df)
    notes: list[str] = []

    # Trim whitespace in string columns
    whitespace_trimmed = 0
    str_cols = ["Order_ID", "City", "Category", "Product", "Sales_Channel", "Campaign", "Returned", "Return_Reason"]
    for col in str_cols:
        series = df[col].where(df[col].notna(), "")
        as_str = series.astype(str)
        stripped = as_str.str.strip()
        whitespace_trimmed += int((as_str != stripped).sum())
        df[col] = stripped.replace({"": np.nan, "nan": np.nan, "None": np.nan})

    # Standardize city names (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].fillna("").str.lower()
    city_mapped = city_lower.map(CITY_ALIASES)
    city_standardized_count = int(
        (city_mapped.notna() & (df["City"].fillna("") != city_mapped)).sum()
    )
    df["City"] = np.where(city_mapped.notna(), city_mapped, df["City"])
    if city_standardized_count > 0:
        notes.append(
            f"Standardized {city_standardized_count:,} city name variant(s) (e.g., Bangalore -> Bengaluru)."
        )

    # Parse Order_Date
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

    # Coerce numeric columns
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalize Returned flag
    returned_norm = df["Returned"].fillna("No").str.strip().str.lower()
    valid_returned = returned_norm.isin(["yes", "no", "true", "false", "1", "0"])
    df["Is_Returned"] = returned_norm.isin(["yes", "true", "1"])

    # Drop rows missing critical date or core financial fields
    critical_invalid = df["Order_Date"].isna() | ~valid_returned
    for col in REQUIRED_NON_NULL_NUMERIC:
        critical_invalid = critical_invalid | df[col].isna()

    dropped_invalid_rows = int(critical_invalid.sum())
    if dropped_invalid_rows == raw_rows:
        raise DataValidationError(
            "All rows failed date or numeric validation. Please check column formats."
        )
    if dropped_invalid_rows > 0:
        df = df.loc[~critical_invalid].copy()
        notes.append(
            f"Excluded {dropped_invalid_rows:,} row(s) with invalid dates or missing core numeric values."
        )

    # Duplicate Order_ID check
    dup_count = int(df["Order_ID"].duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()
        notes.append(f"Removed {dup_count:,} duplicate Order_ID row(s).")

    # Fill missing categorical labels cleanly
    for col in ("City", "Category", "Product", "Sales_Channel", "Campaign"):
        df[col] = df[col].fillna("Unknown")
    df["Return_Reason"] = np.where(
        df["Is_Returned"],
        df["Return_Reason"].fillna("Unspecified"),
        "Not Returned",
    )

    # Financial & operational derived columns
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["COGS_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Recomputed_Profit_INR"] = (
        df["Realized_Revenue_INR"]
        - df["COGS_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )
    df["Profit_Discrepancy_INR"] = df["Contribution_Profit_INR"] - df["Recomputed_Profit_INR"]
    max_diff = float(df["Profit_Discrepancy_INR"].abs().max())

    df["Is_Late"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delivery_Delay_Hours"] = np.maximum(
        0.0, df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )

    missing_ratings = int(df["Customer_Rating"].isna().sum())
    missing_ratings_pct = (missing_ratings / len(df) * 100.0) if len(df) > 0 else 0.0
    if missing_ratings > 0:
        notes.append(
            f"{missing_ratings:,} order(s) ({missing_ratings_pct:.1f}%) have no Customer_Rating; rating averages exclude missing values."
        )

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        dropped_invalid_rows=dropped_invalid_rows,
        duplicate_order_ids=dup_count,
        city_standardized_count=city_standardized_count,
        whitespace_trimmed_cells=whitespace_trimmed,
        missing_ratings_count=missing_ratings,
        missing_ratings_pct=missing_ratings_pct,
        date_min=df["Order_Date"].min().strftime("%Y-%m-%d"),
        date_max=df["Order_Date"].max().strftime("%Y-%m-%d"),
        max_profit_reconciliation_diff=max_diff,
        notes=notes,
    )
    return df, report
