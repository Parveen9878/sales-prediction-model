from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd

DATASET_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
DEFAULT_ARCHIVE = Path("data/raw/online_retail.zip")
REQUIRED_COLUMNS = {"InvoiceNo", "InvoiceDate", "Quantity", "UnitPrice"}


def ensure_dataset(archive_path: Path = DEFAULT_ARCHIVE) -> Path:
    """Download the original UCI archive if it is not already present."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if not archive_path.exists():
        temporary_path = archive_path.with_suffix(".zip.tmp")
        try:
            with urlopen(DATASET_URL, timeout=60) as response:
                with temporary_path.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
            with ZipFile(temporary_path) as archive:
                if not any(name.lower().endswith(".xlsx") for name in archive.namelist()):
                    raise ValueError("The UCI archive does not contain the expected Excel dataset.")
            temporary_path.replace(archive_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    try:
        with ZipFile(archive_path) as archive:
            if not any(name.lower().endswith(".xlsx") for name in archive.namelist()):
                raise ValueError(f"{archive_path} is not a valid UCI Online Retail archive.")
    except BadZipFile:
        if archive_path.exists():
            archive_path.unlink()
        raise
    return archive_path


def load_daily_sales(archive_path: Path = DEFAULT_ARCHIVE) -> pd.Series:
    """Read UCI invoice lines and return a complete daily revenue series in GBP."""
    archive_path = ensure_dataset(archive_path)
    with ZipFile(archive_path) as archive:
        excel_name = next(
            (name for name in archive.namelist() if name.lower().endswith(".xlsx")),
            None,
        )
        if excel_name is None:
            raise ValueError("The UCI archive does not contain an Excel dataset.")
        with archive.open(excel_name) as source:
            transactions = pd.read_excel(source, engine="openpyxl")

    missing_columns = REQUIRED_COLUMNS.difference(transactions.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

    transactions = transactions.copy()
    transactions["InvoiceNo"] = transactions["InvoiceNo"].astype(str)
    transactions["InvoiceDate"] = pd.to_datetime(transactions["InvoiceDate"], errors="coerce")
    transactions["Quantity"] = pd.to_numeric(transactions["Quantity"], errors="coerce")
    transactions["UnitPrice"] = pd.to_numeric(transactions["UnitPrice"], errors="coerce")
    valid_sales = (
        transactions["InvoiceDate"].notna()
        & ~transactions["InvoiceNo"].str.startswith("C")
        & transactions["Quantity"].gt(0)
        & transactions["UnitPrice"].gt(0)
    )
    transactions = transactions.loc[valid_sales].copy()
    if transactions.empty:
        raise ValueError("No valid sales transactions were found in the UCI dataset.")

    transactions["Revenue"] = transactions["Quantity"] * transactions["UnitPrice"]
    daily = transactions.groupby(transactions["InvoiceDate"].dt.normalize())["Revenue"].sum()
    daily.index = pd.DatetimeIndex(daily.index, name="date")
    return daily.asfreq("D", fill_value=0.0).astype(float)
