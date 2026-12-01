from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import pytest

from sales_prediction.data import ensure_dataset, load_daily_sales


def test_ensure_dataset_rejects_invalid_archive(tmp_path: Path) -> None:
    archive_path = tmp_path / "not-the-dataset.zip"
    archive_path.write_text("not a zip file", encoding="utf-8")

    with pytest.raises(BadZipFile):
        ensure_dataset(archive_path)

    assert not archive_path.exists()


def test_load_daily_sales_filters_cancellations_and_fills_missing_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    excel_path = tmp_path / "Online Retail.xlsx"
    pd.DataFrame(
        {
            "InvoiceNo": ["1001", "C1002", "1003", "1004"],
            "InvoiceDate": [
                "2011-01-01 09:00:00",
                "2011-01-01 10:00:00",
                "2011-01-03 11:00:00",
                "2011-01-03 12:00:00",
            ],
            "Quantity": [2, 4, -1, 1],
            "UnitPrice": [3.5, 3.5, 3.5, 4.0],
        }
    ).to_excel(excel_path, index=False)
    archive_path = tmp_path / "fixture.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(excel_path, "Online Retail.xlsx")
    monkeypatch.setattr("sales_prediction.data.ensure_dataset", lambda path: archive_path)

    daily = load_daily_sales(archive_path)

    assert daily.index.equals(pd.date_range("2011-01-01", "2011-01-03", freq="D", name="date"))
    assert daily.tolist() == [7.0, 0.0, 4.0]
