"""Download the NYC TLC yellow taxi trip records listed in params.yaml.
Source: NYC Taxi & Limousine Commission, https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
Usage: python -m taxi.download
"""
import shutil
import urllib.request

from taxi.config import RAW_DIR, TLC_URL, all_months, load_params


def download(month: str) -> None:
    target = RAW_DIR / f"yellow_tripdata_{month}.parquet"
    if target.exists():
        print(f"{month}: already there")
        return
    part = target.with_suffix(".part")  # a killed download never looks like a complete file
    with urllib.request.urlopen(TLC_URL.format(month=month), timeout=60) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f)
    part.replace(target)
    print(f"{month}: {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for month in all_months(load_params()):
        download(month)
