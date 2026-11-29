from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import shutil

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
ARCHIVE_FILE = RAW_DIR / "online-retail-uci.zip"
OUTPUT_FILE = RAW_DIR / "Online Retail.xlsx"

# Official UCI-hosted archive for Dataset 352.
URL = "https://cdn.uci-ics-mlr-prod.aws.uci.edu/352/online%2Bretail.zip"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print(f"Dataset already exists: {OUTPUT_FILE}")
        print(f"File size: {OUTPUT_FILE.stat().st_size:,} bytes")
        return

    if not ARCHIVE_FILE.exists():
        print("Downloading the official UCI Online Retail archive...")
        try:
            urlretrieve(URL, ARCHIVE_FILE)
        except Exception as error:
            print("\nAutomatic download failed.")
            print("Download the archive in your browser from:")
            print("https://archive.ics.uci.edu/dataset/352/online+retail")
            print(f"Save it as: {ARCHIVE_FILE}")
            raise error
    else:
        print(f"Using the archive already downloaded: {ARCHIVE_FILE}")

    with ZipFile(ARCHIVE_FILE) as archive:
        candidates = [
            name for name in archive.namelist()
            if name.lower().endswith(".xlsx")
        ]
        if not candidates:
            raise FileNotFoundError("No .xlsx workbook found in the UCI archive.")

        member = candidates[0]
        with archive.open(member) as source, OUTPUT_FILE.open("wb") as target:
            shutil.copyfileobj(source, target)

    print(f"Download and extraction complete: {OUTPUT_FILE}")
    print(f"Workbook size: {OUTPUT_FILE.stat().st_size:,} bytes")
    print("The original workbook is kept in data/raw and should not be edited.")


if __name__ == "__main__":
    main()
