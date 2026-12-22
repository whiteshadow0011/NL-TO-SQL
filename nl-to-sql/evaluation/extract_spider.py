import zipfile
from pathlib import Path

ZIP_PATH = Path("data/spider/spider_data.zip")
OUTPUT_DIR = Path("data/spider/_extracted")

print("Checking ZIP archive...")

with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    print("Total archive entries:", len(zip_ref.namelist()))

    print("Extracting files...")
    zip_ref.extractall(OUTPUT_DIR)

print("\nExtraction completed!")

# Find database folders
database_folders = list(OUTPUT_DIR.rglob("database"))

print("\nDatabase folders found:")

for folder in database_folders:
    print(folder)

# Count SQLite files
sqlite_files = list(OUTPUT_DIR.rglob("*.sqlite"))

print("\nTotal SQLite files found:", len(sqlite_files))
