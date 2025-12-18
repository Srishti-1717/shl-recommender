import pandas as pd
import json
import os

# ------------------------------
# CONFIG
# ------------------------------
EXCEL_PATH = "Gen_AI Dataset.xlsx"      # update path if needed

TRAIN_JSON = "data/processed/train_labels.json"
TEST_JSON = "data/processed/test_queries.json"

os.makedirs("data/processed", exist_ok=True)


def convert_train_sheet(df):
    """
    Converts the TRAIN sheet into:
    {
        "query": "...",
        "labels": ["Assessment A", "Assessment B", ...]
    }
    """

    train_list = []

    for _, row in df.iterrows():
        query = str(row["Query"]).strip()

        # Columns containing the correct assessments
        labels = [str(row[c]).strip()
                  for c in df.columns
                  if c.startswith("Assessment") and pd.notna(row[c])]

        train_list.append({
            "query": query,
            "labels": labels
        })

    return train_list


def convert_test_sheet(df):
    """
    Converts the TEST sheet into:
    [
        "query A",
        "query B",
        ...
    ]
    """
    return [str(q).strip() for q in df["Query"].dropna().tolist()]


def main():
    print("📥 Reading Excel file:", EXCEL_PATH)

    xls = pd.ExcelFile(EXCEL_PATH)

    # Detect sheet names (SHL may use "Train", "Training", etc.)
    train_sheet = next((s for s in xls.sheet_names if "train" in s.lower()), None)
    test_sheet = next((s for s in xls.sheet_names if "test" in s.lower()), None)

    if not train_sheet or not test_sheet:
        print("❌ ERROR: Could not find TRAIN or TEST sheets in the Excel file.")
        print("Sheets found:", xls.sheet_names)
        return

    print(f"📄 Found TRAIN sheet: {train_sheet}")
    print(f"📄 Found TEST sheet: {test_sheet}")

    train_df = pd.read_excel(EXCEL_PATH, sheet_name=train_sheet)
    test_df = pd.read_excel(EXCEL_PATH, sheet_name=test_sheet)

    # ---------------- TRAIN ----------------
    print("🔧 Processing TRAIN sheet...")
    train_json = convert_train_sheet(train_df)

    with open(TRAIN_JSON, "w", encoding="utf-8") as f:
        json.dump(train_json, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved TRAIN labels → {TRAIN_JSON}")

    # ---------------- TEST ----------------
    print("🔧 Processing TEST sheet...")
    test_queries = convert_test_sheet(test_df)

    with open(TEST_JSON, "w", encoding="utf-8") as f:
        json.dump(test_queries, f, indent=4, ensure_ascii=False)

    print(f"✅ Saved TEST queries → {TEST_JSON}")

    print("\n🎉 Conversion complete! Your evaluation pipeline can now run using official SHL data.\n")


if __name__ == "__main__":
    main()
