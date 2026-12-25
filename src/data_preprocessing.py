from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

def load_and_merge():
    price = pd.read_excel(DATA_DIR / "insurance_price.xlsx")
    personal = pd.read_excel(DATA_DIR / "personal_details.xlsx")
    price.columns = price.columns.str.strip()
    personal.columns = personal.columns.str.strip()
    required_price = {"Policy no.", "age", "sex", "bmi", "charges in INR"}
    required_personal = {"Policy no.", "children", "smoker", "region"}
    if not required_price.issubset(price.columns):
        raise ValueError(f"Unexpected price columns: {list(price.columns)}")
    if not required_personal.issubset(personal.columns):
        raise ValueError(f"Unexpected personal columns: {list(personal.columns)}")
    if price["Policy no."].duplicated().any() or personal["Policy no."].duplicated().any():
        raise ValueError("Duplicate policy identifiers found; investigate before merging.")
    merged = price.merge(personal, on="Policy no.", how="outer", validate="one_to_one", indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("Some policy IDs do not match across source files.")
    merged = merged.drop(columns="_merge")
    merged = merged.rename(columns={
        "Policy no.": "policy_no", "charges in INR": "charges"
    })
    merged["sex"] = merged["sex"].astype(str).str.strip().str.lower()
    merged["smoker"] = merged["smoker"].astype(str).str.strip().str.lower()
    merged["region"] = merged["region"].astype(str).str.strip().str.lower()
    numeric = ["age", "bmi", "children", "charges"]
    for col in numeric:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    if merged[numeric].isna().any().any():
        raise ValueError("Missing or non-numeric values detected in required numeric fields.")
    if (merged["charges"] < 0).any():
        raise ValueError("Negative target values found.")
    merged.to_csv(OUT_DIR / "cleaned_merged_data.csv", index=False)
    return merged

if __name__ == "__main__":
    data = load_and_merge()
    print("Merged shape:", data.shape)
    print(data.head())
