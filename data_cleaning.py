"""Data quality checks and cleaning for the food-delivery portfolio dataset.

Run from the project root:
    python src/data_cleaning.py

Policy:
- Remove exact duplicate rows and duplicate order IDs (keep first occurrence).
- Remove records that violate explicit business/domain validation rules.
- Preserve missing feature values for the ML pipeline's SimpleImputer.
- Detect IQR outliers and report them; do not automatically delete valid extremes.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "food_delivery_orders.csv"
OUTPUT_DIR = ROOT / "outputs"
CLEAN_DIR = ROOT / "data" / "processed"
CLEAN_PATH = CLEAN_DIR / "food_delivery_orders_cleaned.csv"


def iqr_outlier_count(series: pd.Series) -> int:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return 0
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return int(((values < lower) | (values > upper)).sum())


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    initial_rows = len(df)
    report = []

    def add_check(check: str, affected: int, action: str, details: str = "") -> None:
        report.append({"check": check, "affected_rows": int(affected), "action": action, "details": details})

    # Initial quality profile
    add_check("Rows at start", initial_rows, "Information", "Raw dataset row count")
    add_check("Missing cells at start", int(df.isna().sum().sum()), "Report only", "Feature missing values are imputed inside the training pipeline")

    # Exact duplicate rows
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    add_check("Exact duplicate rows", exact_dups, "Removed", "Kept the first occurrence")

    # Duplicate business key
    duplicate_ids = int(df["order_id"].duplicated().sum()) if "order_id" in df else 0
    if "order_id" in df:
        df = df.drop_duplicates(subset=["order_id"], keep="first")
    add_check("Duplicate order IDs", duplicate_ids, "Removed", "Kept the first occurrence of each order_id")

    # Parse dates and numeric fields explicitly
    if "order_date" in df:
        parsed_dates = pd.to_datetime(df["order_date"], errors="coerce")
        invalid_dates = int(parsed_dates.isna().sum())
        df["order_date"] = parsed_dates
        add_check("Invalid or missing order_date", invalid_dates, "Removed", "A valid order date is required for this dataset")
        df = df[df["order_date"].notna()].copy()

    numeric_columns = [
        "order_hour", "order_value_inr", "discount_pct", "distance_km",
        "prep_time_min", "partner_experience_months", "is_weekend",
        "is_peak_hour", "delivery_time_min", "customer_rating", "is_delayed"
    ]
    for col in numeric_columns:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Required identifiers must be present
    required_ids = [c for c in ["order_id", "restaurant_id", "delivery_partner_id"] if c in df]
    missing_ids = df[required_ids].isna().any(axis=1) if required_ids else pd.Series(False, index=df.index)
    missing_id_count = int(missing_ids.sum())
    df = df.loc[~missing_ids].copy()
    add_check("Missing required identifiers", missing_id_count, "Removed", ", ".join(required_ids))

    # Explicit domain/business validation. Missing feature values are not removed here.
    invalid_mask = pd.Series(False, index=df.index)
    rules = {
        "order_hour outside 0-23": lambda x: x["order_hour"].notna() & ~x["order_hour"].between(0, 23),
        "non-positive order value": lambda x: x["order_value_inr"].notna() & (x["order_value_inr"] <= 0),
        "discount outside 0-1": lambda x: x["discount_pct"].notna() & ~x["discount_pct"].between(0, 1),
        "non-positive distance": lambda x: x["distance_km"].notna() & (x["distance_km"] <= 0),
        "non-positive preparation time": lambda x: x["prep_time_min"].notna() & (x["prep_time_min"] <= 0),
        "negative partner experience": lambda x: x["partner_experience_months"].notna() & (x["partner_experience_months"] < 0),
        "invalid weekend flag": lambda x: x["is_weekend"].notna() & ~x["is_weekend"].isin([0, 1]),
        "invalid peak-hour flag": lambda x: x["is_peak_hour"].notna() & ~x["is_peak_hour"].isin([0, 1]),
        "non-positive delivery time": lambda x: x["delivery_time_min"].notna() & (x["delivery_time_min"] <= 0),
        "customer rating outside 1-5": lambda x: x["customer_rating"].notna() & ~x["customer_rating"].between(1, 5),
        "invalid delayed flag": lambda x: x["is_delayed"].notna() & ~x["is_delayed"].isin([0, 1]),
    }
    for label, rule in rules.items():
        count = int(rule(df).sum())
        add_check(label, count, "Removed", "Explicit domain validation")
        invalid_mask |= rule(df)
    invalid_total = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()

    # Report missing feature values for transparency; ML pipeline imputes these after split.
    missing_after_rules = int(df.isna().sum().sum())
    add_check("Missing cells retained", missing_after_rules, "Retained for pipeline imputation", "Avoids dropping otherwise useful rows")

    # IQR outlier analysis: flag and report, but do not delete legitimate extreme orders.
    outlier_columns = [c for c in ["order_value_inr", "distance_km", "prep_time_min", "delivery_time_min"] if c in df]
    for col in outlier_columns:
        count = iqr_outlier_count(df[col])
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        add_check(f"IQR outliers: {col}", count, "Flagged; not removed", f"IQR bounds: {lower:.3f} to {upper:.3f}; review for business validity")

    df.to_csv(CLEAN_PATH, index=False, date_format="%Y-%m-%d")
    final_rows = len(df)
    add_check("Rows after cleaning", final_rows, "Information", "Cleaned dataset row count")
    add_check("Rows removed by cleaning", initial_rows - final_rows, "Information", f"Exact duplicates, duplicate IDs, missing required IDs/dates and invalid domain records; invalid-rule matches may overlap")

    report_df = pd.DataFrame(report)
    report_df.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)
    summary = [
        "FOOD DELIVERY DATA QUALITY SUMMARY",
        f"Raw rows: {initial_rows}",
        f"Cleaned rows: {final_rows}",
        f"Rows removed: {initial_rows - final_rows}",
        f"Missing cells retained for ML imputation: {missing_after_rules}",
        f"Invalid domain rows removed (unique rows): {invalid_total}",
        "IQR outliers are reported, not automatically removed.",
        f"Cleaned file: {CLEAN_PATH.relative_to(ROOT)}",
        f"Detailed report: {(OUTPUT_DIR / 'data_quality_report.csv').relative_to(ROOT)}",
    ]
    (OUTPUT_DIR / "data_quality_summary.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print("\nDetailed checks:")
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()
