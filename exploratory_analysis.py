from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
data_path = ROOT / "data" / "processed" / "food_delivery_orders_cleaned.csv"
if not data_path.exists():
    raise FileNotFoundError("Cleaned dataset not found. Run `python src/data_cleaning.py` first.")
df = pd.read_csv(data_path)
out = ROOT / "outputs"
out.mkdir(exist_ok=True)

print(df.head())
print(df.describe(include="all"))
print("\nMissing values:\n", df.isna().sum())

df.groupby("city")["order_id"].count().sort_values(ascending=False).plot(kind="bar")
plt.title("Orders by City")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(out / "orders_by_city.png")
plt.close()

df.groupby("traffic_level")["delivery_time_min"].mean().reindex(["Low","Medium","High"]).plot(kind="bar")
plt.title("Average Delivery Time by Traffic")
plt.ylabel("Minutes")
plt.tight_layout()
plt.savefig(out / "delivery_time_by_traffic.png")
plt.close()