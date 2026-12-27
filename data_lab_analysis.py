# Hands-On Data Lab Implementation — Data Cleaning, EDA & Visualization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("seaborn-v0_8-whitegrid")

# 1. Load dataset
df = pd.read_csv("data/retail_sales_raw.csv")
print("Dataset Shape:", df.shape)
print("\nMissing Values:\n", df.isna().sum())

# 2. Data cleaning & outlier capping
df_clean = df.copy()
df_clean["rating"] = df_clean["rating"].fillna(df_clean["rating"].median())
df_clean["discount_pct"] = df_clean["discount_pct"].fillna(0.0)

Q1 = df_clean["units_sold"].quantile(0.25)
Q3 = df_clean["units_sold"].quantile(0.75)
IQR = Q3 - Q1
upper_bound = Q3 + 1.5 * IQR
df_clean["units_sold_clean"] = np.where(
    df_clean["units_sold"] > upper_bound, int(round(upper_bound)), df_clean["units_sold"]
)

# 3. Feature engineering
df_clean["gross_revenue"] = df_clean["units_sold_clean"] * df_clean["unit_price"]
df_clean["net_revenue"] = df_clean["gross_revenue"] * (1 - df_clean["discount_pct"] / 100.0)

# 4. Summary statistics
print("\nTotal Gross Revenue: INR", f"{df_clean['gross_revenue'].sum():,.2f}")
print("Total Net Revenue: INR", f"{df_clean['net_revenue'].sum():,.2f}")
print("Mean Customer Rating:", f"{df_clean['rating'].mean():.2f}")

# 5. Save cleaned dataset
df_clean.to_csv("data/retail_sales_cleaned.csv", index=False)

# 6. Visualizations
cat_rev = df_clean.groupby("category")["net_revenue"].sum().sort_values(ascending=True) / 1e5
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.barh(cat_rev.index, cat_rev.values, color="#1F4E78", edgecolor="none", height=0.6)
ax.set_xlabel("Net Revenue (INR Lakhs)", fontsize=10, fontweight="bold")
ax.set_title("Net Revenue by Product Category (Cleaned Dataset)", fontsize=12, fontweight="bold", pad=12)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.3, bar.get_y() + bar.get_height()/2, f"INR {w:.2f}L", va="center", fontsize=9, color="#222222")
plt.tight_layout()
plt.savefig("images/chart_revenue_category.png", dpi=220)
plt.close()

month_order = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
m_rev = df_clean.groupby("order_month")["net_revenue"].sum().reindex(month_order) / 1e5
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(m_rev.index, m_rev.values, marker="o", linewidth=2.5, markersize=7, color="#D97706")
ax.fill_between(m_rev.index, m_rev.values, color="#FEF3C7", alpha=0.6)
ax.set_ylabel("Net Revenue (INR Lakhs)", fontsize=10, fontweight="bold")
ax.set_xlabel("Order Month (2026)", fontsize=10, fontweight="bold")
ax.set_title("Monthly Net Revenue Trend (H2 2026)", fontsize=12, fontweight="bold", pad=12)
for i, v in enumerate(m_rev.values):
    ax.text(i, v + 0.4, f"INR {v:.2f}L", ha="center", fontsize=8.5, fontweight="bold", color="#92400E")
plt.tight_layout()
plt.savefig("images/chart_monthly_trend.png", dpi=220)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4.0))
sns.histplot(df_clean["rating"], bins=12, kde=True, color="#2B6CB0", ax=ax)
ax.set_xlabel("Customer Rating (1.0 - 5.0)", fontsize=10, fontweight="bold")
ax.set_ylabel("Order Count", fontsize=10, fontweight="bold")
ax.set_title("Customer Rating Distribution After Imputation", fontsize=12, fontweight="bold", pad=12)
plt.tight_layout()
plt.savefig("images/chart_rating_dist.png", dpi=220)
plt.close()
