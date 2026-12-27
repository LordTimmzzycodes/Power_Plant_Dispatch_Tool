import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load master residual table from residual_load.py
df = pd.read_csv("cologne_residual_both_systems.csv", index_col=0, parse_dates=True)

# 1. Validation error, synthetic residual minus real residual, hour by hour
# Positive error = synthetic overestimates backup need that hour
# Note timing mismatch: synthetic weather not same day as real weather,
# hourly error large even if annual distribution similar. Interpret carefully.
error = df["residual_syn"] - df["residual_real"]
bias = error.mean()
mae = error.abs().mean()
rmse = np.sqrt((error**2).mean())
corr = df["residual_syn"].corr(df["residual_real"])

print("=== SYNTHETIC vs REAL RESIDUAL VALIDATION ===")
print(f"Bias, mean error: {bias:.1f} MW")
print(f"MAE:              {mae:.1f} MW")
print(f"RMSE:             {rmse:.1f} MW")
print(f"Correlation:      {corr:.3f}")
print()

# 2. Percentile table, distribution comparison, timing independent
# P99 = residual exceeded only 1% of hours, approx 88 hours
# P50 = median, P1 = low residual exceeded 99% of hours
percentiles = [0, 1, 5, 25, 50, 75, 90, 95, 99, 100]
table = pd.DataFrame({
    "Synthetic MW": np.percentile(df["residual_syn"], percentiles),
    "Real MW": np.percentile(df["residual_real"], percentiles),
}, index=[f"P{p}" for p in percentiles])
table["Difference MW"] = table["Synthetic MW"] - table["Real MW"]
print(table.round(1))
print()

# 3. Ramp rate, residual change from previous hour
# Positive ramp = backup must increase output, negative = decrease
# Absolute ramp = flexibility requirement regardless direction
df["ramp_real"] = df["residual_real"].diff()
df["ramp_syn"] = df["residual_syn"].diff()
for label, col in [("Synthetic", "ramp_syn"), ("Real", "ramp_real")]:
    print(f"{label} ramp: max up {df[col].max():.1f} MW/h, "
          f"max down {df[col].min():.1f} MW/h, "
          f"mean abs {df[col].abs().mean():.1f} MW/h, "
          f"P99 abs {np.percentile(df[col].abs().dropna(), 99):.1f} MW/h")
print()

# 4. Correlation complementarity, real system
# Negative wind-solar correlation = they balance each other
print("=== REAL SYSTEM CORRELATIONS ===")
print(f"Wind vs Demand:  {df['wind_real'].corr(df['demand_direct']):.3f}")
print(f"Solar vs Demand: {df['solar_real'].corr(df['demand_direct']):.3f}")
print(f"Wind vs Solar:   {df['wind_real'].corr(df['solar_real']):.3f}")

# 5. Heatmap data, average real residual by month and hour
# Rows month 1-12, columns hour 0-23, cell = mean MW that month-hour
heatmap = df.groupby([df.index.month, df.index.hour])["residual_real"].mean().unstack()

fig, axes = plt.subplots(2, 1, figsize=(10, 9), constrained_layout=True)
fig.suptitle("Cologne Residual Analysis: Validation and Seasonal-Diurnal Pattern",
             fontweight="bold", fontsize=13)

# Panel (a): Scatter synthetic vs real residual, diagonal = perfect
# Dense cloud spread shows hourly timing mismatch
axes[0].scatter(df["residual_real"], df["residual_syn"],
                s=4, alpha=0.25, color="teal")
axes[0].plot([0, 1000], [0, 1000], color="red", linestyle="--",
             linewidth=1.5, label="Perfect agreement")
axes[0].set_title("(a) Hourly Residual: Synthetic vs Real", loc="left")
axes[0].set_xlabel("Residual Real (MW)")
axes[0].set_ylabel("Residual Synthetic (MW)")
axes[0].set_xlim(0, 1000)
axes[0].set_ylim(0, 1000)
axes[0].grid(True, alpha=0.3)
axes[0].legend(loc="upper left")

# Panel (b): Heatmap month x hour average real residual
# Dark/red high residual winter evening, light low summer midday expected
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
image = axes[1].imshow(heatmap.values, aspect="auto", cmap="YlOrRd",
                       vmin=300, vmax=800)
axes[1].set_title("(b) Average Real Residual by Month and Hour", loc="left")
axes[1].set_xlabel("Hour of Day")
axes[1].set_ylabel("Month")
axes[1].set_xticks(range(0, 24))
axes[1].set_yticks(range(12))
axes[1].set_yticklabels(months)
fig.colorbar(image, ax=axes[1], label="Residual Load (MW)")

fig.savefig("cologne_residual_analysis_thesis.png", dpi=300, bbox_inches="tight")
plt.show()