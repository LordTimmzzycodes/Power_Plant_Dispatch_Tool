# demand_cologne_final.py
# Factor Method (clean timestamps.map style) + Direct Method (SMARD x k)
# + Comparison plots on same graph
# Input: cologne_hourly_2023.csv (must have column germany_mw)
# Output: 3 plots + printout

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. FACTOR METHOD - clean style you found
# =========================================================
def generate_factor_demand(annual_gwh=5800.0, year=2023):
    timestamps = pd.date_range(start=f"{year}-01-01 00:00", periods=8760, freq="h")

    # REAL factors from SMARD Germany 2023
    seasonal_factors = {
        1: 1.083, 2: 1.085, 3: 1.051, 4: 0.960, 5: 0.933, 6: 0.942,
        7: 0.931, 8: 0.933, 9: 0.951, 10: 0.995, 11: 1.091, 12: 1.053,
    }
    weekly_factors = {
        0: 1.028, 1: 1.059, 2: 1.065, 3: 1.063, 4: 1.042, 5: 0.903, 6: 0.843,  # 0=Mon
    }
    daily_factors = np.array([
        0.843, 0.812, 0.796, 0.796, 0.811, 0.854,  # 00-05
        0.948, 1.027, 1.083, 1.109, 1.128, 1.143,  # 06-11
        1.134, 1.111, 1.085, 1.072, 1.068, 1.090,  # 12-17
        1.103, 1.092, 1.048, 1.001, 0.954, 0.891,  # 18-23
    ])

    s_mult = timestamps.month.map(seasonal_factors).to_numpy()
    w_mult = timestamps.dayofweek.map(weekly_factors).to_numpy()
    d_mult = daily_factors[timestamps.hour]

    raw = s_mult * w_mult * d_mult
    demand_mw = raw * (annual_gwh * 1000.0 / raw.sum())

    return pd.DataFrame({"demand_factor": demand_mw}, index=timestamps)

# =========================================================
# 2. DIRECT METHOD - your code, with timestamps attached
# =========================================================
E_GERMANY = 458_382_000  # MWh, SMARD 2023 total
E_COLOGNE_TARGET = 5_800_000  # MWh
k = E_COLOGNE_TARGET / E_GERMANY  # 0.01265

def build_direct_demand(csv_file="cologne_hourly_2023.csv"):
    df = pd.read_csv(csv_file)
    df.columns = [c.strip() for c in df.columns]
    germany = df["germany_mw"].values
    cologne = germany * k  # P_Cologne(t) = P_Germany(t) x k
    timestamps = pd.date_range(start="2023-01-01 00:00", periods=8760, freq="h")
    return pd.DataFrame({"demand_direct": cologne}, index=timestamps)

# =========================================================
# 3. RUN BOTH + COMPARE
# =========================================================
if __name__ == "__main__":
    df_factor = generate_factor_demand(annual_gwh=5800.0, year=2023)
    df_direct = build_direct_demand("cologne_hourly_2023.csv")

    # Join into one table, same timestamps
    df = pd.concat([df_factor, df_direct], axis=1)

    # Checks
    print("=== FACTOR METHOD ===")
    print(f"Total: {df['demand_factor'].sum()/1000:.1f} GWh")
    print(f"Avg: {df['demand_factor'].mean():.1f} MW, Peak: {df['demand_factor'].max():.1f} MW, Min: {df['demand_factor'].min():.1f} MW")
    print("\n=== DIRECT METHOD ===")
    print(f"Total: {df['demand_direct'].sum()/1000:.1f} GWh")
    print(f"Avg: {df['demand_direct'].mean():.1f} MW, Peak: {df['demand_direct'].max():.1f} MW, Min: {df['demand_direct'].min():.1f} MW")
    print(f"\nPeak difference (smoothing loss): {df['demand_direct'].max() - df['demand_factor'].max():.1f} MW")

    df.to_csv("cologne_demand_both_methods.csv")

    # =========================================================
    # PLOT 1: Winter Week - Direct vs Factor on SAME graph
    # This is the proof: Factor is smooth, Direct is spiky
    # =========================================================
    winter = df.loc["2023-01-02":"2023-01-08"]
    plt.figure(figsize=(12, 4))
    plt.plot(winter.index, winter["demand_direct"], label="Direct (real, spiky)", linewidth=1.8)
    plt.plot(winter.index, winter["demand_factor"], label="Factor (smoothed)", linewidth=1.8, linestyle="--")
    plt.title("Cologne - Winter Week Jan 2023 - Direct vs Factor")
    plt.xlabel("Date")
    plt.ylabel("Demand (MW)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # =========================================================
    # PLOT 2: Summer Week - Direct vs Factor on SAME graph
    # =========================================================
    summer = df.loc["2023-07-03":"2023-07-09"]
    plt.figure(figsize=(12, 4))
    plt.plot(summer.index, summer["demand_direct"], label="Direct (real)", linewidth=1.8)
    plt.plot(summer.index, summer["demand_factor"], label="Factor (smoothed)", linewidth=1.8, linestyle="--")
    plt.title("Cologne - Summer Week Jul 2023 - Direct vs Factor")
    plt.xlabel("Date")
    plt.ylabel("Demand (MW)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # =========================================================
    # PLOT 3: Full Year - Both methods, to see seasonal shape
    # =========================================================
    plt.figure(figsize=(12, 4))
    plt.plot(df.index, df["demand_direct"], label="Direct", linewidth=0.6, alpha=0.7)
    plt.plot(df.index, df["demand_factor"], label="Factor", linewidth=0.8, alpha=0.9)
    plt.title("Cologne - Full Year 2023 - Direct vs Factor (8760 hours)")
    plt.xlabel("Date")
    plt.ylabel("Demand (MW)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # =========================================================
    # PLOT 4: Average Daily Profile - Both methods
    # Engineering check: do they have same daily shape?
    # =========================================================
    daily_direct = df["demand_direct"].groupby(df.index.hour).mean()
    daily_factor = df["demand_factor"].groupby(df.index.hour).mean()
    plt.figure(figsize=(10, 4))
    plt.plot(daily_direct.index, daily_direct.values, marker="o", label="Direct")
    plt.plot(daily_factor.index, daily_factor.values, marker="s", label="Factor")
    plt.title("Cologne - Average Daily Profile - Direct vs Factor")
    plt.xlabel("Hour of Day")
    plt.ylabel("MW")
    plt.xticks(range(0, 24))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()