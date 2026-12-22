# demand_factor_clean.py - Factor Method, clean style you found
# Same maths as before, but using timestamps + map, like the example
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def generate_hourly_demand_real(annual_gwh=5800.0, year=2023):
    """
    Cologne hourly demand - Factor Method
    Factors are REAL, measured from SMARD Germany 2023 (not guessed)
    """
    # 1. Timestamps - 8760 hours, pandas knows weekday/month automatically
    timestamps = pd.date_range(start=f"{year}-01-01 00:00", periods=8760, freq="h")

    # 2. REAL factors from SMARD - from our analysis
    # Monthly: Jan -> Dec
    seasonal_factors = {
        1: 1.083, 2: 1.085, 3: 1.051, 4: 0.960, 5: 0.933, 6: 0.942,
        7: 0.931, 8: 0.933, 9: 0.951, 10: 0.995, 11: 1.091, 12: 1.053,
    }
    # Weekly: 0=Mon ... 6=Sun
    weekly_factors = {
        0: 1.028, 1: 1.059, 2: 1.065, 3: 1.063, 4: 1.042, 5: 0.903, 6: 0.843,
    }
    # Daily: 00:00 - 23:00
    daily_factors = np.array([
        0.843, 0.812, 0.796, 0.796, 0.811, 0.854,  # 00-05
        0.948, 1.027, 1.083, 1.109, 1.128, 1.143,  # 06-11
        1.134, 1.111, 1.085, 1.072, 1.068, 1.090,  # 12-17
        1.103, 1.092, 1.048, 1.001, 0.954, 0.891,  # 18-23
    ])

    # 3. Combine - no loop, no if-chain
    s_mult = timestamps.month.map(seasonal_factors).to_numpy()
    w_mult = timestamps.dayofweek.map(weekly_factors).to_numpy()
    d_mult = daily_factors[timestamps.hour]

    raw_profile = s_mult * w_mult * d_mult

    # 4. Scale to exact target - this is k_norm in one line
    target_mwh = annual_gwh * 1000.0
    demand_mw = raw_profile * (target_mwh / raw_profile.sum())

    df = pd.DataFrame({"demand_mw": demand_mw}, index=timestamps)
    return df

if __name__ == "__main__":
    df_demand = generate_hourly_demand_real(annual_gwh=5800.0, year=2023)

    print(f"Total Hours: {len(df_demand)}")
    print(f"Annual Energy: {df_demand['demand_mw'].sum()/1000:.2f} GWh (Target: 5800.00)")
    print(f"Average Load: {df_demand['demand_mw'].mean():.2f} MW")
    print(f"Peak Load: {df_demand['demand_mw'].max():.2f} MW")
    print(f"Base Load: {df_demand['demand_mw'].min():.2f} MW")

    # Plot winter week - same as example, but Jan 2023
    sample_week = df_demand.loc["2023-06-02":"2023-06-08"]
    plt.figure(figsize=(10, 4))
    plt.plot(sample_week.index, sample_week["demand_mw"], linewidth=1.8)
    plt.title("Cologne Hourly Demand - Factor Method - Sample Winter Week Jan 2023")
    plt.xlabel("Date")
    plt.ylabel("Demand (MW)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()