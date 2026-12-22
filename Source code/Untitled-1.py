import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Keep your wind function, it's OK for 16.6 MW ---
def simulate_wind_cf(timestamps, avg_cf=0.19):
    day_of_year = timestamps.dayofyear.to_numpy()
    seasonal = 1.0 + 0.35 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)
    rng = np.random.default_rng(seed=101)
    raw_noise = rng.gamma(shape=2.0, scale=0.5, size=len(timestamps))
    weather_front = pd.Series(raw_noise).rolling(window=12, center=True, min_periods=1).mean().to_numpy()
    cf = weather_front * seasonal
    cf = cf * (avg_cf / cf.mean())
    return np.clip(cf, 0.0, 0.95)

def build_renewable_generation(timestamps):
    # REAL Cologne 2023 capacities - MaStR
    cap_res_pv, avail_res_pv = 140.0, 0.96
    cap_sol_park, avail_sol_park = 60.0, 0.98
    cap_wind, avail_wind = 16.6, 0.97  # <-- was 350, now real

    # REAL solar CF from PVGIS, not random clouds
    df_solar = pd.read_csv("cologne_solar_2023.csv", index_col=0, parse_dates=True)
    # Align to timestamps - PVGIS file we made has same index
    cf_sol_park = df_solar.loc[timestamps, "capacity_factor"].values
    cf_res_pv = cf_sol_park * 0.92
    cf_wind = simulate_wind_cf(timestamps, avg_cf=0.19)

    df_re = pd.DataFrame({
        "res_pv_mw": cap_res_pv * cf_res_pv * avail_res_pv,
        "solar_park_mw": cap_sol_park * cf_sol_park * avail_sol_park,
        "wind_mw": cap_wind * cf_wind * avail_wind,
    }, index=timestamps)
    df_re["total_re_mw"] = df_re.sum(axis=1)
    return df_re

if __name__ == "__main__":
    # Use the file we already made, not cologne_demand_2023.csv
    df_demand = pd.read_csv("cologne_demand_both_methods.csv", index_col=0, parse_dates=True)
    df_demand = df_demand.rename(columns={"demand_direct": "demand_mw"})

    df_re = build_renewable_generation(df_demand.index)
    df = pd.concat([df_demand[["demand_mw"]], df_re], axis=1)
    df["residual_mw"] = df["demand_mw"] - df["total_re_mw"]
    df.to_csv("cologne_energy_2023.csv")

    print("=== ANNUAL RENEWABLE GENERATION SUMMARY ===")
    print(f"Residential PV:  {df['res_pv_mw'].sum()/1000:.1f} GWh")
    print(f"Solar Parks:     {df['solar_park_mw'].sum()/1000:.1f} GWh")
    print(f"Onshore Wind:    {df['wind_mw'].sum()/1000:.1f} GWh  (small, because Cologne has almost no wind)")
    print(f"Total Renewables:{df['total_re_mw'].sum()/1000:.1f} GWh")
    print(f"Total Demand:    {df['demand_mw'].sum()/1000:.1f} GWh")
    print(f"RE Share:        {df['total_re_mw'].sum()/df['demand_mw'].sum()*100:.1f}%")
    print(f"Max Residual:    {df['residual_mw'].max():.1f} MW")
    print(f"Min Residual:    {df['residual_mw'].min():.1f} MW")

    # Your Plot 1 - keep it exactly, it's perfect for report
    week = df.loc["2023-06-12":"2023-06-18"]
    plt.figure(figsize=(10, 4.5))
    plt.plot(week.index, week["demand_mw"], label="Demand (MW)", color="black", linewidth=2)
    plt.stackplot(week.index, week["wind_mw"], week["solar_park_mw"], week["res_pv_mw"],
                  labels=["Wind", "Solar Parks", "Residential PV"], alpha=0.75)
    plt.plot(week.index, week["residual_mw"], label="Residual Load (MW)", color="red", linestyle="--")
    plt.title("Cologne Supply Area — Sample Summer Week (Demand, Renewables & Residual Load)")
    plt.ylabel("Power (MW)")
    plt.legend(loc="upper left")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.show()