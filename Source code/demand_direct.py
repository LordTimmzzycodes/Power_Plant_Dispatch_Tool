import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

E_GERMANY = 458_382_000  # MWh, from SMARD 2023
E_COLOGNE_TARGET = 5_800_000  # MWh
k = E_COLOGNE_TARGET / E_GERMANY  # = 0.01265

def build_demand_direct(csv_file="cologne_hourly_2023.csv"):
    # File is standard comma-separated with dot decimals
    df = pd.read_csv(csv_file)
    df.columns = [c.strip() for c in df.columns]
    germany = df["germany_mw"].values  # 8760 values, MW

    # P_Cologne(t) = P_Germany(t) x k
    cologne = germany * k

    # NEW: Attach real timestamps, so we can plot like the factor method
    # 8760 hours starting 1 Jan 2023 00:00
    timestamps = pd.date_range(start="2023-01-01 00:00", periods=8760, freq="h")
    df_out = pd.DataFrame({"demand_mw": cologne}, index=timestamps)
    return df_out

if __name__ == "__main__":
    df_demand = build_demand_direct()
    d = df_demand["demand_mw"].values  # keep your old checks working

    print("Method 2 - Direct")
    print(f"Total: {d.sum()/1e3:.1f} GWh (target 5800)")
    print(f"Average: {d.mean():.1f} MW")
    print(f"Peak: {d.max():.1f} MW at hour {d.argmax()}")
    print(f"Lowest: {d.min():.1f} MW")
    print("No normalization needed - total is exact by construction")

    # --- Plot 1: Winter week - EXACT same code as factor method ---
    sample_week = df_demand.loc["2023-01-02":"2023-01-08"]
    plt.figure(figsize=(10, 4))
    plt.plot(sample_week.index, sample_week["demand_mw"], linewidth=1.8)
    plt.title("Cologne Hourly Demand - Direct Method - Sample Winter Week Jan 2023")
    plt.xlabel("Date")
    plt.ylabel("Demand (MW)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()