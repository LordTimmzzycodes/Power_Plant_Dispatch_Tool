import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Fixed demand parameters
ANNUAL_GWH = 5800.0        # Cologne annual demand target, both methods
E_GERMANY_MWH = 458_382_000  # SMARD Germany load 2023 total, MWh
E_COLOGNE_MWH = 5_800_000    # Cologne target, MWh
K = E_COLOGNE_MWH / E_GERMANY_MWH  # Scaling factor, approx 0.01265

def generate_factor_demand(annual_gwh: float = ANNUAL_GWH, year: int = 2023) -> pd.DataFrame:
    """
    Method 1: Factor demand, synthetic shape.
    Seasonal x weekly x daily factors derived from SMARD Germany 2023.
    Raw shape scaled so annual total equals exactly 5,800 GWh.
    Smooth, no weather, no holidays, no random spikes.
    """
    # 1. Create all 8,760 hourly timestamps
    timestamps = pd.date_range(start=f"{year}-01-01 00:00", periods=8760, freq="h")

    # 2. Real factors from SMARD Germany 2023, average factor approx 1.0
    seasonal_factors = {
        1: 1.083, 2: 1.085, 3: 1.051, 4: 0.960, 5: 0.933, 6: 0.942,
        7: 0.931, 8: 0.933, 9: 0.951, 10: 0.995, 11: 1.091, 12: 1.053,
    }
    weekly_factors = {
        0: 1.028, 1: 1.059, 2: 1.065, 3: 1.063, 4: 1.042, 5: 0.903, 6: 0.843,  # 0=Mon, 6=Sun
    }
    daily_factors = np.array([
        0.843, 0.812, 0.796, 0.796, 0.811, 0.854,  # 00-05 night low
        0.948, 1.027, 1.083, 1.109, 1.128, 1.143,  # 06-11 morning rise
        1.134, 1.111, 1.085, 1.072, 1.068, 1.090,  # 12-17 afternoon
        1.103, 1.092, 1.048, 1.001, 0.954, 0.891,  # 18-23 evening
    ])

    # 3. Map each timestamp to its month, weekday, hour factor
    s_mult = timestamps.month.map(seasonal_factors).to_numpy()
    w_mult = timestamps.dayofweek.map(weekly_factors).to_numpy()
    d_mult = daily_factors[timestamps.hour]

    # 4. Raw shape, then scale to exact annual energy
    raw = s_mult * w_mult * d_mult
    demand_mw = raw * (annual_gwh * 1000.0 / raw.sum())

    return pd.DataFrame({"demand_factor": demand_mw}, index=timestamps)

def build_direct_demand(csv_file: str = "cologne_hourly_2023.csv") -> pd.DataFrame:
    """
    Method 2: Direct demand, real shape.
    P_Cologne(t) = P_Germany(t) x k
    Real weather, holidays, spikes preserved, scaled down to Cologne size.
    """
    # 1. Load Germany hourly load, column must be germany_mw
    df = pd.read_csv(csv_file)
    df.columns = [c.strip() for c in df.columns]
    germany = df["germany_mw"].to_numpy(dtype=float)

    # 2. Safety check, must be exactly one non-leap year
    if len(germany) != 8760:
        raise ValueError(f"Expected 8760 rows, got {len(germany)} in {csv_file}")

    # 3. Scale every hour by same k, shape unchanged
    cologne = germany * K
    timestamps = pd.date_range(start="2023-01-01 00:00", periods=8760, freq="h")
    return pd.DataFrame({"demand_direct": cologne}, index=timestamps)

if __name__ == "__main__":
    # 1. Build both, join on same timestamps
    df_factor = generate_factor_demand()
    df_direct = build_direct_demand("cologne_hourly_2023.csv")
    df = pd.concat([df_factor, df_direct], axis=1)
    df.to_csv("cologne_demand_both_methods.csv")

    # 2. Checks, totals equal by design, compare peak/min/shape
    print("=== DEMAND COMPARISON: FACTOR vs DIRECT (2023) ===")
    print(f"Scaling factor k: {K:.5f}")
    print(f"Factor:  {df['demand_factor'].sum()/1000:.1f} GWh, Avg {df['demand_factor'].mean():.1f} MW, Peak {df['demand_factor'].max():.1f} MW, Min {df['demand_factor'].min():.1f} MW")
    print(f"Direct:  {df['demand_direct'].sum()/1000:.1f} GWh, Avg {df['demand_direct'].mean():.1f} MW, Peak {df['demand_direct'].max():.1f} MW, Min {df['demand_direct'].min():.1f} MW")
    print(f"Peak difference, smoothing loss: {df['demand_direct'].max() - df['demand_factor'].max():.1f} MW")
    print(f"Peak timestamp direct: {df['demand_direct'].idxmax()}")
    print(f"Peak timestamp factor: {df['demand_factor'].idxmax()}")

    # 3. Monthly energy table, print only, no bar chart
    monthly = df.groupby(df.index.month).sum() / 1000
    monthly.columns = ["Factor", "Direct"]
    print(monthly.round(1))

    # 4. Average daily profile numbers for mathematical deduction
    daily_direct = df["demand_direct"].groupby(df.index.hour).mean()
    daily_factor = df["demand_factor"].groupby(df.index.hour).mean()
    print(f"Daily trough direct: {daily_direct.min():.1f} MW at {daily_direct.idxmin()}:00")
    print(f"Daily peak direct:   {daily_direct.max():.1f} MW at {daily_direct.idxmax()}:00")
    print(f"Daily swing direct:  {daily_direct.max() - daily_direct.min():.1f} MW")
    print(f"Morning ramp 05-11 direct: {(daily_direct.loc[11] - daily_direct.loc[5]) / 6:.1f} MW per hour")

    # Combined 3-Panel Thesis Figure, same style wind/solar
    # Teal dashed = synthetic/factor, darkorange solid = real/direct
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    fig.suptitle("Cologne Demand Comparison: Factor vs Direct, 5,800 GWh", fontweight="bold", fontsize=13)

    # Panel (a): Winter Week Jan 2-8, 2023
    winter = df.loc["2023-01-02":"2023-01-08 23:00"]
    axes[0].plot(winter.index, winter["demand_direct"], color="darkorange", linewidth=1.8, label="Direct, real shape (Method 2)")
    axes[0].plot(winter.index, winter["demand_factor"], color="teal", linewidth=1.2, linestyle="--", label="Factor, synthetic shape (Method 1)")
    axes[0].set_title("(a) Winter Week: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Demand (MW)")
    axes[0].set_ylim(300, 1000)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # Panel (b): Summer Week Jun 12-18, 2023, aligned wind/solar weeks
    summer = df.loc["2023-06-12":"2023-06-18 23:00"]
    axes[1].plot(summer.index, summer["demand_direct"], color="darkorange", linewidth=1.8, label="Direct, real shape (Method 2)")
    axes[1].plot(summer.index, summer["demand_factor"], color="teal", linewidth=1.2, linestyle="--", label="Factor, synthetic shape (Method 1)")
    axes[1].set_title("(b) Summer Week: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Demand (MW)")
    axes[1].set_ylim(300, 1000)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # Short date labels on time panels, e.g. 02 Jan
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Panel (c): Average daily load profile, hour 0 to 23
    axes[2].plot(daily_direct.index, daily_direct.values, color="darkorange",
                 linewidth=1.8, marker="o", markersize=4,
                 label="Direct, real shape (Method 2)")
    axes[2].plot(daily_factor.index, daily_factor.values, color="teal",
                 linewidth=1.2, linestyle="--", marker="s", markersize=4,
                 label="Factor, synthetic shape (Method 1)")
    axes[2].axhline(df["demand_direct"].mean(), color="grey",
                    linestyle="--", linewidth=1.2,
                    label=f"Annual average = {df['demand_direct'].mean():.0f} MW")
    axes[2].set_title("(c) Average Daily Load Profile", loc="left")
    axes[2].set_xlabel("Hour of Day")
    axes[2].set_ylabel("Demand (MW)")
    axes[2].set_xticks(range(0, 24))
    axes[2].set_xlim(0, 23)
    axes[2].set_ylim(450, 800)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left")

    # Save thesis figure, show once only, after all panels
    fig.savefig("cologne_demand_comparison_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()