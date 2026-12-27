import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Fixed capacity for our Cologne supply area
PV_CAPACITY_MWP = 200.0

# No AVAILABILITY factor here
# PVGIS file metadata: System losses 14.0% already included in P
# Multiplying 0.96 again would double count losses, same rule as SMARD wind

PVGIS_CSV = "pvgis_cologne_2023.csv"

def build_solar_pvgis(csv_file: str = PVGIS_CSV, year: int = 2023) -> pd.DataFrame:
    """
    Method 2: Real PVGIS solar, Cologne 2023.
    PVGIS modelled hourly power P in Watts for 1 kWp system,
    using PVGIS-SARAH3 satellite irradiance, slope 37 deg, azimuth -1 deg.
    System losses 14% already included in P, no extra availability factor.
    We convert P -> CF -> MW for Cologne's 200 MWp.
    """
    # 1. Read PVGIS file, skip 10 metadata lines, line 11 is header time,P,...
    df_raw = pd.read_csv(csv_file, skiprows=10, sep=",")
    df_raw.columns = [c.strip() for c in df_raw.columns]

    # 2. Extract P in Watts for 1 kWp = 1000 Wp system
    # errors="coerce" bad values become NaN, fillna(0) missing hour = 0 W
    # Do NOT dropna(), dropping shifts all later timestamps
    p_watts = pd.to_numeric(df_raw["P"], errors="coerce").fillna(0.0).to_numpy()

    # 3. Convert to Capacity Factor, CF = P_actual / P_rated
    # Example: P = 780 W, rated 1000 Wp, CF = 0.78
    cf = p_watts / 1000.0

    # 4. Keep exactly 8760 hours, 2023 not leap year
    # PVGIS time is UTC, timestamps assigned from Jan 1 00:00 for simplicity
    cf = cf[:8760]
    timestamps = pd.date_range(start=f"{year}-01-01 00:00", periods=8760, freq="h")

    # 5. Scale to Cologne 200 MWp, P = Capacity x CF, no availability
    solar_mw = PV_CAPACITY_MWP * cf

    return pd.DataFrame(
        {
            "pvgis_p_watts": p_watts[:8760],
            "cf": cf,
            "solar_mw": solar_mw,
        },
        index=timestamps,
    )

if __name__ == "__main__":
    df_solar = build_solar_pvgis(PVGIS_CSV, year=2023)
    df_solar.to_csv("solar_real_pvgis_8760.csv")

    print("=== METHOD 2: REAL PVGIS SOLAR (2023) ===")
    print(f"Hours loaded:   {len(df_solar)}")
    print(f"Total Energy:   {df_solar['solar_mw'].sum() / 1000:.1f} GWh")
    print(f"Specific Yield: {df_solar['solar_mw'].sum() / PV_CAPACITY_MWP:.0f} kWh/kWp")
    print(f"Peak Power:     {df_solar['solar_mw'].max():.1f} MW")
    print(f"Avg CF:         {df_solar['cf'].mean() * 100:.1f}%")
    print(df_solar.head(24).tail(12))

    # Prepare data for plots, same weeks as wind and synthetic
    winter = df_solar.loc["2023-01-02":"2023-01-08 23:00"]
    summer = df_solar.loc["2023-06-12":"2023-06-18 23:00"]
    monthly_cf = df_solar.groupby(df_solar.index.month)["cf"].mean()
    print(monthly_cf.round(3))

    # One figure, 3 subplots stacked, constrained_layout prevents overlap
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)
    fig.suptitle("Method 2 (Real PVGIS 2023): Cologne Solar 200 MWp", fontweight="bold", fontsize=13)

    # Subplot 1: Winter week Jan 2-8, 2023
    axes[0].plot(winter.index, winter["solar_mw"], color="darkorange", linewidth=1.6)
    axes[0].set_title("Winter Week: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Solar Power (MW)")
    axes[0].set_ylim(0, 210)
    axes[0].grid(True, alpha=0.3)

    # Subplot 2: Summer week Jun 12-18, 2023
    axes[1].plot(summer.index, summer["solar_mw"], color="darkorange", linewidth=1.6)
    axes[1].set_title("Summer Week: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Solar Power (MW)")
    axes[1].set_ylim(0, 210)
    axes[1].grid(True, alpha=0.3)

    # Short date labels on time plots, e.g. 02 Jan
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Subplot 3: Monthly average CF bar chart
    axes[2].bar(monthly_cf.index, monthly_cf.values, color="darkorange")
    axes[2].set_title("Monthly Average Solar CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Capacity Factor")
    axes[2].set_xticks(range(1, 13))
    axes[2].set_ylim(0, 0.30)
    axes[2].grid(axis="y", alpha=0.3)

    # Extra vertical space, save, show once only
    fig.subplots_adjust(hspace=0.6)
    fig.savefig("solar_real_plots.png", dpi=300, bbox_inches="tight")
    plt.show()