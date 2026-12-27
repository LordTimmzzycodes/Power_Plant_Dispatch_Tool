import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Fixed capacity for our Cologne supply area, same as PVGIS real
PV_CAPACITY_MWP = 200.0

# Synthetic is theoretical gross generation, availability applied
# 4% lost to dirt, inverter failure, maintenance
# Real PVGIS has 14% system losses already, no factor there, see documentation
AVAILABILITY = 0.96

# Peak summer CF at solar noon, clear sky, before availability
PEAK_SUMMER_CF = 0.78

def build_solar_synthetic(year: int = 2023) -> pd.DataFrame:
    """
    Method 1: Synthetic solar, Cologne 2023.
    Seasonal noon intensity x daily bell curve x random clouds.
    Seasonal winter value 0.40 represents tilted panel + diffuse light.
    Day length separately represents short winter day, no double counting.
    """
    # 1. Time, 8760 hours, 2023 not leap year
    timestamps = pd.date_range(start=f"{year}-01-01 00:00", periods=8760, freq="h")
    day_of_year = timestamps.dayofyear.to_numpy()  # 1 = Jan 1, 172 = Jun 21, 355 = Dec 21
    hour = timestamps.hour.to_numpy()              # 0 to 23

    # 2. Seasonal noon intensity, peak Jun 21, minimum Dec 21
    # (day - 80) shifts sin peak to day 172, 80 = Mar 21 equinox
    # CORRECTED: 0.70 + 0.30*sin, summer 1.0, winter 0.40
    # Old code 0.55 + 0.45*sin gave winter 0.10, double counted seasonality
    # because day length below already halves winter daily energy
    # Tilted 37 deg panel + diffuse light keep winter noon about 40% of summer
    seasonal = 0.70 + 0.30 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)

    # 3. Day length, 16 h summer, 8 h winter, Cologne approximate
    day_length = 12.0 + 4.0 * np.sin(2 * np.pi * (day_of_year - 80) / 365.0)
    half_day = day_length / 2.0

    # 4. Daily bell curve, 0 at night, 1 at solar noon 13:00
    # solar_angle = distance from noon divided by half day length
    # np.maximum(cos, 0) prevents negative value to power 1.5 warning
    solar_angle = (hour - 13.0) / half_day
    daily = np.where(
        np.abs(solar_angle) < 1.0,
        np.maximum(np.cos(solar_angle * np.pi / 2.0), 0.0) ** 1.5,
        0.0,
    )

    # 5. Clouds, random uniform 0.35 very cloudy to 1.0 clear sky
    # seed=42 reproducible, same random sequence every run
    # Mean cloud factor 0.675, independent each hour, known limitation
    rng = np.random.default_rng(seed=42)
    clouds = rng.uniform(0.35, 1.0, size=len(timestamps))

    # 6. Gross CF = peak x seasonal x daily x clouds, clip 0 to 1 safety
    cf = PEAK_SUMMER_CF * seasonal * daily * clouds
    cf = np.clip(cf, 0.0, 1.0)

    # 7. Net power, P = Capacity x CF x Availability
    solar_mw = PV_CAPACITY_MWP * cf * AVAILABILITY

    return pd.DataFrame(
        {
            "cf": cf,
            "solar_mw": solar_mw,
        },
        index=timestamps,
    )

if __name__ == "__main__":
    df_solar = build_solar_synthetic(year=2023)
    df_solar.to_csv("cologne_solar_synthetic.csv")

    # Net CF from energy, fair comparison with PVGIS real net CF
    net_cf = df_solar["solar_mw"].sum() / (PV_CAPACITY_MWP * 8760)

    print("=== METHOD 1: SYNTHETIC SOLAR (2023) ===")
    print(f"Hours loaded:   {len(df_solar)}")
    print(f"Total Energy:   {df_solar['solar_mw'].sum() / 1000:.1f} GWh")
    print(f"Specific Yield: {df_solar['solar_mw'].sum() / PV_CAPACITY_MWP:.0f} kWh/kWp")
    print(f"Peak Power:     {df_solar['solar_mw'].max():.1f} MW")
    print(f"Net Avg CF:     {net_cf * 100:.1f}%")
    print(df_solar.head(24).tail(12))

    # Prepare data for plots, same weeks as real PVGIS
    winter = df_solar.loc["2023-01-02":"2023-01-08 23:00"]
    summer = df_solar.loc["2023-06-12":"2023-06-18 23:00"]
    monthly_net_cf = df_solar.groupby(df_solar.index.month)["solar_mw"].mean() / PV_CAPACITY_MWP
    print(monthly_net_cf.round(3))

    # One figure, 3 subplots stacked, constrained_layout prevents overlap
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)
    fig.suptitle("Method 1 (Synthetic 2023): Cologne Solar 200 MWp", fontweight="bold", fontsize=13)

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

    # Subplot 3: Monthly average net CF bar chart
    axes[2].bar(monthly_net_cf.index, monthly_net_cf.values, color="darkorange")
    axes[2].set_title("Monthly Average Net Solar CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Net Capacity Factor")
    axes[2].set_xticks(range(1, 13))
    axes[2].set_ylim(0, 0.30)
    axes[2].grid(axis="y", alpha=0.3)

    # Save, show once only, no tight_layout, no subplots_adjust
    fig.savefig("solar_synthetic_plots.png", dpi=300, bbox_inches="tight")
    plt.show()