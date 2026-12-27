import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Fixed physical parameters
WIND_CAPACITY_MW = 350.0   # Installed onshore wind capacity (MW)
AVAILABILITY = 0.97        # 97% technical availability (3% lost to maintenance)
TARGET_CF = 0.19           # German onshore wind average CF, for calibration
BASE_WIND = 6.35           # Calibrated base wind speed (m/s), Option B trial result

def power_curve(v: float) -> float:
    """
    Physical power curve for a typical onshore turbine.
    Cut-in 3 m/s, Rated 12 m/s, Cut-out 25 m/s.
    Between 3 and 12 m/s power grows with v^3.
    Denominator (12^3 - 3^3) is constant, numerator changes hourly with v.
    """
    if v < 3 or v >= 25:
        return 0.0
    elif v < 12:
        return (v**3 - 3**3) / (12**3 - 3**3)
    else:
        return 1.0

def build_wind_synthetic(year: int = 2023) -> pd.DataFrame:
    """
    Method 1: Synthetic onshore wind, Option B.
    Gamma weather fronts + seasonal cos + physical power curve.
    Calibration by base wind speed trial, NO CF scaling, NO CF clipping.
    Base 6.35 m/s gives gross CF 0.191, closest to target 0.19.
    """
    # 1. Create all 8,760 hourly timestamps
    # Pandas date_range is like SQL calendar table, one row per hour
    timestamps = pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year}-12-31 23:00",
        freq="h",
    )
    # Day number 1 to 365 for each hour, needed to know winter or summer
    day_of_year = timestamps.dayofyear.to_numpy()

    # 2. Seasonal wind speed: stronger in winter, weaker in summer
    # Cos wave between +1 and -1, peak shifted to Jan 15 by minus 15
    # Winter base = 6.35 + 1.0 = 7.35 m/s, Summer base = 6.35 - 1.0 = 5.35 m/s
    seasonal_wind = BASE_WIND + 1.0 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)

    # 3. Weather fronts: gamma noise, right-skewed, realistic for wind
    # Many calm/normal multipliers, few storm multipliers, never negative
    # Shape 1.5, scale 2/3 gives average multiplier 1.0, more spread than shape 2.0
    # Smoothed over 6h rolling mean, fronts change gradually, extremes survive
    rng = np.random.default_rng(seed=101)  # fixed seed = reproducible
    raw_noise = rng.gamma(shape=1.5, scale=2/3, size=len(timestamps))
    weather_front = pd.Series(raw_noise).rolling(window=6, center=True, min_periods=1).mean().to_numpy()

    # 4. Combine to hourly wind speed in m/s
    # Wind speed = seasonal base x weather multiplier
    # Divide by mean so average multiplier is exactly 1.0, no hidden bias
    wind_speed = seasonal_wind * weather_front / weather_front.mean()

    # 5. Convert wind speed -> hourly CF via power curve
    # Each hour: below 3 = 0, 3 to 12 = cubic, 12 to 25 = 1.0, above 25 = 0
    # No scaling after this, power curve output is final CF, Option B
    cf = np.array([power_curve(v) for v in wind_speed])

    # 6. Master formula: P = Capacity x CF(t) x Availability
    # Yearly energy = sum(wind_mw), Average CF = energy / (capacity x 8760)
    wind_mw = WIND_CAPACITY_MW * cf * AVAILABILITY

    # Return pandas table, timestamp as index for date slicing and plotting
    return pd.DataFrame(
        {"wind_speed_ms": wind_speed, "cf": cf, "wind_mw": wind_mw},
        index=timestamps,
    )

if __name__ == "__main__":
    df_wind = build_wind_synthetic(year=2023)
    df_wind.to_csv("wind_synthetic_8760.csv")

    print("=== METHOD 1: SYNTHETIC WIND (2023) - OPTION B CALIBRATED ===")
    print(f"Capacity:        {WIND_CAPACITY_MW:.0f} MW")
    print(f"Base Wind:       {BASE_WIND:.2f} m/s")
    print(f"Total Energy:    {df_wind['wind_mw'].sum() / 1000:.1f} GWh")
    print(f"Full-Load Hours: {df_wind['wind_mw'].sum() / WIND_CAPACITY_MW:.0f} h")
    print(f"Gross Avg CF:    {df_wind['cf'].mean() * 100:.1f}%")
    print(f"Net Avg CF:      {df_wind['cf'].mean() * AVAILABILITY * 100:.1f}%")
    print(f"Check CF Formula:{df_wind['wind_mw'].sum() / (WIND_CAPACITY_MW * 8760):.3f}")
    print(f"Peak Power:      {df_wind['wind_mw'].max():.1f} MW")
    print(f"Mean Wind Speed: {df_wind['wind_speed_ms'].mean():.2f} m/s")
    print(f"Zero CF Hours:   {(df_wind['cf'] == 0).sum()} hours")
    print(f"Full Power Hours:{(df_wind['cf'] == 1).sum()} hours")

    # Monthly validation: winter months should have higher CF than summer
    monthly = df_wind.groupby(df_wind.index.month).agg(
        avg_cf=("cf", "mean"),
        energy_gwh=("wind_mw", lambda x: x.sum() / 1000)
    )
    print(monthly)

    # Combined 2-Panel Thesis Figure: Onshore Wind (Winter vs. Summer)
    # Dashed mean line shows average power, peak alone is misleading
    # Summer can have storm spikes, but winter average is still higher
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=False)

    # TOP PANEL (a): Winter Week (Jan 2-8, 2023)
    week = df_wind.loc["2023-01-02":"2023-01-08"]
    winter_mean = week["wind_mw"].mean()  # average MW that week
    axes[0].plot(week.index, week["wind_mw"], color="teal", linewidth=1.8, label="Hourly wind power")
    axes[0].axhline(winter_mean, color="darkorange", linestyle="--", linewidth=1.8,
                    label=f"Weekly mean = {winter_mean:.0f} MW")
    axes[0].set_title("(a) Method 1 Synthetic Wind: Winter Week (Jan 2-8, 2023)", fontweight="bold", loc="left")
    axes[0].set_ylabel("Wind Power (MW)")
    axes[0].set_ylim(0, 350)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # BOTTOM PANEL (b): Summer Week (Jun 12-18, 2023)
    # Spikes are occasional summer storm fronts, gamma tail multiplier > 2
    # Mean line proves summer average is lower despite high peaks
    week_summer = df_wind.loc["2023-06-12":"2023-06-18"]
    summer_mean = week_summer["wind_mw"].mean()  # average MW that week
    axes[1].plot(week_summer.index, week_summer["wind_mw"], color="teal", linewidth=1.8, label="Hourly wind power")
    axes[1].axhline(summer_mean, color="darkorange", linestyle="--", linewidth=1.8,
                    label=f"Weekly mean = {summer_mean:.0f} MW")
    axes[1].set_title("(b) Method 1 Synthetic Wind: Summer Week (Jun 12-18, 2023)", fontweight="bold", loc="left")
    axes[1].set_ylabel("Wind Power (MW)")
    axes[1].set_ylim(0, 350)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("cologne_wind_method1_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()