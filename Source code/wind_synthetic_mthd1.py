import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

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
    timestamps = pd.date_range(
        start=f"{year}-01-01 00:00",
        end=f"{year}-12-31 23:00",
        freq="h",
    )
    day_of_year = timestamps.dayofyear.to_numpy()

    # 2. Seasonal wind speed: stronger in winter, weaker in summer
    # Winter base = 6.35 + 1.0 = 7.35 m/s, Summer base = 6.35 - 1.0 = 5.35 m/s
    seasonal_wind = BASE_WIND + 1.0 * np.cos(2 * np.pi * (day_of_year - 15) / 365.0)

    # 3. Weather fronts: gamma noise, right-skewed, realistic for wind
    # Shape 1.5, scale 2/3 gives average multiplier 1.0
    # Smoothed over 6h rolling mean, fronts change gradually
    rng = np.random.default_rng(seed=101)  # fixed seed = reproducible
    raw_noise = rng.gamma(shape=1.5, scale=2/3, size=len(timestamps))
    weather_front = pd.Series(raw_noise).rolling(window=6, center=True, min_periods=1).mean().to_numpy()

    # 4. Combine to hourly wind speed in m/s
    # Divide by mean so average multiplier is exactly 1.0, no hidden bias
    wind_speed = seasonal_wind * weather_front / weather_front.mean()

    # 5. Convert wind speed -> hourly CF via power curve
    # Below 3 = 0, 3 to 12 = cubic, 12 to 25 = 1.0, above 25 = 0
    cf = np.array([power_curve(v) for v in wind_speed])

    # 6. Master formula: P = Capacity x CF(t) x Availability
    wind_mw = WIND_CAPACITY_MW * cf * AVAILABILITY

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
    print(f"Target CF:       {TARGET_CF * 100:.1f}%")
    print(f"Calibration Err: {(df_wind['cf'].mean() - TARGET_CF) * 100:+.2f} pp")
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

    # Combined 3-Panel Thesis Figure: Winter, Summer, Monthly
    # figsize height 9 fits laptop screen, saved PNG still 300 dpi
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    fig.suptitle("Method 1 (Synthetic 2023): Cologne Wind 350 MW", fontweight="bold", fontsize=13)

    # Panel (a): Winter Week Jan 2-8, 2023
    week = df_wind.loc["2023-01-02":"2023-01-08 23:00"]
    winter_mean = week["wind_mw"].mean()
    axes[0].plot(week.index, week["wind_mw"], color="teal", linewidth=1.8, label="Hourly wind power")
    axes[0].axhline(winter_mean, color="darkorange", linestyle="--", linewidth=1.8,
                    label=f"Weekly mean = {winter_mean:.0f} MW")
    axes[0].set_title("(a) Winter Week: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Wind Power (MW)")
    axes[0].set_ylim(0, 360)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    # Panel (b): Summer Week Jun 12-18, 2023
    week_summer = df_wind.loc["2023-06-12":"2023-06-18 23:00"]
    summer_mean = week_summer["wind_mw"].mean()
    axes[1].plot(week_summer.index, week_summer["wind_mw"], color="teal", linewidth=1.8, label="Hourly wind power")
    axes[1].axhline(summer_mean, color="darkorange", linestyle="--", linewidth=1.8,
                    label=f"Weekly mean = {summer_mean:.0f} MW")
    axes[1].set_title("(b) Summer Week: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Wind Power (MW)")
    axes[1].set_ylim(0, 360)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # Short date labels on time panels, e.g. 02 Jan
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Panel (c): Monthly average gross CF
    axes[2].bar(monthly.index, monthly["avg_cf"].values, color="teal")
    axes[2].set_title("(c) Monthly Average Gross CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Capacity Factor")
    axes[2].set_xticks(range(1, 13))
    axes[2].set_ylim(0, 0.45)
    axes[2].grid(axis="y", alpha=0.3)

    # Save, show once only
    fig.savefig("cologne_wind_method1_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()