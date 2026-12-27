import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Fixed capacity for our Cologne supply area
WIND_CAPACITY_MW = 350.0

# Approximate installed onshore wind capacity in Amprion region, MW
# Denominator to convert fleet generation to CF, replace with exact value if found
AMPRION_WIND_CAPACITY_MW = 14000.0

# Exact downloaded SMARD filename, Amprion 2023 hourly
SMARD_CSV = "Realisierte_Erzeugung_202301010000_202401010000_Stunde.csv"
WIND_COL = "Wind Onshore [MWh] Berechnete Auflösungen"

def build_wind_from_smard(csv_file: str = SMARD_CSV) -> pd.DataFrame:
    """
    Method 2: Uses real hourly Amprion 2023 Onshore Wind data from SMARD.de.
    No 0.97 availability multiplier here because real-world outages and
    maintenance are already baked into SMARD's actual metered generation.
    """
    # 1. Read German SMARD CSV (';' separator, '.' thousands, ',' decimal)
    # Example: 6.316,75 in file means 6316.75
    # na_values=["-"] dash means missing, nuclear column after shutdown
    df = pd.read_csv(
        csv_file,
        sep=";",
        thousands=".",
        decimal=",",
        na_values=["-"],
    )

    # 2. Convert German date string into real timestamps
    # Datum von = date from, start of hour, format day.month.year hour:minute
    timestamps = pd.to_datetime(df["Datum von"], format="%d.%m.%Y %H:%M")

    # 3. Extract Wind Onshore MWh (= average MW for that hour)
    raw_wind_mw = pd.to_numeric(df[WIND_COL], errors="coerce").fillna(0.0).to_numpy()

    # 4. Normalize to dimensionless Capacity Factor CF(t)
    # Divide by installed fleet capacity 14000 MW, NOT by peak 10510 MW
    # Example first hour: 6316.75 / 14000 = 0.451
    cf = raw_wind_mw / AMPRION_WIND_CAPACITY_MW

    # 5. Scale to Cologne's 350 MW wind capacity (no extra 0.97!)
    # Example first hour: 350 x 0.451 = 157.9 MW
    cologne_wind_mw = WIND_CAPACITY_MW * cf

    return pd.DataFrame(
        {
            "smard_raw_mw": raw_wind_mw,
            "cf": cf,
            "wind_mw": cologne_wind_mw,
        },
        index=timestamps,
    )

if __name__ == "__main__":
    df_wind = build_wind_from_smard(SMARD_CSV)
    df_wind.to_csv("wind_real_smard_8760.csv")

    print("=== METHOD 2: REAL SMARD 2023 ONSHORE WIND ===")
    print(f"Hours loaded:   {len(df_wind)}")
    print(f"Total Energy:   {df_wind['wind_mw'].sum() / 1000:.2f} GWh")
    print(f"Avg CF:         {df_wind['cf'].mean() * 100:.1f}%")
    print(f"Peak Power:     {df_wind['wind_mw'].max():.1f} MW")
    print(df_wind.head())

    # Prepare data for plots
    winter = df_wind.loc["2023-01-02":"2023-01-08 23:00"]
    summer = df_wind.loc["2023-06-12":"2023-06-18 23:00"]
    monthly_cf = df_wind.groupby(df_wind.index.month)["cf"].mean()
    print(monthly_cf.round(3))

    # One figure, 3 subplots stacked, constrained_layout prevents overlap
    fig, axes = plt.subplots(3, 1, figsize=(10, 11), constrained_layout=True)
    fig.suptitle("Method 2 (Real SMARD 2023): Cologne Wind 350 MW", fontweight="bold", fontsize=13)

    # Subplot 1: Winter week Jan 2-8, 2023, same dates as synthetic
    axes[0].plot(winter.index, winter["wind_mw"], color="teal", linewidth=1.6)
    axes[0].set_title("Winter Week: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Wind Power (MW)")
    axes[0].set_ylim(0, 360)
    axes[0].grid(True, alpha=0.3)

    # Subplot 2: Summer week Jun 12-18, 2023, same dates as synthetic
    axes[1].plot(summer.index, summer["wind_mw"], color="teal", linewidth=1.6)
    axes[1].set_title("Summer Week: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Wind Power (MW)")
    axes[1].set_ylim(0, 360)
    axes[1].grid(True, alpha=0.3)

    # Short date labels on time plots, e.g. 02 Jan, prevents crowding
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Subplot 3: Monthly average CF bar chart
    axes[2].bar(monthly_cf.index, monthly_cf.values, color="teal")
    axes[2].set_title("Monthly Average Wind CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Capacity Factor")
    axes[2].set_xticks(range(1, 13))
    axes[2].set_ylim(0, 0.45)
    axes[2].grid(axis="y", alpha=0.3)

    # Extra vertical space between subplots, save, show once only
    fig.savefig("wind_real_plots.png", dpi=300, bbox_inches="tight")
    plt.show()