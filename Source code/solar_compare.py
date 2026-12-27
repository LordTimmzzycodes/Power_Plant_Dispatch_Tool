import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Capacities, same assumptions both methods for fair comparison
PV_CAPACITY_MWP = 200.0

# Filenames from Method 1 synthetic and Method 2 real PVGIS code
SYNTHETIC_CSV = "cologne_solar_synthetic.csv"
REAL_CSV = "solar_real_pvgis_8760.csv"

def load_solar(csv_file: str) -> pd.DataFrame:
    """
    Load clean hourly solar table saved by Method 1 or Method 2 code.
    Both files must have timestamp index, cf column, solar_mw column.
    solar_mw is already net power, no availability applied in compare script.
    """
    # 1. Read CSV, first column is timestamp index
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    return df

if __name__ == "__main__":
    # 1. Load both, they already have same 8760 timestamps
    df_syn = load_solar(SYNTHETIC_CSV)
    df_real = load_solar(REAL_CSV)

    # 2. Numbers for thesis table, energy from net solar_mw column
    # Sum MW over 8760 hours = MWh, divide 1000 = GWh
    syn_total = df_syn["solar_mw"].sum() / 1000
    real_total = df_real["solar_mw"].sum() / 1000
    error = syn_total - real_total
    error_pct = error / real_total * 100

    # 3. Net CF from energy, fair comparison
    # Synthetic cf column is gross before 0.96, real cf is net after 14% PVGIS losses
    # Net CF = Energy / (Capacity x 8760), same definition both methods
    syn_net_cf = df_syn["solar_mw"].sum() / (PV_CAPACITY_MWP * 8760)
    real_net_cf = df_real["solar_mw"].sum() / (PV_CAPACITY_MWP * 8760)

    print("=== SOLAR COMPARISON: SYNTHETIC vs PVGIS REAL (2023) ===")
    print(f"Synthetic:      {syn_total:.1f} GWh, Net CF {syn_net_cf:.3f}, Peak {df_syn['solar_mw'].max():.1f} MW")
    print(f"PVGIS Real:     {real_total:.1f} GWh, Net CF {real_net_cf:.3f}, Peak {df_real['solar_mw'].max():.1f} MW")
    print(f"Error:          {error:.1f} GWh ({error_pct:.1f}%)")
    print(f"Synthetic Yield:{df_syn['solar_mw'].sum() / PV_CAPACITY_MWP:.0f} kWh/kWp")
    print(f"PVGIS Yield:    {df_real['solar_mw'].sum() / PV_CAPACITY_MWP:.0f} kWh/kWp")

    # 4. Monthly net CF for bar chart, solar_mw / capacity = net cf per hour
    monthly = pd.DataFrame({
        "Synthetic": df_syn.groupby(df_syn.index.month)["solar_mw"].mean() / PV_CAPACITY_MWP,
        "PVGIS Real": df_real.groupby(df_real.index.month)["solar_mw"].mean() / PV_CAPACITY_MWP,
    })
    print(monthly.round(3))

    # Prepare week data, end 23:00 includes last day full daytime
    summer_syn = df_syn.loc["2023-06-12":"2023-06-18 23:00"]
    summer_real = df_real.loc["2023-06-12":"2023-06-18 23:00"]
    winter_syn = df_syn.loc["2023-01-02":"2023-01-08 23:00"]
    winter_real = df_real.loc["2023-01-02":"2023-01-08 23:00"]

    # One figure, 3 subplots, constrained_layout prevents overlap
    fig, axes = plt.subplots(3, 1, figsize=(11, 11), constrained_layout=True)
    fig.suptitle("Cologne Solar Comparison: Synthetic vs PVGIS Real, 200 MWp", fontweight="bold", fontsize=13)

    # Panel (a): Summer week Jun 12-18, 2023
    axes[0].plot(summer_real.index, summer_real["solar_mw"], color="darkorange", linewidth=1.8, label="PVGIS Real (Method 2)")
    axes[0].plot(summer_syn.index, summer_syn["solar_mw"], color="blue", linewidth=1.2, linestyle="--", label="Synthetic (Method 1)")
    axes[0].set_title("(a) Summer Week: Jun 12-18, 2023", loc="left")
    axes[0].set_ylabel("Power (MW)")
    axes[0].set_ylim(0, 210)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Panel (b): Winter week Jan 2-8, 2023
    axes[1].plot(winter_real.index, winter_real["solar_mw"], color="darkorange", linewidth=1.8, label="PVGIS Real (Method 2)")
    axes[1].plot(winter_syn.index, winter_syn["solar_mw"], color="blue", linewidth=1.2, linestyle="--", label="Synthetic (Method 1)")
    axes[1].set_title("(b) Winter Week: Jan 2-8, 2023", loc="left")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_ylim(0, 210)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Short date labels on time panels, e.g. 12 Jun
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Panel (c): Monthly net CF grouped bars, synthetic vs real side by side
    monthly.plot(kind="bar", ax=axes[2], color=["blue", "darkorange"])
    axes[2].set_title("(c) Monthly Average Net CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Net Capacity Factor")
    axes[2].set_ylim(0, 0.30)
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].grid(axis="y", alpha=0.3)

    # Save thesis figure, show once only, no tight_layout, no subplots_adjust
    fig.savefig("solar_comparison_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()