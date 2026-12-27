import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Capacity, same assumption both methods for fair comparison
WIND_CAPACITY_MW = 350.0

# Filenames from Method 1 synthetic and Method 2 real SMARD code
SYNTHETIC_CSV = "wind_synthetic_8760.csv"
REAL_CSV = "wind_real_smard_8760.csv"

def load_wind(csv_file: str) -> pd.DataFrame:
    """
    Load clean hourly wind table saved by Method 1 or Method 2 code.
    Both files must have timestamp index, cf column, wind_mw column.
    wind_mw is already net power, no availability applied in compare script.
    Synthetic net includes 0.97, SMARD real measured already includes losses.
    """
    # 1. Read CSV, first column is timestamp index
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    return df

if __name__ == "__main__":
    # 1. Load both, they already have same 8760 timestamps
    df_syn = load_wind(SYNTHETIC_CSV)
    df_real = load_wind(REAL_CSV)

    # 2. Numbers for thesis table, energy from net wind_mw column
    syn_total = df_syn["wind_mw"].sum() / 1000
    real_total = df_real["wind_mw"].sum() / 1000
    error = syn_total - real_total
    error_pct = error / real_total * 100

    # 3. Net CF from energy, fair comparison
    # Synthetic cf column is gross before 0.97, real cf is net measured
    # Net CF = Energy / (Capacity x 8760), same definition both methods
    syn_net_cf = df_syn["wind_mw"].sum() / (WIND_CAPACITY_MW * 8760)
    real_net_cf = df_real["wind_mw"].sum() / (WIND_CAPACITY_MW * 8760)

    print("=== WIND COMPARISON: SYNTHETIC vs SMARD REAL (2023) ===")
    print(f"Synthetic:      {syn_total:.1f} GWh, Net CF {syn_net_cf:.3f}, Peak {df_syn['wind_mw'].max():.1f} MW")
    print(f"SMARD Real:     {real_total:.1f} GWh, Net CF {real_net_cf:.3f}, Peak {df_real['wind_mw'].max():.1f} MW")
    print(f"Error:          {error:.1f} GWh ({error_pct:.1f}%)")
    print(f"Synthetic FLH:  {df_syn['wind_mw'].sum() / WIND_CAPACITY_MW:.0f} h")
    print(f"SMARD FLH:      {df_real['wind_mw'].sum() / WIND_CAPACITY_MW:.0f} h")
    print(f"Synthetic Zero: {(df_syn['cf'] == 0).sum()} hours")
    print(f"SMARD Zero:     {(df_real['cf'] == 0).sum()} hours")

    # 4. Monthly net CF for bar chart, wind_mw / capacity = net cf per hour
    monthly = pd.DataFrame({
        "Synthetic": df_syn.groupby(df_syn.index.month)["wind_mw"].mean() / WIND_CAPACITY_MW,
        "SMARD Real": df_real.groupby(df_real.index.month)["wind_mw"].mean() / WIND_CAPACITY_MW,
    })
    print(monthly.round(3))

    # Prepare week data, end 23:00 includes last day full
    winter_syn = df_syn.loc["2023-01-02":"2023-01-08 23:00"]
    winter_real = df_real.loc["2023-01-02":"2023-01-08 23:00"]
    summer_syn = df_syn.loc["2023-06-12":"2023-06-18 23:00"]
    summer_real = df_real.loc["2023-06-12":"2023-06-18 23:00"]

    # One figure, 3 subplots, constrained_layout, height 9 fits screen
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    fig.suptitle("Cologne Wind Comparison: Synthetic vs SMARD Real, 350 MW", fontweight="bold", fontsize=13)

    # Panel (a): Winter week Jan 2-8, 2023
    axes[0].plot(winter_real.index, winter_real["wind_mw"], color="red", linewidth=1.8, label="SMARD Real (Method 2)")
    axes[0].plot(winter_syn.index, winter_syn["wind_mw"], color="teal", linewidth=1.2, linestyle="--", label="Synthetic (Method 1)")
    axes[0].set_title("(a) Winter Week: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Power (MW)")
    axes[0].set_ylim(0, 360)
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Panel (b): Summer week Jun 12-18, 2023
    axes[1].plot(summer_real.index, summer_real["wind_mw"], color="red", linewidth=1.8, label="SMARD Real (Method 2)")
    axes[1].plot(summer_syn.index, summer_syn["wind_mw"], color="teal", linewidth=1.2, linestyle="--", label="Synthetic (Method 1)")
    axes[1].set_title("(b) Summer Week: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_ylim(0, 360)
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Short date labels on time panels, e.g. 02 Jan
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Panel (c): Monthly net CF grouped bars
    monthly.plot(kind="bar", ax=axes[2], color=["teal", "red"])
    axes[2].set_title("(c) Monthly Average Net CF", loc="left")
    axes[2].set_xlabel("Month")
    axes[2].set_ylabel("Net Capacity Factor")
    axes[2].set_ylim(0, 0.45)
    axes[2].tick_params(axis="x", rotation=0)
    axes[2].grid(axis="y", alpha=0.3)

    # Save thesis figure, show once only
    fig.savefig("wind_comparison_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()