import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Input files, confirmed column names
DEMAND_CSV = "cologne_demand_both_methods.csv"  # demand_factor, demand_direct
WIND_SYN_CSV = "wind_synthetic_8760.csv"        # wind_mw
WIND_REAL_CSV = "wind_real_smard_8760.csv"      # wind_mw
SOLAR_SYN_CSV = "cologne_solar_synthetic.csv"   # solar_mw
SOLAR_REAL_CSV = "solar_real_pvgis_8760.csv"    # solar_mw

def load_series(csv_file: str, column: str) -> pd.Series:
    """
    Load one hourly MW column, assign clean 2023 timestamps by row order.
    File timestamps ignored because SMARD local time has DST duplicate hour,
    pandas cannot align duplicate index labels.
    All files chronological, 8760 rows, row order alignment is correct.
    """
    df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
    if len(df) != 8760:
        raise ValueError(f"Expected 8760 rows, got {len(df)} in {csv_file}")
    timestamps = pd.date_range(start="2023-01-01 00:00", periods=8760, freq="h")
    return pd.Series(df[column].to_numpy(dtype=float), index=timestamps)

if __name__ == "__main__":
    # 1. Load all components, same clean 8760 timestamps
    demand_factor = load_series(DEMAND_CSV, "demand_factor")
    demand_direct = load_series(DEMAND_CSV, "demand_direct")
    wind_syn = load_series(WIND_SYN_CSV, "wind_mw")
    wind_real = load_series(WIND_REAL_CSV, "wind_mw")
    solar_syn = load_series(SOLAR_SYN_CSV, "solar_mw")
    solar_real = load_series(SOLAR_REAL_CSV, "solar_mw")

    # 2. Build one master table
    # Synthetic system = factor demand + synthetic wind + synthetic solar
    # Real system = direct demand + SMARD wind + PVGIS solar
    df = pd.DataFrame({
        "demand_factor": demand_factor,
        "demand_direct": demand_direct,
        "wind_syn": wind_syn,
        "wind_real": wind_real,
        "solar_syn": solar_syn,
        "solar_real": solar_real,
    })

    # 3. Residual load formula, hour by hour
    # Residual(t) = Demand(t) - Wind(t) - Solar(t)
    # Positive = deficit, backup/import needed
    # Negative = surplus, storage/export/curtailment needed
    df["residual_syn"] = df["demand_factor"] - df["wind_syn"] - df["solar_syn"]
    df["residual_real"] = df["demand_direct"] - df["wind_real"] - df["solar_real"]
    df.to_csv("cologne_residual_both_systems.csv")

    # 4. Annual checks and duration curve deductions
    for label, demand_col, wind_col, solar_col, res_col in [
        ("Synthetic", "demand_factor", "wind_syn", "solar_syn", "residual_syn"),
        ("Real", "demand_direct", "wind_real", "solar_real", "residual_real"),
    ]:
        renewable = df[wind_col].sum() + df[solar_col].sum()
        surplus = -df.loc[df[res_col] < 0, res_col].sum()
        sorted_res = df[res_col].sort_values(ascending=False).to_numpy()
        print(f"=== {label.upper()} SYSTEM ===")
        print(f"Demand:          {df[demand_col].sum()/1000:.1f} GWh")
        print(f"Wind+Solar:      {renewable/1000:.1f} GWh")
        print(f"Coverage:        {renewable/df[demand_col].sum()*100:.1f}%")
        print(f"Residual energy: {df[res_col].sum()/1000:.1f} GWh")
        print(f"Residual avg:    {df[res_col].mean():.1f} MW")
        print(f"Residual peak:   {df[res_col].max():.1f} MW at {df[res_col].idxmax()}")
        print(f"Residual min:    {df[res_col].min():.1f} MW at {df[res_col].idxmin()}")
        print(f"Surplus hours:   {(df[res_col] < 0).sum()} hours, {surplus/1000:.2f} GWh surplus")
        print(f"Hours residual >800 MW: {(df[res_col] > 800).sum()}")
        print(f"Hours residual >500 MW: {(df[res_col] > 500).sum()}")
        print(f"Median residual, hour 4380 sorted: {sorted_res[4380]:.1f} MW")
        print()

    print(f"Demand peak direct: {df['demand_direct'].max():.1f} MW at {df['demand_direct'].idxmax()}")

    # 5. Duration curves, sort descending, lose time order, keep magnitude distribution
    # Area under curve = annual energy, left edge = peak capacity need
    demand_sorted = df["demand_direct"].sort_values(ascending=False).to_numpy()
    residual_real_sorted = df["residual_real"].sort_values(ascending=False).to_numpy()
    residual_syn_sorted = df["residual_syn"].sort_values(ascending=False).to_numpy()
    hours_sorted = range(8760)

    # Combined 3-Panel Thesis Figure
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    fig.suptitle("Cologne Residual Load: Real System Decomposition and Duration Curve",
                 fontweight="bold", fontsize=13)

    # Panel (a): Winter Week Jan 2-8, 2023, real system decomposed
    # Stack wind bottom + solar top, top of stack = total renewable
    # Gap between stack top and demand line = residual, also plotted red dashed
    winter = df.loc["2023-01-02":"2023-01-08 23:00"]
    axes[0].stackplot(winter.index, winter["wind_real"], winter["solar_real"],
                      labels=["Wind real, SMARD", "Solar real, PVGIS"],
                      colors=["teal", "orange"], alpha=0.65)
    axes[0].plot(winter.index, winter["demand_direct"], color="black",
                 linewidth=2.0, label="Demand direct, real")
    axes[0].plot(winter.index, winter["residual_real"], color="red",
                 linewidth=1.6, linestyle="--", label="Residual real")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("(a) Winter Week Real System: Jan 2-8, 2023", loc="left")
    axes[0].set_ylabel("Power (MW)")
    axes[0].set_ylim(-200, 1000)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", ncol=2, fontsize=8)

    # Panel (b): Summer Week Jun 12-18, 2023, real system decomposed
    # Solar midday stack pushes residual down, duck curve effect
    summer = df.loc["2023-06-12":"2023-06-18 23:00"]
    axes[1].stackplot(summer.index, summer["wind_real"], summer["solar_real"],
                      labels=["Wind real, SMARD", "Solar real, PVGIS"],
                      colors=["teal", "orange"], alpha=0.65)
    axes[1].plot(summer.index, summer["demand_direct"], color="black",
                 linewidth=2.0, label="Demand direct, real")
    axes[1].plot(summer.index, summer["residual_real"], color="red",
                 linewidth=1.6, linestyle="--", label="Residual real")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("(b) Summer Week Real System: Jun 12-18, 2023", loc="left")
    axes[1].set_ylabel("Power (MW)")
    axes[1].set_ylim(-200, 1000)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", ncol=2, fontsize=8)

    # Short date labels on time panels
    for ax in axes[:2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.xaxis.set_major_locator(mdates.DayLocator())

    # Panel (c): Load duration curve vs residual load duration curves
    # Sorted descending, x is rank hour, not calendar time
    axes[2].plot(hours_sorted, demand_sorted, color="black",
                 linewidth=1.8, label="Demand direct, sorted")
    axes[2].plot(hours_sorted, residual_real_sorted, color="darkorange",
                 linewidth=1.8, label="Residual real, sorted")
    axes[2].plot(hours_sorted, residual_syn_sorted, color="teal",
                 linewidth=1.2, linestyle="--", label="Residual synthetic, sorted")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_title("(c) Residual Load Duration Curve, 8,760 Hours Sorted Descending", loc="left")
    axes[2].set_xlabel("Sorted Hours of Year")
    axes[2].set_ylabel("Power (MW)")
    axes[2].set_xlim(0, 8760)
    axes[2].set_ylim(-200, 1000)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    # Save thesis figure, show once only
    fig.savefig("cologne_residual_comparison_thesis.png", dpi=300, bbox_inches="tight")
    plt.show()