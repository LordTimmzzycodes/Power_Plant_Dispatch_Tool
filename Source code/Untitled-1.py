import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# 1. Load your sorted Merit Order fleet and real 2023 residual load
fleet = pd.read_csv("cologne_fleet_merit_order.csv")
df = pd.read_csv("cologne_residual_both_systems.csv", index_col=0, parse_dates=True)

residual = df["residual_real"].clip(lower=0).to_numpy()
surplus = (-df["residual_real"].clip(upper=0)).to_numpy()
remaining = residual.copy()

# 2. Hour-by-hour Merit Order dispatch (cheapest -> most expensive)
system_price = np.zeros(len(df))
total_cost_eur = 0.0
summary_rows = []
plant_names = fleet["name"].tolist()

for _, row in fleet.iterrows():
    name = row["name"]
    cap = row["capacity_mw"]
    mc = row["marginal_cost"]

    gen_mw = np.minimum(remaining, cap)
    df[name] = gen_mw
    remaining = remaining - gen_mw

    # System marginal price = marginal cost of the last plant active this hour
    system_price = np.where(gen_mw > 0.01, mc, system_price)

    energy_mwh = gen_mw.sum()
    plant_cost = energy_mwh * mc
    total_cost_eur += plant_cost

    summary_rows.append(
        {
            "plant": name,
            "capacity_mw": cap,
            "marginal_cost_eur_mwh": mc,
            "energy_gwh": energy_mwh / 1000.0,
            "full_load_h": energy_mwh / cap,
            "hours_on": int((gen_mw > 0.01).sum()),
            "cost_mio_eur": plant_cost / 1e6,
        }
    )

df["unmet_mw"] = remaining
df["system_price_eur_mwh"] = system_price

# 3. Print annual dispatch summary
summary = pd.DataFrame(summary_rows)
print("=== STEP 3: 8,760-HOUR DISPATCH SUMMARY (2023, REAL SYSTEM) ===")
print(f"Total residual energy: {residual.sum() / 1000:.1f} GWh")
print(f"Peak residual load:    {residual.max():.1f} MW")
print(f"Unmet energy:          {df['unmet_mw'].sum():.2f} MWh  (should be 0.00!)")
print(f"Surplus energy:        {surplus.sum():.2f} MWh")
print(f"Total variable cost:   {total_cost_eur / 1e6:.1f} Mio EUR")
print(f"Avg residual cost:     {total_cost_eur / residual.sum():.2f} EUR/MWh")
print(
    f"Mean system price:     {df['system_price_eur_mwh'].mean():.2f} EUR/MWh "
    f"(min {df['system_price_eur_mwh'].min():.1f}, max {df['system_price_eur_mwh'].max():.1f})"
)
print()
print(summary.round(2).to_string(index=False))

summary.to_csv("dispatch_summary_2023.csv", index=False)
df.to_csv("dispatch_hourly_2023.csv")

# 4. Plot 1: Merit Order Step Curve with Mean & Peak Residual Load
plt.figure(figsize=(10, 5))
x_start = 0.0
for _, row in fleet.iterrows():
    plt.bar(
        x=x_start,
        height=row["marginal_cost"],
        width=row["capacity_mw"],
        align="edge",
        edgecolor="black",
        label=f"{row['name']} (€{row['marginal_cost']:.1f}/MWh)",
    )
    x_start += row["capacity_mw"]

plt.axvline(residual.mean(), color="red", linestyle="--", linewidth=1.6, label=f"Mean residual ({residual.mean():.1f} MW)")
plt.axvline(residual.max(), color="darkred", linestyle=":", linewidth=1.8, label=f"Peak residual ({residual.max():.1f} MW)")
plt.title("Cologne Supply Area — RheinEnergie Merit Order Curve (2023, CO₂ = €83.25/t)")
plt.xlabel("Cumulative Installed Capacity (MW)")
plt.ylabel("Short-Run Marginal Cost (€/MWh)")
plt.xlim(0, fleet["capacity_mw"].sum())
plt.grid(True, axis="y", alpha=0.3)
plt.legend(loc="upper left", fontsize=8.5, ncol=2)
plt.tight_layout()
plt.savefig("merit_order_cologne_2023.png", dpi=300)

# 5. Plot 2: Winter & Summer Dispatch Weeks
fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), constrained_layout=True)
fig.suptitle("Cologne 2023: Hourly Dispatch by Power Plant (Real System)", fontweight="bold", fontsize=13)

for ax, start, end, title in [
    (axes[0], "2023-01-02", "2023-01-08 23:00", "(a) Winter Week: Jan 2–8, 2023"),
    (axes[1], "2023-06-12", "2023-06-18 23:00", "(b) Summer Week: Jun 12–18, 2023"),
]:
    week = df.loc[start:end]
    ax.stackplot(week.index, [week[p] for p in plant_names], labels=plant_names, alpha=0.85)
    ax.plot(week.index, week["residual_real"], color="black", linewidth=1.3, linestyle="--", label="Residual Load")
    ax.set_title(title, loc="left")
    ax.set_ylabel("Power (MW)")
    ax.set_ylim(0, 1000)
    ax.grid(True, alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.legend(loc="upper right", ncol=4, fontsize=8)

fig.savefig("dispatch_weeks_2023.png", dpi=300, bbox_inches="tight")
plt.show()