import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

CO2_PRICE_2023 = 83.25
HEAT_PRICE = 50.0

# ---------- STEP 1: FLEET ----------
plants = [
    ("Waste CHP",        50, 0.25, -8.75, 0.000, 15.0, 0.500),
    ("Biomass CHP",      20, 0.30, 20.00, 0.000,  6.0, 0.900),
    ("Niehl 3 CCGT",    453, 0.58, 41.40, 0.202,  3.0, 0.585),
    ("Merheim Engines",  30, 0.42, 41.40, 0.202,  4.0, 1.100),
    ("Niehl 2 CCGT",    250, 0.52, 41.40, 0.202,  3.0, 0.500),
    ("Import Day-Ahead",300, 1.00, 95.18, 0.000,  0.0, 0.000),
    ("Gas Peaker",      150, 0.38, 41.40, 0.202,  5.0, 0.000),
]
fleet = pd.DataFrame(plants, columns=["name","capacity_mw","efficiency",
    "fuel_price","co2_factor","var_om","heat_ratio"])

fleet["fuel_cost_el"] = fleet["fuel_price"] / fleet["efficiency"]
fleet["co2_cost_el"] = fleet["co2_factor"] * CO2_PRICE_2023 / fleet["efficiency"]
fleet["heat_credit"] = fleet["heat_ratio"] * HEAT_PRICE
fleet["marginal_cost"] = (fleet["fuel_cost_el"] + fleet["co2_cost_el"]
                          + fleet["var_om"] - fleet["heat_credit"])
fleet.loc[fleet.name == "Waste CHP", "marginal_cost"] = 5.0

fleet = fleet.sort_values("marginal_cost").reset_index(drop=True)
fleet["cum_capacity_mw"] = fleet["capacity_mw"].cumsum()
fleet.to_csv("cologne_fleet_merit_order.csv", index=False)

print("=== STEP 1: FLEET & MERIT ORDER ===")
print(f"Total capacity: {fleet.capacity_mw.sum():.0f} MW vs 898 MW peak\n")
print(fleet[["name","capacity_mw","cum_capacity_mw","fuel_cost_el",
             "co2_cost_el","var_om","heat_credit","marginal_cost"]]
      .round(2).to_string(index=False))

# ---------- STEP 2: DISPATCH ----------
df = pd.read_csv("residual_load_2023.csv", parse_dates=["Unnamed: 0"])
df = df.rename(columns={"Unnamed: 0": "timestamp"})
print("\nColumns:", df.columns.tolist())
RES_COL = "residual_real"
residual = df[RES_COL].clip(lower=0).values

remaining = residual.copy()
for _, p in fleet.iterrows():
    df[p["name"]] = np.minimum(remaining, p["capacity_mw"])
    remaining = remaining - df[p["name"]].values
df["unmet_MW"] = remaining

price = np.zeros(len(df))
for _, p in fleet.iterrows():
    price = np.where(df[p["name"]] > 0.01, p["marginal_cost"], price)
df["system_price_EUR_MWh"] = price

print("\n=== STEP 2: DISPATCH RESULTS 2023 ===")
print(f"Residual: {residual.sum()/1000:.1f} GWh, peak {residual.max():.0f} MW, "
      f"unmet {remaining.sum():.1f} MWh\n")

rows, total_cost = [], 0
for _, p in fleet.iterrows():
    energy = df[p["name"]].sum()
    cost = energy * p["marginal_cost"]
    total_cost += cost
    rows.append([p["name"], p["capacity_mw"], p["marginal_cost"],
                 energy/1000, energy/p["capacity_mw"],
                 (df[p["name"]] > 0.01).sum(), cost/1e6])
    print(f"{p['name']:18s} {energy/1000:7.1f} GWh  "
          f"{energy/p['capacity_mw']:6.0f} full-load h  "
          f"{(df[p['name']]>0.01).sum():4d} h on  {cost/1e6:7.1f} Mio EUR")

print(f"\nTotal variable cost: {total_cost/1e6:.1f} Mio EUR")
print(f"Average supply cost: {total_cost/residual.sum():.2f} EUR/MWh")
print(f"System price mean {price.mean():.2f}, min {price.min():.1f}, "
      f"max {price.max():.1f} EUR/MWh")

pd.DataFrame(rows, columns=["plant","capacity_MW","cost_EUR_MWh","energy_GWh",
    "full_load_h","hours_on","cost_Mio_EUR"]).to_csv(
    "dispatch_summary_2023.csv", index=False)
df.to_csv("dispatch_hourly_2023.csv", index=False)

# ---------- PLOTS ----------
plt.figure(figsize=(12,6))
left = 0
for _, p in fleet.iterrows():
    plt.bar(left + p.capacity_mw/2, p.marginal_cost, width=p.capacity_mw,
            edgecolor="black",
            label=f"{p['name']} (€{p.marginal_cost:.1f}/MWh)")
    left += p.capacity_mw

plt.axvline(residual.mean(), color="red", ls="--",
            label=f"Mean residual ({residual.mean():.1f} MW)")
plt.axvline(residual.max(), color="darkred", ls=":",
            label=f"Peak residual ({residual.max():.1f} MW)")

plt.xlabel("Cumulative capacity [MW]")
plt.ylabel("Marginal cost [€/MWh]")
plt.title(f"Cologne Supply Area — RheinEnergie Merit Order Curve "
          f"(2023, CO$_2$ = €{CO2_PRICE_2023:.2f}/t)")
plt.legend(ncol=2, fontsize=9, loc="upper left")
plt.grid(axis="y", alpha=.3)
plt.tight_layout()
plt.savefig("merit_order.png", dpi=300)
plt.show()
plt.close()

for label, start, end in [("winter","2023-01-02","2023-01-08"),
                          ("summer","2023-06-12","2023-06-18")]:
    w = df[(df.timestamp >= start) & (df.timestamp < end)]
    plt.figure(figsize=(12,5))
    plt.stackplot(w.timestamp, [w[n] for n in fleet.name],
                  labels=list(fleet.name), alpha=.85)
    plt.plot(w.timestamp, w[RES_COL], color="black", lw=1, label="Residual")
    plt.ylabel("Power [MW]"); plt.title(f"Dispatch {label} week 2023")
    plt.legend(ncol=4, fontsize=8); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(f"dispatch_{label}_week.png", dpi=300); plt.show(); plt.close()

print("\nSaved CSVs + merit_order.png + winter/summer dispatch plots")