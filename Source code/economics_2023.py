import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# ================= Load dispatch + fleet =================
df = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])
fleet_file = "fleet_merit_order.csv" if os.path.exists("fleet_merit_order.csv") else "cologne_fleet_merit_order.csv"
fleet = pd.read_csv(fleet_file)

fixed_om = {"Waste CHP": 80, "Biomass CHP": 60, "Niehl 3 CCGT": 25,
            "Merheim Engines": 30, "Niehl 2 CCGT": 25,
            "Grid Import": 0, "Import Day-Ahead": 0, "Gas Peaker": 15}

# ================= Economics calculation =================
rows = []
for _, p in fleet.iterrows():
    name = p["name"]
    if name not in df.columns:
        print(f"Skip missing column: {name}")
        continue
    energy = df[name].sum()
    revenue = (df[name] * df["system_price_EUR_MWh"]).sum()
    var_cost = energy * p["marginal_cost"]
    margin = revenue - var_cost
    fixed = p["capacity_mw"] * 1000 * fixed_om.get(name, 0)
    profit = margin - fixed
    captured = revenue / energy if energy > 0 else 0
    rows.append([name, p["capacity_mw"], p["marginal_cost"], energy/1000,
                 energy/p["capacity_mw"], captured, revenue/1e6, var_cost/1e6,
                 margin/1e6, fixed/1e6, profit/1e6])

econ = pd.DataFrame(rows, columns=[
    "plant", "capacity_MW", "marginal_cost", "energy_GWh", "full_load_h",
    "captured_price", "revenue_MioEUR", "var_cost_MioEUR",
    "gross_margin_MioEUR", "fixed_cost_MioEUR", "profit_MioEUR"])
econ.to_csv("economics_final_2023.csv", index=False)

print("=== PLANT ECONOMICS 2023 ===")
print(econ.round(2).to_string(index=False))
print(f"\nTotal revenue       : {econ.revenue_MioEUR.sum():.2f} Mio EUR")
print(f"Total variable cost : {econ.var_cost_MioEUR.sum():.2f} Mio EUR")
print(f"Total gross margin  : {econ.gross_margin_MioEUR.sum():.2f} Mio EUR")
print(f"Total fixed O&M     : {econ.fixed_cost_MioEUR.sum():.2f} Mio EUR")
print(f"Operating profit    : {econ.profit_MioEUR.sum():.2f} Mio EUR excl capital repayment")
loss = econ[econ.profit_MioEUR < 0]
print("Loss-making plants  :", ", ".join(loss.plant) if len(loss) else "none")

# ================= Plot 1: Margin vs fixed cost =================
fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
x = np.arange(len(econ))
ax.bar(x-0.2, econ.gross_margin_MioEUR, width=0.4, color="seagreen", label="Gross margin")
ax.bar(x+0.2, econ.fixed_cost_MioEUR, width=0.4, color="crimson", alpha=0.8, label="Fixed O&M")
ax.plot(x, econ.profit_MioEUR, color="black", marker="o", lw=2, label="Operating profit")
for xi, v in zip(x, econ.profit_MioEUR):
    ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points",
                xytext=(0, 8 if v >= 0 else -14), ha="center", fontweight="bold")
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(econ.plant, rotation=20, ha="right")
ax.set_ylabel("Mio EUR / year")
ax.set_title("Plant Economics 2023: Margin Must Cover Fixed Cost",
             fontsize=13, fontweight="bold")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.savefig("economics_margin_2023.png", dpi=300, bbox_inches="tight")
plt.show()

# ================= Plot 2: Captured price vs marginal cost =================
plot_econ = econ[econ["energy_GWh"] > 0.01].copy()
print("\nPlot 2 plants:", list(plot_econ["plant"]))

fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
y = np.arange(len(plot_econ))
ax.hlines(y, plot_econ["marginal_cost"], plot_econ["captured_price"],
          color="grey", lw=3, alpha=0.6)
ax.scatter(plot_econ["marginal_cost"], y, color="crimson", s=90,
           label="Marginal cost", zorder=3)
ax.scatter(plot_econ["captured_price"], y, color="seagreen", s=90,
           label="Captured price", zorder=3)
for yi, mc, cp in zip(y, plot_econ["marginal_cost"], plot_econ["captured_price"]):
    ax.text(cp + 2, yi, f"spread {cp-mc:.1f}", va="center", fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(plot_econ["plant"])
ax.invert_yaxis()
ax.set_xlabel("EUR / MWh")
ax.set_title("Captured Price vs Marginal Cost: Green Right of Red = Earns Margin",
             fontsize=13, fontweight="bold")
ax.legend()
ax.grid(axis="x", alpha=0.3)
fig.savefig("economics_captured_price_2023.png", dpi=300, bbox_inches="tight")
plt.show()

print("Saved economics_final_2023.csv + 2 plots")