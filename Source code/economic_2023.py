import pandas as pd
import matplotlib.pyplot as plt

# Load dispatch results
df = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])
fleet = pd.read_csv("fleet_merit_order.csv")

# Fixed O&M assumption EUR/kW/year
fixed_om = {
    "Waste CHP": 80,
    "Biomass CHP": 60,
    "Niehl 3 CCGT": 25,
    "Merheim Engines": 30,
    "Niehl 2 CCGT": 25,
    "Grid Import": 0,
    "Gas Peaker": 15,
}

rows = []
for _, p in fleet.iterrows():
    name = p["name"]
    energy_mwh = df[name].sum()
    revenue = (df[name] * df["system_price_EUR_MWh"]).sum()
    var_cost = energy_mwh * p["marginal_cost"]
    gross_margin = revenue - var_cost
    fixed_cost = p["capacity_mw"] * 1000 * fixed_om[name]
    profit = gross_margin - fixed_cost
    avg_price = revenue / energy_mwh if energy_mwh > 0 else 0

    rows.append([name, energy_mwh/1000, avg_price,
                 revenue/1e6, var_cost/1e6, gross_margin/1e6,
                 fixed_cost/1e6, profit/1e6])
    print(f"{name:18s} {energy_mwh/1000:7.1f} GWh  "
          f"avg price {avg_price:6.2f}  margin {gross_margin/1e6:7.2f}  "
          f"fixed {fixed_cost/1e6:5.2f}  profit {profit/1e6:7.2f} Mio EUR")

cols = ["plant", "energy_GWh", "avg_captured_price_EUR_MWh",
        "revenue_MioEUR", "variable_cost_MioEUR", "gross_margin_MioEUR",
        "fixed_cost_MioEUR", "operating_profit_MioEUR"]
econ = pd.DataFrame(rows, columns=cols)
econ.to_csv("economics_2023.csv", index=False)

print(f"\nTotal revenue      : {econ['revenue_MioEUR'].sum():.2f} Mio EUR")
print(f"Total variable cost: {econ['variable_cost_MioEUR'].sum():.2f} Mio EUR")
print(f"Total gross margin : {econ['gross_margin_MioEUR'].sum():.2f} Mio EUR")
print(f"Total fixed cost   : {econ['fixed_cost_MioEUR'].sum():.2f} Mio EUR")
print(f"Total profit       : {econ['operating_profit_MioEUR'].sum():.2f} Mio EUR")
print("Note: profit excludes capital repayment / depreciation")

# Plot: gross margin vs fixed cost, profit as marker
plt.figure(figsize=(12, 6))
x = range(len(econ))
plt.bar([i-0.2 for i in x], econ["gross_margin_MioEUR"],
        width=0.4, label="Gross margin")
plt.bar([i+0.2 for i in x], econ["fixed_cost_MioEUR"],
        width=0.4, label="Fixed O&M cost")
plt.plot(x, econ["operating_profit_MioEUR"], color="black",
         marker="o", linewidth=2, label="Operating profit")
plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(x, econ["plant"], rotation=20, ha="right")
plt.ylabel("Mio EUR / year")
plt.title("Plant Economics 2023: Gross Margin, Fixed Cost, Profit")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("economics_2023.png", dpi=300)
plt.show()