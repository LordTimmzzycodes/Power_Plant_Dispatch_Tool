import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])
fleet = pd.read_csv("cologne_fleet_merit_order.csv")
econ = pd.read_csv("economics_2023.csv")

# Buy price = import marginal cost from fleet file
import_price = fleet.loc[fleet["name"] == "Import Day-Ahead",
                         "marginal_cost"].values[0]
print(f"Buy price (Import Day-Ahead): {import_price:.2f} EUR/MWh\n")

rows = []
for _, p in fleet.iterrows():
    name = p["name"]
    if name == "Import Day-Ahead":
        continue
    e = econ[econ["plant"] == name].iloc[0]
    saving = import_price - p["marginal_cost"]          # EUR/MWh vs buying
    avoided = saving * e["energy_GWh"] * 1000 / 1e6     # Mio EUR/year
    decision = "MAKE" if saving > 0 else "BUY"
    keep = "KEEP" if e["operating_profit_MioEUR"] > 0 else "REVIEW / MOTHBALL?"
    rows.append([name, p["marginal_cost"], import_price, saving,
                 e["energy_GWh"], avoided,
                 e["operating_profit_MioEUR"], decision, keep])
    print(f"{name:18s} cost {p['marginal_cost']:6.2f}  saving {saving:+7.2f} EUR/MWh  "
          f"avoided {avoided:+7.2f} Mio  {decision:4s}  profit "
          f"{e['operating_profit_MioEUR']:+6.2f} Mio  {keep}")

cols = ["plant", "marginal_cost", "import_price", "saving_EUR_MWh",
        "energy_GWh", "avoided_purchase_MioEUR",
        "operating_profit_MioEUR", "hourly_decision", "longterm_decision"]
mob = pd.DataFrame(rows, columns=cols)
mob.to_csv("make_or_buy_2023.csv", index=False)

# Import usage statistics
imp = df["Import Day-Ahead"]
print(f"\nImport energy : {imp.sum()/1000:.1f} GWh")
print(f"Import hours  : {(imp > 0.01).sum()} h")
print(f"Import max    : {imp.max():.1f} MW")
print(f"Import cost   : {imp.sum()*import_price/1e6:.2f} Mio EUR")
print(f"Peaker hours  : {(df['Gas Peaker'] > 0.01).sum()} h")

# Plot marginal cost vs buy price
plt.figure(figsize=(12, 6))
colors = ["green" if s > 0 else "red" for s in mob["saving_EUR_MWh"]]
plt.bar(mob["plant"], mob["marginal_cost"], color=colors)
plt.axhline(import_price, color="black", linestyle="--",
            label=f"Buy price import {import_price:.2f} EUR/MWh")
for i, v in enumerate(mob["marginal_cost"]):
    plt.text(i, v + 3, f"{v:.1f}", ha="center", fontsize=9)
plt.ylabel("Marginal cost EUR/MWh")
plt.title("Make-or-Buy 2023: Own Marginal Cost vs Import Price")
plt.xticks(rotation=20, ha="right")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("make_or_buy_2023.png", dpi=300)
plt.show()