import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

fleet = pd.read_csv("cologne_fleet_merit_order.csv")
base = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])

def run_dispatch(residual_mw, fleet_df):
    raw = residual_mw.copy()
    rem = np.clip(raw, 0, None).copy()
    price = np.zeros(len(rem))
    total_cost, import_gwh, peaker_h, emissions = 0.0, 0.0, 0, 0.0
    for _, p in fleet_df.iterrows():
        gen = np.minimum(rem, p["capacity_mw"])
        rem -= gen
        price = np.where(gen > 0.01, p["marginal_cost"], price)
        total_cost += gen.sum() * p["marginal_cost"]
        if "co2_factor" in fleet_df.columns and "efficiency" in fleet_df.columns:
            emissions += gen.sum() / p["efficiency"] * p["co2_factor"]
        if p["name"] in ["Import Day-Ahead", "Grid Import"]:
            import_gwh = gen.sum() / 1000
        if p["name"] == "Gas Peaker":
            peaker_h = int((gen > 0.01).sum())
    return {
        "residual_GWh": round(np.clip(raw, 0, None).sum()/1000, 1),
        "peak_MW": round(np.clip(raw, 0, None).max(), 1),
        "surplus_GWh": round(np.clip(-raw, 0, None).sum()/1000, 2),
        "surplus_h": int((raw < 0).sum()),
        "unmet_MWh": round(rem.sum(), 1),
        "cost_Mio_EUR": round(total_cost/1e6, 2),
        "mean_price_EUR_MWh": round(price.mean(), 2),
        "import_GWh": round(import_gwh, 1),
        "peaker_hours": peaker_h,
        "co2_kt": round(emissions/1000, 1),
        "ramp99_MW_h": round(np.nanpercentile(np.abs(np.diff(np.clip(raw,0,None))), 99), 1),
    }

res_base = base["residual_real"].to_numpy(dtype=float)

jan_mask = ((base["timestamp"] >= "2023-01-16") & (base["timestamp"] < "2023-01-23")).to_numpy()
res_peak = res_base + np.where(jan_mask, 0.20 * base["demand_direct"].to_numpy(), 0.0)

jul_mask = ((base["timestamp"] >= "2023-07-17") & (base["timestamp"] < "2023-07-24")).to_numpy()
res_low_pv = res_base + np.where(jul_mask, 0.80 * base["solar_real"].to_numpy(), 0.0)

hour = base["timestamp"].dt.hour.to_numpy()
ev_shape = np.where((hour >= 17) & (hour <= 22), 1.6, 0.7)
ev_shape = ev_shape / ev_shape.mean()
demand_future = base["demand_direct"].to_numpy() * (1.0 + 0.10 * ev_shape)
re_future = 2.0 * (base["wind_real"].to_numpy() + base["solar_real"].to_numpy())
res_future_raw = demand_future - re_future

# Battery 100 MW / 400 MWh: charge surplus or low residual, discharge peak >650 MW
BATT_POWER, BATT_ENERGY, EFF = 100.0, 400.0, 0.90
soc, charged, discharged = 0.0, 0.0, 0.0
res_future = res_future_raw.copy()
for t in range(len(res_future)):
    if res_future[t] < 350 and soc < BATT_ENERGY:
        charge = min(350 - res_future[t], BATT_POWER, (BATT_ENERGY - soc) / EFF)
        charge = max(charge, 0)
        soc += charge * EFF
        charged += charge
        res_future[t] += charge
    elif res_future[t] > 650 and soc > 0:
        discharge = min(res_future[t] - 650, BATT_POWER, soc)
        soc -= discharge
        discharged += discharge
        res_future[t] -= discharge

print(f"Battery charged {charged/1000:.1f} GWh, discharged {discharged/1000:.1f} GWh, "
      f"equivalent cycles {discharged/BATT_ENERGY:.0f}/year")

scenarios = {
    "1. Base 2023": res_base,
    "2. Demand Peak +20% Jan": res_peak,
    "3. Low PV -80% Jul": res_low_pv,
    "4. Future RE+EV+Batt": res_future,
}
results = []
for label, series in scenarios.items():
    r = run_dispatch(series, fleet)
    r["scenario"] = label
    results.append(r)

summary = pd.DataFrame(results).set_index("scenario")
summary["cost_delta_Mio_EUR"] = summary["cost_Mio_EUR"] - summary["cost_Mio_EUR"].iloc[0]
print("\n=== REQUIRED SCENARIOS COMPARISON ===")
print(summary.to_string())
summary.to_csv("scenarios_summary_2023.csv")

fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
fig.suptitle("Cologne Dispatch: Required Scenario Comparison", fontsize=14, fontweight="bold")

w_jan, w_jul = base[jan_mask], base[jul_mask]

axes[0,0].plot(w_jan["timestamp"], res_base[jan_mask], label="Base 2023", color="steelblue", lw=1.4)
axes[0,0].plot(w_jan["timestamp"], res_peak[jan_mask], label="+20% demand peak", color="crimson", lw=1.6, ls="--")
axes[0,0].axhline(803, color="black", ls=":", label="Local fleet 803 MW")
axes[0,0].axhline(1103, color="darkred", ls="--", label="Fleet + import 1103 MW")
axes[0,0].set_title("(a) Winter demand peak, 16-22 Jan", loc="left", fontweight="bold")
axes[0,0].set_ylabel("Residual [MW]"); axes[0,0].legend(fontsize=8); axes[0,0].grid(alpha=0.3)
axes[0,0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

axes[0,1].plot(w_jul["timestamp"], res_base[jul_mask], label="Base 2023", color="steelblue", lw=1.4)
axes[0,1].plot(w_jul["timestamp"], res_low_pv[jul_mask], label="-80% summer PV", color="darkorange", lw=1.6, ls="--")
axes[0,1].fill_between(w_jul["timestamp"], res_base[jul_mask], res_low_pv[jul_mask],
                       color="darkorange", alpha=0.25, label="Lost PV, extra residual")
axes[0,1].set_title("(b) Low summer PV, 17-23 Jul", loc="left", fontweight="bold")
axes[0,1].set_ylabel("Residual [MW]"); axes[0,1].legend(fontsize=8); axes[0,1].grid(alpha=0.3)
axes[0,1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

axes[1,0].plot(w_jul["timestamp"], res_base[jul_mask], label="Base 2023", color="steelblue", lw=1.4)
axes[1,0].plot(w_jul["timestamp"], res_future_raw[jul_mask], label="Future, no battery", color="seagreen", alpha=0.6)
axes[1,0].plot(w_jul["timestamp"], res_future[jul_mask], label="Future + battery", color="darkgreen", lw=1.6, ls="--")
axes[1,0].axhline(650, color="grey", ls=":", label="Battery discharge >650 MW")
axes[1,0].axhline(0, color="black", lw=0.8)
axes[1,0].set_title("(c) Future 2x RE + EV + battery, Jul week", loc="left", fontweight="bold")
axes[1,0].set_ylabel("Residual [MW]"); axes[1,0].legend(fontsize=8); axes[1,0].grid(alpha=0.3)
axes[1,0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

colors = ["steelblue", "crimson", "darkorange", "darkgreen"]
bars = axes[1,1].bar(summary.index, summary["cost_Mio_EUR"], color=colors, edgecolor="black", alpha=0.85)
axes[1,1].set_title("(d) Annual variable supply cost", loc="left", fontweight="bold")
axes[1,1].set_ylabel("Mio EUR / year")
axes[1,1].tick_params(axis="x", rotation=15)
axes[1,1].grid(axis="y", alpha=0.3)
axes[1,1].set_ylim(0, summary["cost_Mio_EUR"].max() * 1.18)
for bar, val, delta in zip(bars, summary["cost_Mio_EUR"], summary["cost_delta_Mio_EUR"]):
    axes[1,1].text(bar.get_x()+bar.get_width()/2, val+5,
                   f"{val:.1f}\n({delta:+.1f})", ha="center", fontweight="bold", fontsize=9)

fig.savefig("scenarios_comparison_2023.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved scenarios_summary_2023.csv + scenarios_comparison_2023.png")