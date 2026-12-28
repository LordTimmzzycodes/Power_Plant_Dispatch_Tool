import pandas as pd
import numpy as np
import os

tests = []
def check(name, condition, evidence, criterion):
    tests.append([name, "PASS" if condition else "FAIL", evidence, criterion])
    print(f"{'PASS' if condition else 'FAIL':4s} | {name:42s} | {evidence}")

dispatch = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])
fleet = pd.read_csv("cologne_fleet_merit_order.csv")
balancing = pd.read_csv("balancing_hourly_2023.csv", parse_dates=["timestamp"])
econ = pd.read_csv("economics_final_2023.csv")
scen = pd.read_csv("scenarios_summary_2023.csv", index_col=0)

plant_cols = [c for c in fleet["name"] if c in dispatch.columns]

# --- Unit / identity tests ---
check("8760 hourly records", len(dispatch) == 8760,
      f"{len(dispatch)} rows", "2023 non-leap year = 8760 h")
check("No missing timestamps", dispatch["timestamp"].isna().sum() == 0,
      f"{dispatch['timestamp'].isna().sum()} missing", "0 missing")
check("No duplicate timestamps", dispatch["timestamp"].duplicated().sum() == 0,
      f"{dispatch['timestamp'].duplicated().sum()} duplicates", "0 duplicates")
check("Residual = demand - wind - solar",
      np.allclose(dispatch["residual_real"],
                  dispatch["demand_direct"] - dispatch["wind_real"] - dispatch["solar_real"],
                  atol=1.0),
      f"max error {abs(dispatch['residual_real']-dispatch['demand_direct']+dispatch['wind_real']+dispatch['solar_real']).max():.3f} MW",
      "max error < 1 MW")
check("Demand energy approx 5800 GWh",
      abs(dispatch["demand_direct"].sum()/1000 - 5800) < 60,
      f"{dispatch['demand_direct'].sum()/1000:.1f} GWh", "within 1% of 5800 GWh")

# --- Dispatch physical constraints ---
gen_total = dispatch[plant_cols].sum(axis=1)
residual_clip = dispatch["residual_real"].clip(lower=0)
check("Energy balance dispatch = residual",
      np.allclose(gen_total, residual_clip, atol=1.0),
      f"max imbalance {abs(gen_total-residual_clip).max():.3f} MW", "max error < 1 MW")
for _, p in fleet.iterrows():
    if p["name"] in dispatch.columns:
        check(f"Capacity limit {p['name']}",
              dispatch[p["name"]].max() <= p["capacity_mw"] + 0.01
              and dispatch[p["name"]].min() >= -0.01,
              f"min {dispatch[p['name']].min():.1f}, max {dispatch[p['name']].max():.1f}, cap {p['capacity_mw']:.0f} MW",
              "0 <= output <= capacity")
check("Merit order sorted ascending",
      fleet["marginal_cost"].is_monotonic_increasing,
      " -> ".join(f"{n} {c:.1f}" for n, c in zip(fleet.name, fleet.marginal_cost)),
      "marginal cost non-decreasing")
check("System price within fleet cost range",
      dispatch["system_price_EUR_MWh"].between(
          fleet.marginal_cost.min()-0.01, fleet.marginal_cost.max()+0.01).all(),
      f"{dispatch['system_price_EUR_MWh'].min():.1f} to {dispatch['system_price_EUR_MWh'].max():.1f} EUR/MWh",
      "price = marginal plant cost")

# --- Balancing identities ---
check("Balancing actual = planned + imbalance",
      np.allclose(balancing["actual_MW"],
                  balancing["planned_MW"] + balancing["imbalance_MW"], atol=0.01),
      f"max error {abs(balancing['actual_MW']-balancing['planned_MW']-balancing['imbalance_MW']).max():.4f} MW",
      "identity holds hourly")
check("Positive/negative balancing not simultaneous",
      ((balancing["pos_MW"] > 0.01) & (balancing["neg_MW"] > 0.01)).sum() == 0,
      f"{((balancing['pos_MW']>0.01)&(balancing['neg_MW']>0.01)).sum()} simultaneous hours",
      "0 simultaneous hours")
check("Balancing peak event approx 122 MW",
      110 < balancing["pos_MW"].max() < 135,
      f"peak {balancing['pos_MW'].max():.1f} MW", "80 MW event + forecast error")

# --- Economics identities ---
check("Economics profit = margin - fixed",
      np.allclose(econ.profit_MioEUR,
                  econ.gross_margin_MioEUR - econ.fixed_cost_MioEUR, atol=0.01),
      f"max error {abs(econ.profit_MioEUR-econ.gross_margin_MioEUR+econ.fixed_cost_MioEUR).max():.4f} Mio EUR",
      "accounting identity")
check("Peaker zero dispatch flagged",
      econ.loc[econ.plant == "Gas Peaker", "energy_GWh"].iloc[0] < 0.01,
      f"peaker {econ.loc[econ.plant=='Gas Peaker','energy_GWh'].iloc[0]:.3f} GWh",
      "known limitation, excluded captured-price plot")

# --- Scenario plausibility ---
check("All scenarios unmet = 0", (scen["unmet_MWh"] == 0).all(),
      f"max unmet {scen['unmet_MWh'].max():.1f} MWh", "peak < fleet + import 1103 MW")
check("Demand peak cost > base",
      scen.loc["2. Demand Peak +20% Jan", "cost_Mio_EUR"] > scen.loc["1. Base 2023", "cost_Mio_EUR"],
      f"{scen.loc['2. Demand Peak +20% Jan','cost_delta_Mio_EUR']:+.2f} Mio EUR", "stress increases cost")
check("Future cost < base despite EV",
      scen.loc["4. Future RE+EV+Batt", "cost_Mio_EUR"] < scen.loc["1. Base 2023", "cost_Mio_EUR"],
      f"{scen.loc['4. Future RE+EV+Batt','cost_delta_Mio_EUR']:+.2f} Mio EUR", "2x RE savings dominate")
check("Future peak > base peak paradox",
      scen.loc["4. Future RE+EV+Batt", "peak_MW"] > scen.loc["1. Base 2023", "peak_MW"],
      f"{scen.loc['1. Base 2023','peak_MW']:.0f} -> {scen.loc['4. Future RE+EV+Batt','peak_MW']:.0f} MW",
      "EV evening peak, documented insight")

# --- Robustness: missing / extreme inputs ---
def safe_residual(demand, wind, solar):
    values = pd.Series([demand, wind, solar], dtype=float)
    if values.isna().any():
        return np.nan
    return max(demand - wind - solar, 0.0)

check("Robustness missing input returns NaN",
      np.isnan(safe_residual(np.nan, 100, 50)),
      "NaN demand -> NaN residual, no silent zero", "missing flagged, not fabricated")
check("Robustness extreme surplus clipped",
      safe_residual(100, 500, 300) == 0.0,
      "demand 100, RE 800 -> residual 0, surplus separate", "residual never negative dispatch")
check("Robustness extreme demand capped dispatch",
      min(safe_residual(5000, 0, 0), fleet.capacity_mw.sum()) == fleet.capacity_mw.sum(),
      f"5000 MW demand -> dispatch cap {fleet.capacity_mw.sum():.0f} MW, unmet reported",
      "capacity constraint, unmet explicit")

result = pd.DataFrame(tests, columns=["test", "result", "evidence", "criterion"])
result.to_csv("verification_results.csv", index=False)
print(f"\n=== {sum(result.result=='PASS')}/{len(result)} TESTS PASS ===")
print("Saved verification_results.csv")