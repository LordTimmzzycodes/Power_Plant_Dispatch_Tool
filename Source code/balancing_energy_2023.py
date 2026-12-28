import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ================= Load day-ahead dispatch =================
df = pd.read_csv("dispatch_hourly_2023.csv", parse_dates=["timestamp"])
df["planned_MW"] = df["residual_real"].clip(lower=0)

# ================= 1. Balancing: forecast imbalance =================
# Day-ahead forecast errors: demand 2.5%, wind 8%, solar 10% (std dev)
rng = np.random.default_rng(42)
imbalance = (rng.normal(0, 0.025, len(df)) * df["demand_direct"].to_numpy()
             - rng.normal(0, 0.080, len(df)) * df["wind_real"].to_numpy()
             - rng.normal(0, 0.100, len(df)) * df["solar_real"].to_numpy())

# Stress event: unplanned winter evening peak
event = (df["timestamp"] >= "2023-01-18 17:00") & (df["timestamp"] <= "2023-01-18 20:00")
imbalance = np.where(event, imbalance + 80.0, imbalance)

df["actual_MW"] = np.clip(df["planned_MW"] + imbalance, 0, None)
df["imbalance_MW"] = df["actual_MW"] - df["planned_MW"]
df["pos_MW"] = df["imbalance_MW"].clip(lower=0)
df["neg_MW"] = -df["imbalance_MW"].clip(upper=0)

POS_PRICE, NEG_PRICE = 140.0, 60.0
pos_gwh, neg_gwh = df["pos_MW"].sum() / 1000, df["neg_MW"].sum() / 1000
net_cost = (df["pos_MW"].sum() * POS_PRICE - df["neg_MW"].sum() * NEG_PRICE) / 1e6
imb_99 = df["imbalance_MW"].abs().quantile(0.99)

# ================= 2. Flexibility: planned ramp =================
df["planned_ramp_MW_h"] = df["planned_MW"].diff()
ramp_99 = df["planned_ramp_MW_h"].abs().quantile(0.99)

# ================= Summary =================
print("=== BALANCING / CONTROL ENERGY 2023 ===")
print(f"Planned residual energy : {df['planned_MW'].sum()/1000:.1f} GWh")
print(f"Actual residual energy  : {df['actual_MW'].sum()/1000:.1f} GWh")
print(f"Positive balancing      : {pos_gwh:.2f} GWh, {(df['pos_MW']>1).sum()} h, peak {df['pos_MW'].max():.1f} MW")
print(f"Negative balancing      : {neg_gwh:.2f} GWh, {(df['neg_MW']>1).sum()} h, peak {df['neg_MW'].max():.1f} MW")
print(f"Net balancing cost      : {net_cost:.2f} Mio EUR at +140 / -60 EUR/MWh")
print(f"Reserve need 99th pct   : {imb_99:.1f} MW imbalance")
print(f"Planned ramp 99th pct   : {ramp_99:.1f} MW/h scheduled flexibility")
print(f"Flexible capacity       : 430 MW excl import (Merheim 30 + Niehl 2 250 + Peaker 150)")
print(f"Peaker break-even       : 15000 EUR/MW/year capacity payment")

summary = pd.DataFrame({
    "metric": ["planned_GWh", "actual_GWh", "pos_balancing_GWh", "neg_balancing_GWh",
               "pos_peak_MW", "neg_peak_MW", "net_cost_MioEUR",
               "reserve_99pct_MW", "ramp_99pct_MW_h"],
    "value": [df["planned_MW"].sum()/1000, df["actual_MW"].sum()/1000,
              pos_gwh, neg_gwh, df["pos_MW"].max(), df["neg_MW"].max(),
              net_cost, imb_99, ramp_99]})
summary.to_csv("balancing_summary_2023.csv", index=False)
df.to_csv("balancing_hourly_2023.csv", index=False)

# ================= Plot 1: Event week =================
week = df[(df["timestamp"] >= "2023-01-16") & (df["timestamp"] < "2023-01-23")]
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True, constrained_layout=True)
fig.suptitle("Balancing Energy: Planned vs Actual Residual, 16-22 Jan 2023",
             fontsize=13, fontweight="bold")

axes[0].plot(week["timestamp"], week["planned_MW"], color="steelblue", lw=1.8,
             label="Planned residual (day-ahead)")
axes[0].plot(week["timestamp"], week["actual_MW"], color="black", lw=1.2, ls="--",
             label="Actual residual (real-time)")
axes[0].axvspan(pd.Timestamp("2023-01-18 17:00"), pd.Timestamp("2023-01-18 20:00"),
                color="red", alpha=0.15, label="+80 MW event")
axes[0].set_ylabel("Power [MW]")
axes[0].set_title("(a) Forecast deviation = gap between lines", loc="left")
axes[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
axes[0].grid(alpha=0.3)

axes[1].fill_between(week["timestamp"], 0, week["pos_MW"], color="crimson", alpha=0.8,
                     label="Positive balancing, ramp up")
axes[1].fill_between(week["timestamp"], 0, -week["neg_MW"], color="seagreen", alpha=0.8,
                     label="Negative balancing, ramp down")
axes[1].axhline(imb_99, color="darkred", ls=":", lw=1.5,
                label=f"99th pct reserve {imb_99:.0f} MW")
axes[1].axhline(-imb_99, color="darkgreen", ls=":", lw=1.5)
peak = week.loc[week["pos_MW"].idxmax()]
axes[1].annotate(f"Event peak {peak['pos_MW']:.0f} MW",
                 xy=(peak["timestamp"], peak["pos_MW"]), xytext=(15, 10),
                 textcoords="offset points", arrowprops=dict(arrowstyle="->"),
                 fontweight="bold")
axes[1].set_ylabel("Balancing power [MW]")
axes[1].set_title("(b) Activated balancing = actual minus planned", loc="left")
axes[1].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
axes[1].grid(alpha=0.3)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
axes[1].xaxis.set_major_locator(mdates.DayLocator())
fig.savefig("balancing_event_week_2023.png", dpi=300, bbox_inches="tight")
plt.show()

# ================= Plot 2: Annual distribution + monthly volume =================
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
fig.suptitle("Balancing Need 2023: Distribution and Monthly Volume",
             fontsize=13, fontweight="bold")

axes[0].hist(df["imbalance_MW"], bins=60, color="slateblue", edgecolor="white")
axes[0].axvline(imb_99, color="red", ls="--", label=f"99th pct +{imb_99:.0f} MW")
axes[0].axvline(-imb_99, color="red", ls="--", label=f"99th pct -{imb_99:.0f} MW")
axes[0].axvline(0, color="black", lw=1)
axes[0].set_xlabel("Hourly imbalance [MW]")
axes[0].set_ylabel("Hours per year")
axes[0].set_title("(a) Most hours small, tails size reserve", loc="left")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

monthly = df.set_index("timestamp")[["pos_MW", "neg_MW"]].resample("ME").sum() / 1000
x = range(len(monthly))
axes[1].bar([i - 0.2 for i in x], monthly["pos_MW"], width=0.4,
            color="crimson", label="Positive GWh")
axes[1].bar([i + 0.2 for i in x], monthly["neg_MW"], width=0.4,
            color="seagreen", label="Negative GWh")
axes[1].set_xticks(x)
axes[1].set_xticklabels(monthly.index.strftime("%b"))
axes[1].set_ylabel("Balancing energy [GWh/month]")
axes[1].set_title("(b) Monthly balancing volume", loc="left")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

fig.savefig("balancing_annual_2023.png", dpi=300, bbox_inches="tight")
plt.show()