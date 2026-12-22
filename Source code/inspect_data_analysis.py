import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Auto-find CSV in Data folder
data_dir = Path("C:/Users/Zilla/Downloads/Cologne_Dispatch_Project/Data")
files = list(data_dir.glob("*.csv"))
print("Found files in Data:")
for f in files:
    print(" -", f.name)

# Use your 2023 processed file if present, else biggest CSV
target = [f for f in files if "2023" in f.name and "cologne" not in f.name.lower()]
if target:
    csv_path = target[0]
else:
    csv_path = max(files, key=lambda p: p.stat().st_size)
print(f"\nUsing: {csv_path.name}")

# Read - try comma, then semicolon
try:
    df = pd.read_csv(csv_path, sep=",", encoding="utf-8-sig")
    if len(df.columns) == 1:
        raise ValueError("1 column")
except Exception:
    df = pd.read_csv(csv_path, sep=";", encoding="latin1")

df.columns = [c.strip().lstrip("\ufeff").strip() for c in df.columns]
print("Columns:", df.columns.tolist())
print(df.head(2).to_string())

# Find load column
if "grid_load_mwh" in df.columns:
    cons_col = "grid_load_mwh"
elif any(c.startswith("Netzlast [MWh]") for c in df.columns):
    cons_col = [c for c in df.columns if c.startswith("Netzlast [MWh]")][0]
else:
    cons_col = df.columns[3]
print("Using load column:", cons_col)

# Fix German numbers if needed
s = df[cons_col].astype(str)
if s.str.contains(",").any():
    df["germany_mw"] = pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
else:
    df["germany_mw"] = pd.to_numeric(df[cons_col], errors="coerce")

# Datetime - use UTC column (clean ISO), convert to Berlin
if "interval_start_utc" in df.columns:
    df["datetime"] = pd.to_datetime(df["interval_start_utc"], utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
elif "interval_start_local" in df.columns:
    df["datetime"] = pd.to_datetime(df["interval_start_local"], format="%d.%m.%Y %H:%M", dayfirst=True)
elif "Datum von" in df.columns:
    df["datetime"] = pd.to_datetime(df["Datum von"], format="%d.%m.%Y %H:%M", dayfirst=True)
else:
    df["datetime"] = pd.to_datetime(df.iloc[:, 0], dayfirst=True)

df = df.sort_values("datetime").reset_index(drop=True)

# Keep only 2023 Berlin time - file has 1 extra row from 31.12.2022 UTC
df = df[df["datetime"].dt.year == 2023].reset_index(drop=True)

df["hour"] = df["datetime"].dt.hour
df["weekday"] = df["datetime"].dt.weekday
df["month"] = df["datetime"].dt.month

total = df["germany_mw"].sum()
avg = df["germany_mw"].mean()
print(f"\nRows: {len(df)}")
print(f"Period: {df['datetime'].min()} to {df['datetime'].max()}")
print(f"Total Germany: {total:,.0f} MWh = {total/1:.0f} GWh")
print(f"Average Germany: {avg:,.1f} MW")
print(f"Min Germany: {df['germany_mw'].min():,.0f} MW at {df.loc[df['germany_mw'].idxmin(), 'datetime']}")
print(f"Max Germany: {df['germany_mw'].max():,.0f} MW at {df.loc[df['germany_mw'].idxmax(), 'datetime']}")

# Cologne scaling - only if full year
if len(df) == 8760:
    E_cologne_target = 5_800_000
    k = E_cologne_target / total
    print(f"\nFULL YEAR OK - k = {k:.5f} = {k*100:.3f}%")
else:
    print(f"\nWARNING: {len(df)} hours, not 8760")
    k = 0.01265

df["cologne_mw"] = df["germany_mw"] * k
cologne_avg = avg * k
print(f"Cologne Avg: {cologne_avg:.1f} MW")
print(f"Cologne Min: {df['cologne_mw'].min():.0f} MW")
print(f"Cologne Max: {df['cologne_mw'].max():.0f} MW")
print(f"Cologne Total: {df['cologne_mw'].sum()/1e6:.0f} GWh")

daily = df.groupby("hour")["germany_mw"].mean() / avg
weekly = df.groupby("weekday")["germany_mw"].mean() / avg
monthly = df.groupby("month")["germany_mw"].mean() / avg
print("\nDAILY:", [round(x, 3) for x in daily.values])
print("WEEKLY Mon-Sun:", [round(x, 3) for x in weekly.values])
print("MONTHLY Jan-Dec:", [round(x, 3) for x in monthly.values])

out_dir = Path("C:/Users/Zilla/Downloads/Cologne_Dispatch_Project")
daily.to_csv(out_dir / "factors_daily.csv")
weekly.to_csv(out_dir / "factors_weekly.csv")
monthly.to_csv(out_dir / "factors_monthly.csv")
df.to_csv(out_dir / "cologne_hourly_2023.csv", index=False)
print("\nSaved: cologne_hourly_2023.csv + factors_*.csv")

# Plots
fig, axes = plt.subplots(3, 1, figsize=(10, 9))
axes[0].plot(daily.index, daily.values * cologne_avg, marker="o")
axes[0].set_title("Cologne - Average Daily Profile 2023")
axes[0].set_xlabel("Hour")
axes[0].set_ylabel("MW")
axes[0].grid(True, alpha=0.3)
axes[0].axhline(cologne_avg, color="red", linestyle="--", label=f"Avg {cologne_avg:.0f} MW")
axes[0].legend()

days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
axes[1].bar(days, weekly.values * cologne_avg)
axes[1].set_title("Cologne - Average by Weekday 2023")
axes[1].set_ylabel("MW")
axes[1].grid(True, axis="y", alpha=0.3)

months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
axes[2].bar([months[i-1] for i in monthly.index], monthly.values * cologne_avg)
axes[2].set_title("Cologne - Average by Month 2023")
axes[2].set_ylabel("MW")
axes[2].grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig(out_dir / "cologne_analysis_1e.png", dpi=150)
plt.show()
print("Saved: cologne_analysis_1e.png")