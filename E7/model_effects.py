import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Load data ----------
csv_path = r"E7\data.csv"
df = pd.read_csv(csv_path)

# Map each node to which model was removed (as given)
nodes = {
    "Baseline (all models)":            ("drain TotalCurrent(IdVg_n64_des) X", "drain TotalCurrent(IdVg_n64_des) Y"),
    "HighFieldSaturation removed":      ("drain TotalCurrent(IdVg_n63_des) X", "drain TotalCurrent(IdVg_n63_des) Y"),
    "Enormal removed":                  ("drain TotalCurrent(IdVg_n62_des) X", "drain TotalCurrent(IdVg_n62_des) Y"),
}

colors = {
    "Baseline (all models)": "black",
    "HighFieldSaturation removed": "tab:red",
    "Enormal removed": "tab:blue",
}

fig_lin, ax_lin = plt.subplots(figsize=(9, 6))
fig_log, ax_log = plt.subplots(figsize=(9, 6))

for label, (xcol, ycol) in nodes.items():
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["VGS", "ID"]
    data = data.sort_values("VGS").reset_index(drop=True)

    ax_lin.plot(data["VGS"], data["ID"], lw=2.5, label=label, color=colors[label])
    ax_log.semilogy(data["VGS"], data["ID"], lw=2.5, label=label, color=colors[label])

# ---------- Format plots ----------
ax_lin.set_title("Transfer Characteristic: Physics Model Comparison — Linear Scale")
ax_lin.set_xlabel("$V_{GS}$ (V)")
ax_lin.set_ylabel("$I_D$ (A/µm)")
ax_lin.grid(True, linestyle="--", alpha=0.6)
ax_lin.legend()

ax_log.set_title("Transfer Characteristic: Physics Model Comparison — Log Scale")
ax_log.set_xlabel("$V_{GS}$ (V)")
ax_log.set_ylabel("$I_D$ (A/µm)")
ax_log.grid(True, which="both", linestyle="--", alpha=0.6)
ax_log.legend()

fig_lin.tight_layout()
fig_log.tight_layout()

fig_lin.savefig(Path(__file__).resolve().parent / "E7_linear.png", dpi=150)
fig_log.savefig(Path(__file__).resolve().parent / "E7_log.png", dpi=150)

plt.show()

# ---------- Quantify the effect at VGS = 3V (endpoint) ----------
print("--- ID at VGS = 3V for each case ---")
id_at_3 = {}
for label, (xcol, ycol) in nodes.items():
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["VGS", "ID"]
    row = data[data["VGS"] == 3.0]
    if not row.empty:
        id_at_3[label] = row["ID"].iloc[0]
        print(f"{label}: {id_at_3[label]:.6e} A/um")

if "Baseline (all models)" in id_at_3:
    base = id_at_3["Baseline (all models)"]
    for label, val in id_at_3.items():
        if label != "Baseline (all models)":
            pct = (val - base) / base * 100
            print(f"{label}: {pct:+.2f}% vs baseline")