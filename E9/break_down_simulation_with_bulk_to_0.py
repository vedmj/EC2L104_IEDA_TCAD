import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Load data ----------
csv_path = r"E9\Data.csv"
df = pd.read_csv(csv_path)

xcol, ycol = "drain TotalCurrent(BV_n66_des) X", "drain TotalCurrent(BV_n66_des) Y"
data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
data.columns = ["VDS", "ID"]
data = data.sort_values("VDS").reset_index(drop=True)

# Breakdown voltage measured directly in Sentaurus Visual (probe tool)
VDS_bd = 0.208707
ID_bd = np.interp(VDS_bd, data["VDS"], data["ID"])  # corresponding ID for the marker

# ---------- Plot: linear and log side by side ----------
fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(13, 6))

# --- Linear scale ---
ax_lin.plot(data["VDS"], data["ID"], "o-", color="tab:red", lw=1.5, ms=4)
ax_lin.axvline(VDS_bd, color="gray", linestyle="--", lw=1)
ax_lin.scatter([VDS_bd], [ID_bd], color="black", zorder=5,
               label=f"$V_{{DS}}$(BV) = {VDS_bd:.3f} V")
ax_lin.set_xlabel("$V_{DS}$ (V)")
ax_lin.set_ylabel("$I_D$ (A/µm)")
ax_lin.set_title("Breakdown Characteristic — Linear Scale")
ax_lin.grid(True, linestyle="--", alpha=0.6)
ax_lin.legend()

# --- Log scale ---
ax_log.semilogy(data["VDS"], data["ID"], "o-", color="tab:red", lw=1.5, ms=4)
ax_log.axvline(VDS_bd, color="gray", linestyle="--", lw=1)
ax_log.scatter([VDS_bd], [ID_bd], color="black", zorder=5,
               label=f"$V_{{DS}}$(BV) = {VDS_bd:.3f} V")
ax_log.set_xlabel("$V_{DS}$ (V)")
ax_log.set_ylabel("$I_D$ (A/µm)")
ax_log.set_title("Breakdown Characteristic — Log Scale")
ax_log.grid(True, which="both", linestyle="--", alpha=0.6)
ax_log.legend()

fig.suptitle("Off-State Breakdown Characteristic with Bulk Contact ($V_{GS}$ = 0 V)", fontsize=13)
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "E9_breakdown.png", dpi=150)

plt.show()

print(f"Breakdown voltage (measured in Sentaurus Visual): VDS = {VDS_bd} V, ID ≈ {ID_bd:.4e} A/um")