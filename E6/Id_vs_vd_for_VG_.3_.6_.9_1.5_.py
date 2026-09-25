import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Load data ----------
csv_path =  r"E6\data.csv"
df = pd.read_csv(csv_path)

# Map each node to its VGS value (confirmed from the data: higher ID -> higher VGS)
nodes = {
    0.3: ("drain TotalCurrent(IdVd_n24_des) X", "drain TotalCurrent(IdVd_n24_des) Y"),
    0.6: ("drain TotalCurrent(IdVd_n26_des) X", "drain TotalCurrent(IdVd_n26_des) Y"),
    0.9: ("drain TotalCurrent(IdVd_n38_des) X", "drain TotalCurrent(IdVd_n38_des) Y"),
    1.5: ("drain TotalCurrent(IdVd_n50_des) X", "drain TotalCurrent(IdVd_n50_des) Y"),
}

curves = {}
fig, ax = plt.subplots(figsize=(9, 6))

for vgs_val, (xcol, ycol) in nodes.items():
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["VDS", "ID"]
    data = data.sort_values("VDS").reset_index(drop=True)
    curves[vgs_val] = data

    ax.plot(data["VDS"], data["ID"], lw=2.5, label=f"$V_{{GS}}$ = {vgs_val} V")

ax.set_title("Output Characteristic ($I_D$ vs $V_{DS}$)")
ax.set_xlabel("$V_{DS}$ (V)")
ax.set_ylabel("$I_D$ (A/µm)")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()
fig.tight_layout()
fig.savefig(Path(__file__).resolve().parent / "E6_IdVd.png", dpi=150)

# ---------- Output conductance gd and output resistance ro ----------
# gd = dI_D/dV_DS  (units: A/(V.um) = S/um, since ID is per-um-width current)
# ro = 1/gd        (units: V.um/A = ohm.um)
# Evaluate ro in saturation: average gd over the last 20% of the VDS sweep
# (deep saturation, where the curve is flattest) for a stable estimate
# rather than a single noisy point-derivative.

highest_vgs = max(nodes.keys())
sat_data = curves[highest_vgs]

gd_full = np.gradient(sat_data["ID"], sat_data["VDS"])  # S/um at every point

vds_max = sat_data["VDS"].max()
sat_mask = sat_data["VDS"] >= 0.8 * vds_max          # last 20% of the sweep = saturation
gd_sat = gd_full[sat_mask.values].mean()              # average gd in that region

ro_ohm_um = 1.0 / gd_sat          # ohm.um
ro_kohm_um = ro_ohm_um / 1000.0   # kohm.um

print(f"Highest VGS = {highest_vgs} V")
print(f"Average gd in saturation (VDS >= {0.8*vds_max:.2f} V) = {gd_sat:.6e} S/um")
print(f"ro = 1/gd (in saturation) = {ro_kohm_um:.4f} kOhm.um")

plt.show()