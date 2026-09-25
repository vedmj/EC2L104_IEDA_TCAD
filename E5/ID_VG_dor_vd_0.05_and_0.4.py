import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Load data ----------
csv_path = r"E5\data.csv"
df = pd.read_csv(csv_path)

# Map each node to its VDS value (confirmed from the data: higher ID -> higher VDS)
nodes = {
    0.05: ("drain TotalCurrent(IdVg_n22_des) X", "drain TotalCurrent(IdVg_n22_des) Y"),
    0.4:  ("drain TotalCurrent(IdVg_n23_des) X", "drain TotalCurrent(IdVg_n23_des) Y"),
}

results = {}

fig_lin, ax_lin = plt.subplots(figsize=(9, 6))
fig_log, ax_log = plt.subplots(figsize=(9, 6))

for vds_val, (xcol, ycol) in nodes.items():
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["VGS", "ID"]
    data = data.sort_values("VGS").reset_index(drop=True)

    # ---------- Threshold voltage: linear extrapolation at peak gm ----------
    # (same method as the professor's sample: fit a line through the two points
    #  straddling the point of maximum transconductance, then extrapolate to ID = 0)
    g_m = np.gradient(data["ID"], data["VGS"])
    m_index = np.argmax(g_m)
    m, c = np.polyfit(data["VGS"].iloc[m_index-1:m_index+2],
                       data["ID"].iloc[m_index-1:m_index+2], 1)
    vt = -c / m

    # ---------- Subthreshold slope (auto-detect steepest region) ----------
    window = data[(data["VGS"] > 0.05) & (data["VGS"] < vt)].reset_index(drop=True)

    # local SS (mV/decade) between consecutive points
    local_SS = np.diff(window["VGS"]) / np.diff(np.log10(window["ID"])) * 1000
    best_idx = np.argmin(local_SS)  # steepest / most linear point on the curve

    # fit a small window of points centered on the steepest region for a stable slope
    lo = max(0, best_idx - 2)
    hi = min(len(window), best_idx + 4)
    sub_region = window.iloc[lo:hi]

    slope_dec_per_V, intercept = np.polyfit(sub_region["VGS"], np.log10(sub_region["ID"]), 1)
    SS = 1000.0 / slope_dec_per_V

    results[vds_val] = {"VTH": vt, "SS": SS}
    print(f"VDS = {vds_val} V  ->  VTH = {vt:.4f} V,  Subthreshold Slope = {SS:.2f} mV/decade")

    # ---------- Linear plot ----------
    ax_lin.plot(data["VGS"], data["ID"], lw=2.5, label=f"$V_{{DS}}$ = {vds_val} V")
    x_fit = data["VGS"][data["VGS"] >= vt]
    ax_lin.plot(x_fit, m * x_fit + c, "--", color="gray", lw=1.2)
    ax_lin.scatter([vt], [0], zorder=5, color="black")

    # ---------- Log plot ----------
    ax_log.semilogy(data["VGS"], data["ID"], lw=2.5, label=f"$V_{{DS}}$ = {vds_val} V")
    if len(sub_region) >= 2:
        x_sub = np.linspace(sub_region["VGS"].min(), sub_region["VGS"].max(), 20)
        ax_log.semilogy(x_sub, 10**(slope_dec_per_V * x_sub + intercept),
                         "--", color="gray", lw=1.2)

# ---------- Format plots ----------
ax_lin.set_title("Transfer Characteristic ($I_D$ vs $V_{GS}$) — Linear Scale")
ax_lin.set_xlabel("$V_{GS}$ (V)")
ax_lin.set_ylabel("$I_D$ (A/µm)")
ax_lin.axhline(0, color="black", lw=0.8)
ax_lin.grid(True, linestyle="--", alpha=0.6)
ax_lin.legend()

ax_log.set_title("Transfer Characteristic ($I_D$ vs $V_{GS}$) — Log Scale")
ax_log.set_xlabel("$V_{GS}$ (V)")
ax_log.set_ylabel("$I_D$ (A/µm)")
ax_log.grid(True, which="both", linestyle="--", alpha=0.6)
ax_log.legend()

fig_lin.tight_layout()
fig_log.tight_layout()

fig_lin.savefig(Path(__file__).resolve().parent / "E5_linear.png", dpi=150)
fig_log.savefig(Path(__file__).resolve().parent / "E5_log.png", dpi=150)

plt.show()

# ---------- Summary ----------
print("\n--- Summary ---")
for vds_val, r in results.items():
    print(f"VDS = {vds_val} V: VTH = {r['VTH']:.4f} V, SS = {r['SS']:.2f} mV/dec")