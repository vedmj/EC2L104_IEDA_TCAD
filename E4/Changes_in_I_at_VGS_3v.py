import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Load data ----------
csv_path = r"C:\Users\vedmj\Documents\ec2l104_TCAD\E4\data.csv"
df = pd.read_csv(csv_path)

nodes = {
    "No interface refinement": ("drain TotalCurrent(IdVg_n6_des) X",  "drain TotalCurrent(IdVg_n6_des) Y"),
    "1 nm interface refinement": ("drain TotalCurrent(IdVg_n17_des) X", "drain TotalCurrent(IdVg_n17_des) Y"),
    "0.3 nm interface refinement": ("drain TotalCurrent(IdVg_n19_des) X", "drain TotalCurrent(IdVg_n19_des) Y"),
}

target_vgs = 3.0
id_at_3v = {}
curves = {}

for label, (xcol, ycol) in nodes.items():
    sub = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    curves[label] = sub  # keep the full curve for plotting

    row = sub[sub[xcol] == target_vgs]
    id_at_3v[label] = row[ycol].iloc[0]
    print(f"{label}: ID at VGS = 3V -> {id_at_3v[label]:.8f} A/um")

# ---------- Percentage change ----------
vals = list(id_at_3v.values())
labels = list(id_at_3v.keys())

print("\n--- Percentage change in ID at VGS = 3V ---")
for i in range(1, len(vals)):
    pct_change = (vals[i] - vals[i-1]) / vals[i-1] * 100
    print(f"{labels[i-1]}  ->  {labels[i]}: {pct_change:+.3f}%")

overall_pct = (vals[-1] - vals[0]) / vals[0] * 100
print(f"\nOverall change (coarsest -> finest): {overall_pct:+.3f}%")

# ---------- Plot ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

colors = {"No interface refinement": "tab:red",
          "1 nm interface refinement": "tab:blue",
          "0.3 nm interface refinement": "black"}

for label, sub in curves.items():
    xcol, ycol = nodes[label]
    axes[0].plot(sub[xcol], sub[ycol], label=label, color=colors[label], linewidth=1.5)
    axes[1].semilogy(sub[xcol], sub[ycol], label=label, color=colors[label], linewidth=1.5)

# mark the VGS = 3V comparison point on the linear plot
for label in curves:
    axes[0].scatter([target_vgs], [id_at_3v[label]], color=colors[label], zorder=5)

axes[0].set_xlabel("Gate Voltage, $V_{GS}$ (V)")
axes[0].set_ylabel("Drain Current, $I_D$ (A/µm)")
axes[0].set_title("Transfer Characteristic — Linear Scale")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Gate Voltage, $V_{GS}$ (V)")
axes[1].set_ylabel("Drain Current, $I_D$ (A/µm)")
axes[1].set_title("Transfer Characteristic — Log Scale")
axes[1].legend()
axes[1].grid(alpha=0.3, which="both")

plt.tight_layout()

# Save the figure next to the script, then show it
fig_path = Path(__file__).resolve().parent / "mesh_convergence_IdVg.png"
plt.savefig(fig_path, dpi=200)
print(f"\nPlot saved to: {fig_path}")

plt.show()