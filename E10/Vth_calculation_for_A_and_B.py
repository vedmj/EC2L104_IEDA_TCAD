import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_all_curves(csv_path):
    df = pd.read_csv(csv_path)
    cols = df.columns
    curves = []
    for i in range(0, len(cols), 2):
        xcol, ycol = cols[i], cols[i + 1]
        data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
        data.columns = ["VGS", "ID"]
        data = data.sort_values("VGS").reset_index(drop=True)
        curves.append((xcol, data))
    return curves

def extract_vth(data):
    g_m = np.gradient(data["ID"], data["VGS"])
    m_index = np.argmax(g_m)
    m, c = np.polyfit(data["VGS"].iloc[m_index-1:m_index+2],
                     data["ID"].iloc[m_index-1:m_index+2], 1)
    vt = -c / m
    return vt, m, c

curves_tox = load_all_curves(r"E10\A_Id_Vg.csv")
curves_qf = load_all_curves(r"E10\B_Id_Vg.csv")

selected_curves = [
    curves_tox[0],
    curves_tox[1],
    curves_qf[1]
]

plot_labels = [
    "Base ($t_{ox}$ = 5 nm, $Q_f$ = 0)",
    "$t_{ox}$ = 9.57 nm ($Q_f$ = 0)",
    "$Q_f$ = 4.56e10 cm$^{-2}$ ($t_{ox}$ = 5 nm)"
]

print_labels = [
    "Base (tox = 5 nm, Qf = 0)",
    "tox = 9.57 nm (Qf = 0)",
    "Qf = 4.56e10 cm^-2 (tox = 5 nm)"
]

colors = ["black", "tab:red", "tab:blue"]

fig, ax = plt.subplots(figsize=(9, 6))
vth_results = {}

for (col_name, data), plot_label, print_label, color in zip(selected_curves, plot_labels, print_labels, colors):
    vt, m, c = extract_vth(data)
    vth_results[print_label] = vt
    print(f"{print_label}: VTH = {vt:.4f} V")

    ax.plot(data["VGS"], data["ID"], lw=2.5, color=color, label=plot_label)
    x_fit = data["VGS"][data["VGS"] >= vt]
    ax.plot(x_fit, m * x_fit + c, "--", color=color, lw=1, alpha=0.6)
    ax.scatter([vt], [0], color=color, zorder=5)

ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("$V_{GS}$ (V)")
ax.set_ylabel("$I_D$ (A/µm)")
ax.set_title("Transfer Characteristics: Oxide Thickness & Fixed Charge Variation")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()
fig.tight_layout()
fig.savefig(r"E10\E10_comparison_Vds_0.4.png", dpi=150)
plt.show()

