import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

def load_curve(csv_path, xcol, ycol):
    df = pd.read_csv(csv_path)
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["VDS", "ID"]
    return data.sort_values("VDS").reset_index(drop=True)

base = load_curve(r"E10\data.csv",
                   "drain TotalCurrent(IdVd_n50_des) X",
                   "drain TotalCurrent(IdVd_n50_des) Y")

qf_case = load_curve(r"E10\q_4.56__Vg_1.5_data.csv",
                      "drain TotalCurrent(IdVd_n50_des) X",
                      "drain TotalCurrent(IdVd_n50_des) Y")

tox_case = load_curve(r"E10\t_9.57___Vg_1.5_data.csv",
                       "drain TotalCurrent(IdVd_n50_des) X",
                       "drain TotalCurrent(IdVd_n50_des) Y")

fig, ax = plt.subplots(figsize=(9, 6))

ax.plot(base["VDS"], base["ID"], lw=2.5, color="black",
        label="Base case (tox=5nm, Qf=0)")
ax.plot(qf_case["VDS"], qf_case["ID"], lw=2.5, color="tab:blue",
        label="Qf = 4.56e10 cm$^{-2}$")
ax.plot(tox_case["VDS"], tox_case["ID"], lw=2.5, color="tab:red",
        label="tox = 9.57 nm")

ax.set_xlabel("$V_{DS}$ (V)")
ax.set_ylabel("$I_D$ (A/µm)")
ax.set_title("Output Characteristic Comparison at $V_{GS}$ = 1.5 V")
ax.grid(True, linestyle="--", alpha=0.6)
ax.legend()
fig.tight_layout()

fig.savefig(r"E10\E10_comparison_Vgs_1.5.png", dpi=150)
plt.show()