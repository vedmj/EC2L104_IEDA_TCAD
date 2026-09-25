import pandas as pd
import numpy as np
from pathlib import Path

def get_id_at(csv_path, target_x):
    """Load a 2-column Sentaurus export and interpolate Y at the given X,
    regardless of what the columns are actually named."""
    df = pd.read_csv(csv_path)
    xcol, ycol = df.columns[:2]
    data = df[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
    data.columns = ["X", "Y"]
    data = data.sort_values("X").reset_index(drop=True)
    return np.interp(target_x, data["X"], data["Y"])

df_base = pd.read_csv(r"E10\base_case_data.csv")
xcol, ycol = df_base.columns[:2]
data = df_base[[xcol, ycol]].apply(pd.to_numeric, errors="coerce").dropna()
data.columns = ["VGS", "ID"]
data = data.sort_values("VGS").reset_index(drop=True)

ID_on = np.interp(1.5, data["VGS"], data["ID"])
ID_off = np.interp(0.0, data["VGS"], data["ID"])

print("tox = 5 nm (default)")
print(f"ID,on  (VDS=0.4V, VGS=1.5V) = {ID_on:.6e} A/um")
print(f"ID,off (VDS=0.4V, VGS=0V)   = {ID_off:.6e} A/um")

ID_off_957 = get_id_at(r"E10\t_9.57_Vg_0_data.csv", 0.4)
print(f"t = 9.57nm: ID at VDS=0.4V, VGS=0V   = {ID_off_957:.6e} A/um")


ID_on_957 = get_id_at(r"E10\t_9.57___Vg_1.5_data.csv", 0.4)
print(f"t = 9.57nm: ID at VDS=0.4V, VGS=1.5V = {ID_on_957:.6e} A/um")

ID_off_q = get_id_at(r"E10\q_4.56_Vg_0_data.csv", 0.4)
print(f"q = 4.56e10 ID at VDS=0.4V, VGS=0V   = {ID_off_q:.6e} A/um")

ID_on_q = get_id_at(r"E10\q_4.56__Vg_1.5_data.csv", 0.4)
print(f"q = 4.56e10: ID at VDS=0.4V, VGS=1.5V   = {ID_on_q:.6e} A/um")