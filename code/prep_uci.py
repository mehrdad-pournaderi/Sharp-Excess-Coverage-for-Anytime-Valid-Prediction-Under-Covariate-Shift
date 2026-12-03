"""Convert the four UCI datasets to plain CSV files (features..., y) in data/.
Raw files (UCI Machine Learning Repository), relative to <raw_uci_dir>: wine_quality/winequality-{red,white}.csv,
abalone/abalone.data, concrete_compressive_strength/Concrete_Data.xls,
combined_cycle_power_plant/CCPP/Folds5x2_pp.xlsx.  Needs pandas, xlrd and openpyxl.
Usage: python code/prep_uci.py <raw_uci_dir> data
"""
import sys
import numpy as np
import pandas as pd

raw, out = sys.argv[1], sys.argv[2]
wr = pd.read_csv(f"{raw}/wine_quality/winequality-red.csv", sep=";")
ww = pd.read_csv(f"{raw}/wine_quality/winequality-white.csv", sep=";")
w = pd.concat([wr, ww])
np.savetxt(f"{out}/wine.csv", w.values.astype(float), delimiter=",", fmt="%.6g")
ab = pd.read_csv(f"{raw}/abalone/abalone.data", header=None)
ab = ab[ab[0].isin(["M", "F", "I"])]
X = np.c_[pd.get_dummies(ab[0], drop_first=True).astype(float).values, ab.iloc[:, 1:8].values.astype(float)]
np.savetxt(f"{out}/abalone.csv", np.c_[X, ab.iloc[:, 8].values.astype(float)], delimiter=",", fmt="%.6g")
co = pd.read_excel(f"{raw}/concrete_compressive_strength/Concrete_Data.xls")
np.savetxt(f"{out}/concrete.csv", co.values.astype(float), delimiter=",", fmt="%.6g")
cc = pd.read_excel(f"{raw}/combined_cycle_power_plant/CCPP/Folds5x2_pp.xlsx", sheet_name=0)
np.savetxt(f"{out}/ccpp.csv", cc.iloc[:, :5].values.astype(float), delimiter=",", fmt="%.6g")
for n in ["wine", "abalone", "concrete", "ccpp"]:
    a = np.loadtxt(f"{out}/{n}.csv", delimiter=",")
    print(n, a.shape)
