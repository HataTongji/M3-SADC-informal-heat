# ===== M3 ROBUSTNESS: 10 seeds, permutation importance + VIF, independent-year test =====
import os, sys
_lib = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_lib):
    os.environ["PATH"] = _lib + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"): os.add_dll_directory(_lib)
import warnings, time, json; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
from affine import Affine
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.inspection import permutation_importance

RES = Path.home() / "Desktop" / "M3_RESULTS"
FEAT_R = ["L_NDVI", "L_NDBI", "L_MNDWI", "L_ALBEDO", "S2_NDBI", "DW_built", "DW_bare", "DW_trees", "DW_grass", "ELEV", "SLOPE", "POP_per30m", "PSLUM"]
RF_KW = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1)
YRS = list(range(2014, 2026)); MIN_OBS = 3
SMP = pd.read_csv(RES / "S2_RF_sample.csv").dropna(subset=FEAT_R + ["LST"]).reset_index(drop=True)
print("RF sample rows:", len(SMP)); T0 = time.time(); OUT = {}

def safe_csv(df, name):
    try: df.to_csv(RES / name, index=False); print("  saved", name)
    except OSError: df.to_csv(RES / name.replace(".csv", "_v2.csv"), index=False); print("  saved", name.replace(".csv", "_v2.csv"), "(original open in Excel)")

# ---------- G1: block CV over 10 random seeds ----------
print("\nG1 block CV, 10 seeds ...")
rows = []
for seed in range(10):
    for c, t in SMP.groupby("city"):
        t = t.reset_index(drop=True); g = t.block.values
        u = np.unique(g); rng = np.random.default_rng(seed); perm = dict(zip(u, rng.permutation(len(u))))
        grp = np.array([perm[b] for b in g])
        for k, (a, b) in enumerate(GroupKFold(5).split(t, groups=grp)):
            rf = RandomForestRegressor(random_state=seed, **RF_KW).fit(t.iloc[a][FEAT_R], t.iloc[a].LST)
            p = rf.predict(t.iloc[b][FEAT_R]); y = t.iloc[b].LST
            rows.append(dict(seed=seed, city=c, fold=k, R2=r2_score(y, p), RMSE=np.sqrt(mean_squared_error(y, p))))
G1 = pd.DataFrame(rows); safe_csv(G1, "T_G1_seeds_all_folds.csv")
S1 = G1.groupby(["city", "seed"])[["R2", "RMSE"]].mean().groupby("city").agg(["mean", "std", "min", "max"]).round(3)
S1.columns = ["_".join(c) for c in S1.columns]; S1 = S1.reset_index(); safe_csv(S1, "T_G1_seed_summary.csv")
print(S1.to_string(index=False)); OUT["G1"] = S1.to_dict("records")

# ---------- G2: permutation importance (held-out blocks) + VIF ----------
print("\nG2 permutation importance + VIF ...")
rows = []
for c, t in SMP.groupby("city"):
    t = t.reset_index(drop=True); a, b = next(GroupKFold(5).split(t, groups=t.block))
    rf = RandomForestRegressor(random_state=42, **RF_KW).fit(t.iloc[a][FEAT_R], t.iloc[a].LST)
    pi = permutation_importance(rf, t.iloc[b][FEAT_R], t.iloc[b].LST, n_repeats=10, random_state=42, n_jobs=-1)
    for j, f in enumerate(FEAT_R): rows.append(dict(city=c, feature=f, perm_importance_R2_drop=pi.importances_mean[j], sd=pi.importances_std[j]))
G2 = pd.DataFrame(rows); safe_csv(G2, "T_G2_permutation_importance.csv")
piv = G2.pivot(index="feature", columns="city", values="perm_importance_R2_drop").round(3)
piv["rank_mean"] = piv.rank(ascending=False).mean(axis=1).round(1); print(piv.sort_values("rank_mean").to_string())
X = SMP[FEAT_R].values; X = (X - X.mean(0)) / X.std(0); vif = []
for j, f in enumerate(FEAT_R):
    others = np.delete(X, j, 1); A = np.c_[np.ones(len(X)), others]
    coef, *_ = np.linalg.lstsq(A, X[:, j], rcond=None); r2 = 1 - ((X[:, j] - A @ coef) ** 2).sum() / ((X[:, j] - X[:, j].mean()) ** 2).sum()
    vif.append(dict(feature=f, VIF=round(1 / max(1 - r2, 1e-9), 2)))
VIF = pd.DataFrame(vif).sort_values("VIF", ascending=False); safe_csv(VIF, "T_G2_VIF.csv")
print("VIF (pooled sample):\n", VIF.to_string(index=False)); OUT["VIF_max"] = float(VIF.VIF.max())

# ---------- G3: independent-year test (train 2025, predict 2022-2024 in held-out blocks) ----------
print("\nG3 independent-year test ...")
rows = []
for c, t in SMP.groupby("city"):
    d = np.load(RES / f"stack90_{c}.npz", allow_pickle=True); tr = Affine(*d["tr90"]); L = d["LST"]; N = d["NOBS"]
    t = t.reset_index(drop=True)
    col = np.floor((t.x.values - tr.c) / tr.a).astype(int); row = np.floor((t.y.values - tr.f) / tr.e).astype(int)
    ok = (row >= 0) & (row < L.shape[1]) & (col >= 0) & (col < L.shape[2])
    if ok.mean() < 0.95: print(f"  WARNING {c}: only {ok.mean():.0%} of sample cells map onto the grid")
    row, col = np.clip(row, 0, L.shape[1] - 1), np.clip(col, 0, L.shape[2] - 1)
    chk = np.nanmax(np.abs(L[-1][row, col] - t.LST.values)); print(f"  {c}: max |stack 2025 - sample LST| = {chk:.3f} C (should be ~0)")
    anom = lambda v: v - np.nanmedian(v)
    y25 = anom(t.LST.values)
    for k, (a, b) in enumerate(GroupKFold(5).split(t, groups=t.block)):
        rf = RandomForestRegressor(random_state=42, **RF_KW).fit(t.iloc[a][FEAT_R], y25[a])
        p = rf.predict(t.iloc[b][FEAT_R])
        for yr in [2025, 2024, 2023, 2022]:
            i = YRS.index(yr); yy = L[i][row, col]; v = np.isfinite(yy) & (N[i][row, col] >= MIN_OBS)
            ya = yy - np.nanmedian(yy[v]); m = v[b]
            if m.sum() > 30:
                rows.append(dict(city=c, fold=k, test_year=yr, n=int(m.sum()), R2=r2_score(ya[b][m], p[m]),
                                 RMSE=np.sqrt(mean_squared_error(ya[b][m], p[m])), r=np.corrcoef(ya[b][m], p[m])[0, 1]))
    del d
G3 = pd.DataFrame(rows); safe_csv(G3, "T_G3_independent_year_folds.csv")
S3 = G3.groupby(["city", "test_year"])[["R2", "RMSE", "r"]].mean().round(3).reset_index(); safe_csv(S3, "T_G3_independent_year.csv")
print(S3.pivot(index="city", columns="test_year", values="R2").to_string()); OUT["G3"] = S3.to_dict("records")

try: json.dump(OUT, open(RES / "SUMMARY_ROBUSTNESS.json", "w"), indent=1, default=float)
except OSError: pass
print(f"\nDONE in {(time.time() - T0) / 60:.1f} min. Send me the 3 tables printed above.")