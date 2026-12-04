# ===== M3 FOLLOW-UP RUN: F1 persistence | F2 LOCO relative LST + reduced predictors CV | F3 SHAP + PSLUM PD | F4 2020->2025 change model | F5 population check =====
import os, sys
_lib = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_lib):
    os.environ["PATH"] = _lib + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"): os.add_dll_directory(_lib)
import gc, time, json, warnings, traceback, datetime as dt
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, rasterio, matplotlib.pyplot as plt
from rasterio.warp import reproject, Resampling
from affine import Affine
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
warnings.filterwarnings("ignore")

HOME = Path.home()
ROOT = HOME / "Desktop" / "Ws.KMG" / "Project IV From Emmy"
EXP = HOME / "Desktop" / "M3_GEE" / "exports"
RES = HOME / "Desktop" / "M3_RESULTS"
CITY = {"WDH": "Windhoek", "GBE": "Gaborone", "MPM": "Maputo", "JNB": "Johannesburg"}
YRS = list(range(2014, 2026))
P_INF, P_FRM = 0.7, 0.3
BUILT_INF, BUILT_FRM, BUILT_RURAL = 0.3, 0.5, 0.1
MIN_OBS, SEED = 3, 42
RF_KW = dict(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=8)
rng = np.random.default_rng(SEED)
FEAT = ["L_NDVI", "L_NDBI", "L_MNDWI", "L_ALBEDO", "S2_NDVI", "S2_NDBI", "S2_MNDWI", "S2_BSI", "DW_built", "DW_bare",
        "DW_trees", "DW_grass", "ELEV", "SLOPE", "POP_per30m", "PSLUM"]
FEAT_R = [f for f in FEAT if f not in ("S2_NDVI", "S2_MNDWI", "S2_BSI")]
FEAT_R_NOE = [f for f in FEAT_R if f not in ("ELEV", "SLOPE")]

class Tee:
    def __init__(s, a, b): s.a, s.b = a, b
    def write(s, x): s.a.write(x); s.b.write(x); s.b.flush()
    def flush(s): s.a.flush(); s.b.flush()
LOGF = open(RES / "RUN_LOG_FOLLOWUP.txt", "a", encoding="utf-8"); _OUT = sys.stdout; sys.stdout = Tee(_OUT, LOGF)

def agg3(a):
    H, W = a.shape[-2] // 3 * 3, a.shape[-1] // 3 * 3
    return np.nanmean(a[..., :H, :W].reshape(a.shape[:-2] + (H // 3, 3, W // 3, 3)), axis=(-3, -1)).astype("float32")

def masks(d, p_inf=P_INF, ring=10000):
    water = (np.nan_to_num(d["JRC_OCC"]) >= 50) | (np.nan_to_num(d["DW_water"]) >= 0.5)
    ok = ~water & np.isfinite(d["LST"][-1]) & (d["NOBS"][-1] >= MIN_OBS)
    built = np.nan_to_num(d["DW_built"]); P = d["PSLUM"]
    inf = d["AOI"] & ok & (P > p_inf) & (built >= BUILT_INF)
    frm = d["AOI"] & ok & (P < P_FRM) & (built >= BUILT_FRM)
    urb = d["AOI"] & ok & (built >= BUILT_FRM)
    elev_med = np.nanmedian(d["ELEV"][urb]) if urb.any() else np.nanmedian(d["ELEV"][d["AOI"]])
    tol = 50
    while True:
        rural = (~d["AOI"]) & (d["DIST"] > 0) & (d["DIST"] <= ring) & ok & (built < BUILT_RURAL) & (np.abs(d["ELEV"] - elev_med) <= tol)
        if rural.sum() >= 200 or tol >= 200: break
        tol += 50
    return dict(ok=ok, inf=inf, frm=frm, urb=urb, rural=rural, water=water, built=built)

def morans_i(xy, res, k=8):
    _, nn = cKDTree(xy).query(xy, k + 1); z = res - res.mean()
    return float((1 / k) * np.sum(z[:, None] * z[nn[:, 1:]]) / np.sum(z ** 2))

def fit_eval(tr_, te_, feats, y="LST", seed=SEED):
    rf = RandomForestRegressor(random_state=seed, **RF_KW).fit(tr_[feats], tr_[y])
    p = rf.predict(te_[feats]); o = te_[y].values; res = o - p
    return dict(R2=r2_score(o, p), RMSE=float(np.sqrt(mean_squared_error(o, p))), MAE=mean_absolute_error(o, p),
                bias_pred_minus_obs=float(np.mean(p - o)), MoranI_resid=morans_i(te_[["x", "y"]].values, res) if len(te_) > 20 else np.nan)

def block_boot_diff(v1, b1, v2, b2, B=1000):
    if len(v1) < 30 or len(v2) < 30: return np.nan, np.nan, np.nan
    s1 = pd.Series(v1).groupby(b1).agg(["sum", "count"]); s2 = pd.Series(v2).groupby(b2).agg(["sum", "count"])
    ub = np.union1d(s1.index.values, s2.index.values)
    S1 = s1.reindex(ub, fill_value=0); S2 = s2.reindex(ub, fill_value=0)
    a1, n1, a2, n2 = S1["sum"].values, S1["count"].values, S2["sum"].values, S2["count"].values
    est = a1.sum() / n1.sum() - a2.sum() / n2.sum(); boots = []
    for _ in range(B):
        i = rng.integers(0, len(ub), len(ub))
        if n1[i].sum() > 0 and n2[i].sum() > 0: boots.append(a1[i].sum() / n1[i].sum() - a2[i].sum() / n2[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]); return est, lo, hi

def block_boot_mean(v, b, B=1000):
    if len(v) < 30: return np.nan, np.nan, np.nan
    s = pd.Series(v).groupby(b).agg(["sum", "count"]); S, N = s["sum"].values, s["count"].values; boots = []
    for _ in range(B):
        i = rng.integers(0, len(S), len(S)); boots.append(S[i].sum() / N[i].sum())
    lo, hi = np.percentile(boots, [2.5, 97.5]); return S.sum() / N.sum(), lo, hi

def load_prob_year(name, year, d):
    cands = [f for f in (ROOT / "OutPut").rglob("*.tif") if name.lower()[:5] in f.name.lower()
             and str(year) in f.name and "prob" in f.name.lower()]
    f = sorted(cands, key=lambda p: len(p.name))[0]
    H, W = d["LST"].shape[1:]; tr90 = Affine(*d["tr90"]); crs = d["crs"].item() if hasattr(d["crs"], "item") else d["crs"]
    with rasterio.open(f) as s:
        a = s.read(1).astype("float32")
        if s.nodata is not None: a[a == s.nodata] = np.nan
        out = np.full((H, W), np.nan, "float32")
        reproject(a, out, src_transform=s.transform, src_crs=s.crs, dst_transform=tr90, dst_crs=crs,
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    del a; gc.collect(); print(f"   {name} {year}: {f.name}"); return out

D = {c: dict(np.load(RES / f"stack90_{c}.npz", allow_pickle=True)) for c in CITY}
SMP = pd.read_csv(RES / "S2_RF_sample.csv")
print("loaded stacks:", list(D), "| RF sample rows:", len(SMP))

def F1():
    global PER
    rows = []
    for c, d in D.items():
        m = masks(d)
        for tag, S in [("L8+L9", d["LST"]), ("L8only", d["LST8"])]:
            for i, y in enumerate(YRS):
                ok_y = np.isfinite(S[i]) & (d["NOBS"][i] >= MIN_OBS)
                a, b = S[i][m["inf"] & ok_y], S[i][m["frm"] & ok_y]
                rows.append(dict(city=c, series=tag, season=y, n_inf=a.size, n_frm=b.size,
                                 gap_median_C=float(np.median(a) - np.median(b)) if a.size >= 30 and b.size >= 30 else np.nan))
    G = pd.DataFrame(rows); G.to_csv(RES / "T_F1_gap_by_year.csv", index=False)
    out = []
    for (c, tag), t in G.groupby(["city", "series"]):
        g = t.gap_median_C.dropna().values; n = len(g); k = int((g > 0).sum())
        tc = stats.t.ppf(0.975, n - 1); se = g.std(ddof=1) / np.sqrt(n)
        out.append(dict(city=c, series=tag, n_years=n, years_informal_hotter=k, sign_test_p=stats.binomtest(k, n, 0.5).pvalue,
                        mean_gap_C=g.mean(), CI_low=g.mean() - tc * se, CI_high=g.mean() + tc * se, min_gap_C=g.min(), max_gap_C=g.max()))
    PER = pd.DataFrame(out); PER.to_csv(RES / "T_F1_persistence.csv", index=False)
    print("F1 informal-formal gap (median, C) persistence 2014-2025:\n", PER.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for c, t in G[G.series == "L8+L9"].groupby("city"): ax.plot(t.season, t.gap_median_C, "-o", ms=3, label=c)
    ax.axhline(0, color="grey", lw=0.8); ax.set_ylabel("Informal - formal LST (C)"); ax.set_xlabel("warm season"); ax.legend()
    plt.tight_layout(); plt.savefig(RES / "F_F1_gap_by_year.png", dpi=200)

def F2():
    global LOCO2, CVR, RURAL_MED
    RURAL_MED = {c: float(np.nanmedian(D[c]["LST"][-1][masks(D[c])["rural"]])) for c in D}
    SMP["REL"] = SMP.LST - SMP.city.map(RURAL_MED)
    print("rural-ring median LST 2025 (C):", {k: round(v, 2) for k, v in RURAL_MED.items()})
    print("max |r| among reduced predictors:", round(SMP[FEAT_R].corr().abs().where(~np.eye(len(FEAT_R), dtype=bool)).max().max(), 2))
    rows = []
    for y in ["LST", "REL"]:
        for feats, fname in [(FEAT, "all 16"), (FEAT_R, "reduced 13"), (FEAT_R_NOE, "reduced no ELEV/SLOPE")]:
            for c in D:
                rows.append(dict(target=y, model=fname, held_out_city=c, **fit_eval(SMP[SMP.city != c], SMP[SMP.city == c], feats, y)))
    LOCO2 = pd.DataFrame(rows); LOCO2.to_csv(RES / "T_F2_LOCO_relative.csv", index=False)
    print("\nF2 leave-one-city-out (LST = absolute, REL = LST minus city rural median):\n",
          LOCO2.pivot_table(index=["target", "model"], columns="held_out_city", values="R2").round(3).to_string())
    print("\nmean bias (pred - obs, C):\n", LOCO2.pivot_table(index=["target", "model"], columns="held_out_city", values="bias_pred_minus_obs").round(2).to_string())
    cv = []
    for feats, fname in [(FEAT_R, "reduced 13"), (FEAT_R_NOE, "reduced no ELEV/SLOPE")]:
        for seed in [42, 7, 2026]:
            for scheme in ["block_1km", "buffered_block_1km"]:
                for c, t in SMP.groupby("city"):
                    t = t.reset_index(drop=True)
                    for k, (a, b) in enumerate(GroupKFold(5).split(t, groups=t.block)):
                        tr_, te_ = t.iloc[a], t.iloc[b]
                        if scheme == "buffered_block_1km":
                            dist, _ = cKDTree(te_[["x", "y"]].values).query(tr_[["x", "y"]].values); tr_ = tr_[dist > 1000]
                        cv.append(dict(model=fname, seed=seed, scheme=scheme, city=c, fold=k, **fit_eval(tr_, te_, feats, "LST", seed)))
        print(f"   CV done: {fname} ({dt.datetime.now():%H:%M})", flush=True)
    CVR = pd.DataFrame(cv); CVR.to_csv(RES / "T_F2_cv_reduced_all_folds.csv", index=False)
    S = CVR.groupby(["model", "scheme", "city"])[["R2", "RMSE", "MoranI_resid"]].agg(["mean", "std"]).round(3)
    S.to_csv(RES / "T_F2_cv_reduced_summary.csv"); print("\nF2 spatial CV, reduced predictors:\n", S.to_string())

def F3():
    global IMP2, PDT
    import shap
    rows, pdr = [], []
    grid = np.round(np.linspace(0, 1, 11), 2)
    for feats, fname in [(FEAT_R, "reduced"), (FEAT_R_NOE, "reduced_noELEV")]:
        rf = RandomForestRegressor(random_state=SEED, **RF_KW).fit(SMP[feats], SMP.LST)
        sub = pd.concat([t.sample(min(250, len(t)), random_state=SEED) for _, t in SMP.groupby("city")])
        sv = shap.TreeExplainer(rf).shap_values(sub[feats], check_additivity=False)
        j = feats.index("PSLUM")
        for c in D:
            msk = (sub.city == c).values; hi = msk & (sub.PSLUM.values > P_INF)
            for jj, f in enumerate(feats): rows.append(dict(model=fname, city=c, feature=f, mean_abs_SHAP=np.abs(sv[msk, jj]).mean()))
            rows.append(dict(model=fname, city=c, feature="PSLUM_signed_SHAP_where_P>0.7", mean_abs_SHAP=sv[hi, j].mean() if hi.any() else np.nan))
        plt.figure(); shap.summary_plot(sv, sub[feats], show=False, max_display=13)
        plt.title(f"SHAP, pooled RF ({fname})"); plt.tight_layout(); plt.savefig(RES / f"F_F3_SHAP_{fname}.png", dpi=200); plt.close("all")
        for c, t in SMP.groupby("city"):
            X = t[feats].copy(); base = None
            for v in grid:
                X["PSLUM"] = v; pv = float(rf.predict(X).mean()); base = pv if base is None else base
                pdr.append(dict(model=fname, city=c, PSLUM=v, PD_LST_C=pv, PD_minus_P0_C=pv - base))
        print(f"   SHAP + PD done: {fname} ({dt.datetime.now():%H:%M})", flush=True)
    IMP2 = pd.DataFrame(rows); IMP2.to_csv(RES / "T_F3_importance_reduced.csv", index=False)
    PDT = pd.DataFrame(pdr); PDT.to_csv(RES / "T_F3_PSLUM_partial_dependence.csv", index=False)
    top = IMP2[~IMP2.feature.str.startswith("PSLUM_signed")].sort_values("mean_abs_SHAP", ascending=False).groupby(["model", "city"]).head(5)
    print("F3 top-5 drivers, reduced predictors (mean |SHAP|, C):\n", top.pivot_table(index=["model", "city"], columns="feature", values="mean_abs_SHAP").round(2).to_string())
    print("\nF3 PSLUM signed SHAP where P>0.7 (C):\n", IMP2[IMP2.feature.str.startswith("PSLUM_signed")].pivot(index="model", columns="city", values="mean_abs_SHAP").round(2).to_string())
    print("\nF3 PSLUM partial dependence, LST(P=1) - LST(P=0) (C):\n", PDT[PDT.PSLUM == 1.0].pivot(index="model", columns="city", values="PD_minus_P0_C").round(2).to_string())
    marg = []
    bins = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
    for c, t in SMP.groupby("city"):
        g = t.groupby(pd.cut(t.PSLUM, bins), observed=True).LST.agg(["mean", "size"])
        for k, r in g.iterrows(): marg.append(dict(city=c, PSLUM_bin=str(k), mean_LST_C=r["mean"], n=r["size"]))
    MG = pd.DataFrame(marg); MG.to_csv(RES / "T_F3_PSLUM_marginal_bins.csv", index=False)
    print("\nF3 raw mean LST by PSLUM bin (no model):\n", MG.pivot(index="PSLUM_bin", columns="city", values="mean_LST_C").round(2).to_string())
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    for ax, c in zip(axs, D):
        for m_, ls in [("reduced", "-"), ("reduced_noELEV", "--")]:
            t = PDT[(PDT.city == c) & (PDT.model == m_)]; ax.plot(t.PSLUM, t.PD_minus_P0_C, ls, label=m_)
        ax.axhline(0, color="grey", lw=0.8); ax.set_title(c); ax.set_xlabel("slum probability")
    axs[0].set_ylabel("partial dependence (C, vs P=0)"); axs[0].legend(); plt.tight_layout(); plt.savefig(RES / "F_F3_PSLUM_PD.png", dpi=200)

def F4():
    global CHG, CREG
    rows, reg = [], []
    i19, i20, i24, i25 = [YRS.index(y) for y in (2019, 2020, 2024, 2025)]
    for c, d in D.items():
        m = masks(d); S = d["LST"]
        rel = []
        for i in (i19, i20, i24, i25):
            ok_y = np.isfinite(S[i]) & (d["NOBS"][i] >= MIN_OBS)
            rel.append(np.where(ok_y, S[i] - np.nanmedian(S[i][m["rural"] & ok_y]), np.nan))
        dREL = np.nanmean(np.stack(rel[2:]), axis=0) - np.nanmean(np.stack(rel[:2]), axis=0)
        P20 = load_prob_year(CITY[c], 2020, d); P25 = d["PSLUM"]
        with rasterio.open(sorted(EXP.glob(f"M3_{c}_NDVI_series*.tif"))[0]) as s:
            nd = []
            for i in (i19, i20, i24, i25):
                a = s.read(i + 1).astype("float32")
                if s.nodata is not None: a[a == s.nodata] = np.nan
                nd.append(agg3(a * 0.0001)); del a
        dNDVI = np.nanmean(np.stack(nd[2:]), axis=0) - np.nanmean(np.stack(nd[:2]), axis=0); dP = P25 - P20
        dom = d["AOI"] & ~m["water"] & np.isfinite(dREL) & np.isfinite(dP) & np.isfinite(dNDVI)
        built = m["built"]; blk = d["BLOCK"]
        cats = {"new_informal (P20<0.3, P25>0.7)": dom & (P20 < 0.3) & (P25 > 0.7),
                "stable_informal (both>0.7)": dom & (P20 > 0.7) & (P25 > 0.7),
                "lost_informal (P20>0.7, P25<0.3)": dom & (P20 > 0.7) & (P25 < 0.3),
                "stable_formal (both<0.3, built>=0.5)": dom & (P20 < 0.3) & (P25 < 0.3) & (built >= BUILT_FRM)}
        inf20 = (dom & (P20 > 0.7)).sum() / dom.sum(); inf25 = (dom & (P25 > 0.7)).sum() / dom.sum()
        print(f"{c}: share P>0.7 in city 2020 {inf20:.3f} -> 2025 {inf25:.3f} | cells {int(dom.sum()):,}")
        ref = cats["stable_formal (both<0.3, built>=0.5)"]
        for k, mk in cats.items():
            mean, lo, hi = block_boot_mean(dREL[mk], blk[mk])
            dif, dlo, dhi = block_boot_diff(dREL[mk], blk[mk], dREL[ref], blk[ref]) if not k.startswith("stable_formal") else (np.nan,) * 3
            rows.append(dict(city=c, category=k, n_cells=int(mk.sum()), dRelLST_C=mean, CI_low=lo, CI_high=hi,
                             minus_stable_formal_C=dif, diff_CI_low=dlo, diff_CI_high=dhi, dNDVI_mean=float(np.nanmean(dNDVI[mk])) if mk.any() else np.nan))
        df = pd.DataFrame({"b": blk[dom], "dREL": dREL[dom], "dP": dP[dom], "dNDVI": dNDVI[dom]})
        g = df.groupby("b").agg(dREL=("dREL", "mean"), dP=("dP", "mean"), dNDVI=("dNDVI", "mean"), n=("dREL", "size"))
        g = g[g.n >= 20]
        if len(g) >= 20:
            X = np.column_stack([np.ones(len(g)), g.dP, g.dNDVI]); beta = np.linalg.lstsq(X, g.dREL.values, rcond=None)[0]; bs = []
            for _ in range(1000):
                i = rng.integers(0, len(g), len(g)); bs.append(np.linalg.lstsq(X[i], g.dREL.values[i], rcond=None)[0])
            bs = np.array(bs); rho, prho = stats.spearmanr(g.dP, g.dREL)
            reg.append(dict(city=c, n_blocks=len(g), beta_dP_C_per_unit=beta[1], CI_low=np.percentile(bs[:, 1], 2.5), CI_high=np.percentile(bs[:, 1], 97.5),
                            beta_dNDVI_C_per_unit=beta[2], dNDVI_CI_low=np.percentile(bs[:, 2], 2.5), dNDVI_CI_high=np.percentile(bs[:, 2], 97.5),
                            spearman_dP_dREL=rho, spearman_p=prho))
        else:
            reg.append(dict(city=c, n_blocks=len(g)))
        del P20, dREL, dNDVI, dP; gc.collect()
    CHG = pd.DataFrame(rows); CHG.to_csv(RES / "T_F4_change_categories.csv", index=False)
    CREG = pd.DataFrame(reg); CREG.to_csv(RES / "T_F4_change_regression_blocks.csv", index=False)
    print("\nF4 change in relative LST, (2024-25) minus (2019-20), by settlement change class (C, 95% block-bootstrap CI):\n", CHG.round(3).to_string(index=False))
    print("\nF4 1 km block regression dRelLST ~ dP + dNDVI (C per unit change):\n", CREG.round(3).to_string(index=False))
    fig, axs = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
    for ax, c in zip(axs, D):
        t = CHG[CHG.city == c]; yy = np.arange(len(t))
        ax.barh(yy, t.dRelLST_C, xerr=[t.dRelLST_C - t.CI_low, t.CI_high - t.dRelLST_C], color="0.6", capsize=3)
        ax.set_yticks(yy); ax.set_yticklabels([s.split(" ")[0] for s in t.category]); ax.axvline(0, color="k", lw=0.8); ax.set_title(c)
        ax.set_xlabel("change in relative LST (C)")
    plt.tight_layout(); plt.savefig(RES / "F_F4_change_categories.png", dpi=200)

def F5():
    global POPC
    rows = []
    for c, d in D.items():
        m = masks(d); pop = np.nan_to_num(d["POP_per30m"]); aoi = d["AOI"]
        km2 = aoi.sum() * (abs(Affine(*d["tr90"]).a) ** 2) / 1e6
        rows.append(dict(city=c, AOI_km2=round(km2, 1), pop_AOI=round(float(pop[aoi].sum())), density_per_km2=round(float(pop[aoi].sum()) / km2),
                         pop_informal=round(float(pop[m["inf"]].sum())), informal_pop_share=float(pop[m["inf"]].sum() / pop[aoi].sum()),
                         informal_area_share=float(m["inf"].sum() / aoi.sum()), max_pop_per_90m_cell=round(float(pop.max()), 1)))
    POPC = pd.DataFrame(rows); POPC.to_csv(RES / "T_F5_population_check.csv", index=False)
    print("F5 population check (compare pop_AOI with census/official figures):\n", POPC.round(3).to_string(index=False))

def F6():
    out = {}
    items = {
        "F1_years_informal_hotter_L8L9": lambda: PER[PER.series == "L8+L9"].set_index("city").years_informal_hotter.to_dict(),
        "F1_sign_test_p_L8L9": lambda: PER[PER.series == "L8+L9"].set_index("city").sign_test_p.round(4).to_dict(),
        "F1_mean_gap_C_L8L9": lambda: {r.city: f"{r.mean_gap_C:.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}]" for r in PER[PER.series == "L8+L9"].itertuples()},
        "F2_LOCO_R2_REL_reduced": lambda: LOCO2[(LOCO2.target == "REL") & (LOCO2.model == "reduced 13")].set_index("held_out_city").R2.round(3).to_dict(),
        "F2_LOCO_R2_REL_reduced_noELEV": lambda: LOCO2[(LOCO2.target == "REL") & (LOCO2.model == "reduced no ELEV/SLOPE")].set_index("held_out_city").R2.round(3).to_dict(),
        "F2_block_cv_R2_reduced": lambda: CVR[(CVR.scheme == "block_1km") & (CVR.model == "reduced 13")].groupby("city").R2.mean().round(3).to_dict(),
        "F2_buffered_cv_R2_reduced": lambda: CVR[(CVR.scheme == "buffered_block_1km") & (CVR.model == "reduced 13")].groupby("city").R2.mean().round(3).to_dict(),
        "F3_PSLUM_PD_P1_minus_P0_C": lambda: PDT[(PDT.PSLUM == 1.0) & (PDT.model == "reduced")].set_index("city").PD_minus_P0_C.round(2).to_dict(),
        "F4_new_informal_minus_stable_formal_C": lambda: {r.city: f"{r.minus_stable_formal_C:.2f} [{r.diff_CI_low:.2f}, {r.diff_CI_high:.2f}] n={r.n_cells}" for r in CHG[CHG.category.str.startswith("new_")].itertuples()},
        "F4_beta_dP_C_per_unit": lambda: {r.city: f"{r.beta_dP_C_per_unit:.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}]" for r in CREG.dropna(subset=["beta_dP_C_per_unit"]).itertuples()},
        "F5_pop_AOI": lambda: POPC.set_index("city").pop_AOI.to_dict(),
    }
    for k, f in items.items():
        try: out[k] = f()
        except Exception as e: out[k] = f"not available ({type(e).__name__})"
    json.dump(out, open(RES / "SUMMARY_FOLLOWUP.json", "w"), indent=1, default=str)
    for k, v in out.items(): print(f"{k}: {v}")

STATUS = []
print(f"\n######## M3 FOLLOW-UP RUN START {dt.datetime.now():%Y-%m-%d %H:%M} ########")
for name, fn in [("F1 persistence 2014-2025", F1), ("F2 LOCO relative + reduced CV", F2), ("F3 SHAP reduced + PSLUM PD", F3),
                 ("F4 change model 2020-2025", F4), ("F5 population check", F5), ("F6 summary", F6)]:
    t0 = time.time(); print(f"\n================ {name}  ({dt.datetime.now():%H:%M}) ================", flush=True)
    try: fn(); res = "OK"
    except Exception as e: res = f"FAILED: {type(e).__name__}: {str(e)[:120]}"; print(traceback.format_exc())
    plt.close("all"); gc.collect()
    STATUS.append(dict(section=name, result=res, minutes=round((time.time() - t0) / 60, 1)))
    print(f"---------------- {res} ({STATUS[-1]['minutes']} min) ----------------", flush=True)
ST = pd.DataFrame(STATUS); ST.to_csv(RES / "RUN_STATUS_FOLLOWUP.csv", index=False)
print(f"\n######## M3 FOLLOW-UP RUN END {dt.datetime.now():%Y-%m-%d %H:%M} ########\n" + ST.to_string(index=False))
print("\nSEND CLAUDE: Desktop/M3_RESULTS/RUN_LOG_FOLLOWUP.txt")
sys.stdout = _OUT; LOGF.close()