# %% CELL 0 ===== M3 ANALYSIS: SETTINGS + BUILD 90 m CITY DATASETS (run first) =====
# Reads: Desktop/M3_GEE/exports (GEE files incl. M3_<CITY>_modis_2025.tif), Project folder OutPut (2025 slum probability), Cities AOI.
# Writes: Desktop/M3_RESULTS (tables .csv + figures .png + cached 90 m stacks .npz)
from pathlib import Path
import warnings, json, numpy as np, pandas as pd, rasterio, geopandas as gpd, matplotlib.pyplot as plt
from rasterio.merge import merge
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from affine import Affine
from scipy import ndimage, stats
warnings.filterwarnings("ignore")

HOME = Path.home()
ROOT = HOME / "Desktop" / "Ws.KMG" / "Project IV From Emmy"
EXP = HOME / "Desktop" / "M3_GEE" / "exports"
RES = HOME / "Desktop" / "M3_RESULTS"; RES.mkdir(parents=True, exist_ok=True)
CITY = {"WDH": "Windhoek", "GBE": "Gaborone", "MPM": "Maputo", "JNB": "Johannesburg"}
YRS = list(range(2014, 2026))
P_INF, P_FRM = 0.7, 0.3          # informal / formal thresholds on slum probability
BUILT_INF, BUILT_FRM, BUILT_RURAL = 0.3, 0.5, 0.1   # Dynamic World built probability rules
MIN_OBS, BLOCK_M, SEED = 3, 1000, 42
rng = np.random.default_rng(SEED)

def read_tif(stem, scale=None, nod=None):
    files = sorted(f for f in EXP.glob(f"{stem}*.tif") if ("L8only" in f.name) == ("L8only" in stem))
    if not files: raise FileNotFoundError(stem)
    src = [rasterio.open(f) for f in files]
    arr, tr = merge(src) if len(src) > 1 else (src[0].read(), src[0].transform)
    names, crs, nod = list(src[0].descriptions), src[0].crs, src[0].nodata if nod is None else nod
    arr = arr.astype("float32"); arr[arr == nod] = np.nan
    return arr, tr, crs, names

def agg3(a, how="mean"):
    """30 m -> 90 m block aggregation (3 x 3), NaN-aware."""
    H, W = a.shape[-2] // 3 * 3, a.shape[-1] // 3 * 3
    b = a[..., :H, :W].reshape(a.shape[:-2] + (H // 3, 3, W // 3, 3))
    return np.nanmean(b, axis=(-3, -1)) if how == "mean" else np.nansum(b, axis=(-3, -1))

def load_prob(name, dst_shape, dst_tr, dst_crs):
    """2025 slum probability (10 m) -> 90 m mean on the LST grid. Finds <City>*2025*Prob*.tif under OutPut."""
    cands = [f for f in (ROOT / "OutPut").rglob("*.tif") if name.lower()[:5] in f.name.lower()
             and "2025" in f.name and "prob" in f.name.lower()]
    if not cands: raise FileNotFoundError(f"No 2025 probability tif for {name} in {ROOT / 'OutPut'}")
    f = sorted(cands, key=lambda p: len(p.name))[0]; print(f"   {name}: slum probability = {f.name}")
    with rasterio.open(f) as s:
        a = s.read(1).astype("float32")
        if s.nodata is not None: a[a == s.nodata] = np.nan
        mx = np.nanmax(a); a = a / (1.0 if mx <= 1.0001 else 100.0 if mx <= 100 else 255.0)
        out = np.full(dst_shape, np.nan, "float32")
        reproject(a, out, src_transform=s.transform, src_crs=s.crs, dst_transform=dst_tr, dst_crs=dst_crs,
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    return out

def build_city(code):
    name = CITY[code]; cache = RES / f"stack90_{code}.npz"
    if cache.exists(): return dict(np.load(cache, allow_pickle=True))
    L, tr, crs, ln = read_tif(f"M3_{code}_LST_series")
    L8, _, _, _ = read_tif(f"M3_{code}_LST_series_L8only")
    P, trp, _, pn = read_tif(f"M3_{code}_predictors_2025", nod=-9999)
    if P.shape[1:] != L.shape[1:]: raise ValueError(f"{code}: predictor grid {P.shape} != LST grid {L.shape}")
    tr90 = Affine(tr.a * 3, 0, tr.c, 0, tr.e * 3, tr.f)
    d = {"code": code, "crs": crs.to_wkt(), "tr90": np.array(tr90)[:6]}
    lst = agg3(L[:12] * 0.01); d["LST"] = lst                          # 12 x H x W  (degC)
    d["LST8"] = agg3(L8[:12] * 0.01)
    d["NOBS"] = agg3(np.where(np.isnan(L[12:]), 0, L[12:]))            # clear observations per season
    pnames = pn if all(pn) else ["L_NDVI", "L_NDBI", "L_MNDWI", "L_ALBEDO", "S2_NDVI", "S2_NDBI", "S2_MNDWI", "S2_BSI",
        "DW_water", "DW_trees", "DW_grass", "DW_crops", "DW_shrub", "DW_built", "DW_bare", "DW_label", "ELEV", "SLOPE",
        "JRC_OCC", "POP_per30m", "MOD_DAY", "MOD_NIGHT", "MYD_DAY", "MYD_NIGHT"]
    for i, b in enumerate(pnames):
        if b == "DW_label": continue
        if b == "POP_per30m": P[i] = np.where(P[i] < 0, 0, P[i])        # GHS-POP ocean no-data (-200 x 0.09) -> 0
        d[b] = agg3(P[i], "sum") if b == "POP_per30m" else agg3(P[i])
    # MODIS LST: replaced by the QC-fixed export (LST produced + error <= 2 K), same 30 m grid
    M, trm, _, mn = read_tif(f"M3_{code}_modis_2025", nod=-9999)
    if M.shape[1:] != L.shape[1:] or trm != tr: raise ValueError(f"{code}: modis grid differs from LST grid")
    mn = mn if all(mn) else ["MOD_DAY", "MOD_NIGHT", "MYD_DAY", "MYD_NIGHT", "MOD_DAY_N", "MOD_NIGHT_N", "MYD_DAY_N", "MYD_NIGHT_N"]
    for i, b in enumerate(mn): d[b] = agg3(M[i])
    H, W = lst.shape[1:]
    d["PSLUM"] = load_prob(name, (H, W), tr90, crs)
    shp = [s for s in (ROOT / "Cities AOI").rglob("*.shp") if name.lower()[:5] in str(s).lower()]
    gs = pd.concat([gpd.read_file(s).to_crs(crs) for s in shp]).geometry
    aoi = gpd.GeoSeries([gs.union_all() if hasattr(gs, "union_all") else gs.unary_union], crs=crs)
    d["AOI"] = rasterize([(g, 1) for g in aoi.geometry], (H, W), transform=tr90, fill=0).astype(bool)
    d["DIST"] = ndimage.distance_transform_edt(~d["AOI"]) * abs(tr90.a)   # m outside the AOI
    rr, cc = np.indices((H, W)); x = tr90.c + (cc + 0.5) * tr90.a; y = tr90.f + (rr + 0.5) * tr90.e
    d["BLOCK"] = (np.floor(x / BLOCK_M).astype(np.int64) * 100000 + np.floor(y / BLOCK_M).astype(np.int64))
    d["X"], d["Y"] = x.astype("float32"), y.astype("float32")
    np.savez_compressed(cache, **d)
    return dict(np.load(cache, allow_pickle=True))

def masks(d, p_inf=P_INF, use_dw=True, ring=10000):
    water = (np.nan_to_num(d["JRC_OCC"]) >= 50) | (np.nan_to_num(d["DW_water"]) >= 0.5)
    ok = ~water & np.isfinite(d["LST"][-1]) & (d["NOBS"][-1] >= MIN_OBS)
    built = np.nan_to_num(d["DW_built"]); P = d["PSLUM"]
    inf = d["AOI"] & ok & (P > p_inf) & ((built >= BUILT_INF) if use_dw else True)
    frm = d["AOI"] & ok & (P < P_FRM) & (built >= BUILT_FRM)
    urb = d["AOI"] & ok & (built >= BUILT_FRM)
    elev_med = np.nanmedian(d["ELEV"][urb]) if urb.any() else np.nanmedian(d["ELEV"][d["AOI"]])
    tol = 50
    while True:
        rural = (~d["AOI"]) & (d["DIST"] > 0) & (d["DIST"] <= ring) & ok & (built < BUILT_RURAL) & (np.abs(d["ELEV"] - elev_med) <= tol)
        if rural.sum() >= 200 or tol >= 200: break
        tol += 50
    return dict(ok=ok, inf=inf, frm=frm, urb=urb, rural=rural, elev_tol=tol, water=water)

D = {}
for c in CITY:
    D[c] = build_city(c); m = masks(D[c])
    print(f"{c}: grid {D[c]['LST'].shape[1:]} (90 m) | informal {m['inf'].sum():,} | formal {m['frm'].sum():,} | "
          f"urban built {m['urb'].sum():,} | rural ring {m['rural'].sum():,} (elev tol ±{m['elev_tol']} m)")

# %% CELL 1 ===== R2 LST QA (Landsat vs MODIS) + R3 SUHI in degC per season and ring =====
def blocks_mean(a, k=11):
    H, W = a.shape[0] // k * k, a.shape[1] // k * k
    return np.nanmean(a[:H, :W].reshape(H // k, k, W // k, k), axis=(1, 3))
qa = []
for c, d in D.items():
    m = masks(d); l = np.where(m["ok"], d["LST"][-1], np.nan)
    for mod in ["MOD_DAY", "MYD_DAY"]:
        a, b = blocks_mean(l), blocks_mean(d[mod]); v = np.isfinite(a) & np.isfinite(b)
        r = stats.pearsonr(a[v], b[v])[0] if v.sum() > 10 else np.nan
        qa.append(dict(city=c, modis=mod, n_1km=int(v.sum()), r=round(r, 3), bias_C=round(float(np.mean(a[v] - b[v])), 2),
                       RMSE_C=round(float(np.sqrt(np.mean((a[v] - b[v]) ** 2))), 2),
                       clear_obs_2025_median=float(np.nanmedian(d["NOBS"][-1][d["AOI"]]))))
QA = pd.DataFrame(qa); QA.to_csv(RES / "T_R2_LST_QA.csv", index=False); print("R2 Landsat vs MODIS (1 km):\n", QA.to_string(index=False))

suhi = []
for c, d in D.items():
    for ring in [5000, 10000, 15000]:
        m = masks(d, ring=ring)
        for i, y in enumerate(YRS):
            for tag, S in [("L8+L9", d["LST"]), ("L8only", d["LST8"])]:
                ok_y = np.isfinite(S[i]) & (d["NOBS"][i] >= MIN_OBS)
                u, r = S[i][m["urb"] & ok_y], S[i][m["rural"] & ok_y]
                suhi.append(dict(city=c, ring_km=ring // 1000, season=y, series=tag, n_urban=u.size, n_rural=r.size,
                                 urban_C=np.nanmean(u), rural_C=np.nanmean(r), SUHI_C=np.nanmean(u) - np.nanmean(r)))
SU = pd.DataFrame(suhi); SU.to_csv(RES / "T_R3_SUHI.csv", index=False)
print("\nR3 SUHI (°C), 10 km ring, L8+L9:\n", SU[(SU.ring_km == 10) & (SU.series == "L8+L9")]
      .pivot(index="season", columns="city", values="SUHI_C").round(2).to_string())
print("\nRing sensitivity (2025):\n", SU[(SU.season == 2025) & (SU.series == "L8+L9")].pivot(index="ring_km", columns="city", values="SUHI_C").round(2).to_string())

# %% CELL 2 ===== R4 INFORMAL HEAT PENALTY (block bootstrap 95% CI + sensitivity) + R5 DECOUPLING =====
def penalty(d, m, S=None, B=1000):
    S = d["LST"][-1] if S is None else S
    li, lf = S[m["inf"]], S[m["frm"]]
    if li.size < 30 or lf.size < 30: return dict(n_inf=li.size, n_frm=lf.size, penalty_C=np.nan, CI_low=np.nan, CI_high=np.nan)
    pen = np.nanmedian(li) - np.nanmedian(lf)
    bi, bf = d["BLOCK"][m["inf"]], d["BLOCK"][m["frm"]]
    ub = np.unique(np.concatenate([bi, bf])); gi = pd.Series(li).groupby(bi).apply(np.array).to_dict()
    gf = pd.Series(lf).groupby(bf).apply(np.array).to_dict(); boots = []
    for _ in range(B):
        s = rng.choice(ub, ub.size, replace=True)
        a = np.concatenate([gi[k] for k in s if k in gi] or [np.array([np.nan])])
        b = np.concatenate([gf[k] for k in s if k in gf] or [np.array([np.nan])])
        boots.append(np.nanmedian(a) - np.nanmedian(b))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return dict(n_inf=li.size, n_frm=lf.size, penalty_C=pen, CI_low=lo, CI_high=hi)

def elev_matched(d, m, S=None, bin_m=25):
    S = d["LST"][-1] if S is None else S
    e = np.floor(d["ELEV"] / bin_m); out, w = [], []
    for b in np.unique(e[m["inf"]]):
        a, f = S[m["inf"] & (e == b)], S[m["frm"] & (e == b)]
        if a.size >= 5 and f.size >= 5: out.append(np.nanmedian(a) - np.nanmedian(f)); w.append(a.size)
    return np.average(out, weights=w) if out else np.nan

pen = []
for c, d in D.items():
    base = masks(d)
    pen.append(dict(city=c, variant="main (P>0.7, DW built, L8+L9)", **penalty(d, base)))
    for p in [0.6, 0.8]: pen.append(dict(city=c, variant=f"P>{p}", **penalty(d, masks(d, p_inf=p), B=300)))
    pen.append(dict(city=c, variant="no DW built mask", **penalty(d, masks(d, use_dw=False), B=300)))
    pen.append(dict(city=c, variant="Landsat-8 only", **penalty(d, base, S=d["LST8"][-1], B=300)))
    pen.append(dict(city=c, variant="elevation-matched (25 m bins)", n_inf=int(base["inf"].sum()), n_frm=int(base["frm"].sum()),
                    penalty_C=elev_matched(d, base), CI_low=np.nan, CI_high=np.nan))
PEN = pd.DataFrame(pen); PEN.to_csv(RES / "T_R4_penalty.csv", index=False)
print("R4 informal heat penalty (°C, 2025):\n", PEN.round(2).to_string(index=False))

main = PEN[PEN.variant.str.startswith("main")].set_index("city")
fig, ax = plt.subplots(figsize=(6, 3.2)); yy = np.arange(len(main))
ax.errorbar(main.penalty_C, yy, xerr=[main.penalty_C - main.CI_low, main.CI_high - main.penalty_C], fmt="o", color="k", capsize=4)
ax.axvline(0, color="grey", lw=0.8); ax.set_yticks(yy); ax.set_yticklabels(main.index)
ax.set_xlabel("Informal − formal LST, 2025 (°C, median, 95% block-bootstrap CI)"); plt.tight_layout()
plt.savefig(RES / "F_R4_penalty_forest.png", dpi=200); plt.show()

dec, city_rows = [], []
for c, d in D.items():
    m = masks(d); S = d["LST"][-1]; rural_mean = np.nanmean(S[m["rural"]])
    df = pd.DataFrame({"b": d["BLOCK"][m["urb"] | m["inf"]], "lst": S[m["urb"] | m["inf"]],
                       "inf": m["inf"][m["urb"] | m["inf"]], "frm": m["frm"][m["urb"] | m["inf"]]})
    g = df.groupby("b").apply(lambda t: pd.Series(dict(n_inf=t.inf.sum(), n_frm=t.frm.sum(), suhi=t.lst.mean() - rural_mean,
                     pen=t.lst[t.inf].mean() - t.lst[t.frm].mean())))
    g = g[(g.n_inf >= 10) & (g.n_frm >= 10)]
    if len(g) >= 8:
        rho = stats.spearmanr(g.suhi, g.pen)[0]
        bs = [stats.spearmanr(*g.sample(len(g), replace=True, random_state=k)[["suhi", "pen"]].T.values)[0] for k in range(500)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    else: rho = lo = hi = np.nan
    dec.append(dict(city=c, n_blocks=len(g), spearman_rho=rho, CI_low=lo, CI_high=hi))
    city_rows.append(dict(city=c, SUHI_2025_C=SU[(SU.city == c) & (SU.ring_km == 10) & (SU.season == 2025) & (SU.series == "L8+L9")].SUHI_C.iloc[0],
                          penalty_2025_C=main.loc[c, "penalty_C"]))
DEC = pd.DataFrame(dec); CR = pd.DataFrame(city_rows)
CR["rank_SUHI"] = CR.SUHI_2025_C.rank(ascending=False); CR["rank_penalty"] = CR.penalty_2025_C.rank(ascending=False)
DEC.to_csv(RES / "T_R5_decoupling_within_city.csv", index=False); CR.to_csv(RES / "T_R5_decoupling_city_ranks.csv", index=False)
print("\nR5 city ranks (decoupling if ranks differ):\n", CR.round(2).to_string(index=False))
print("\nR5 within-city 1 km blocks, Spearman(block SUHI, block penalty):\n", DEC.round(3).to_string(index=False))

# %% CELL 3 ===== R6 TREND 2014-2025: relative LST (minus rural ring), Sen slope + Mann-Kendall =====
def mann_kendall(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    if n < 6: return np.nan, np.nan, np.nan
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    var = n * (n - 1) * (2 * n + 5) / 18; z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    slope = np.median([(x[j] - x[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)])
    return slope, z, 2 * (1 - stats.norm.cdf(abs(z)))
tr_rows, series_rows = [], []
for c, d in D.items():
    m = masks(d)
    for tag, S in [("L8+L9", d["LST"]), ("L8only", d["LST8"])]:
        rel = {k: [] for k in ["informal", "formal", "urban_built"]}
        for i, y in enumerate(YRS):
            ok_y = np.isfinite(S[i]) & (d["NOBS"][i] >= MIN_OBS); rmed = np.nanmedian(S[i][m["rural"] & ok_y])
            for k, mk in [("informal", m["inf"]), ("formal", m["frm"]), ("urban_built", m["urb"])]:
                rel[k].append(np.nanmean(S[i][mk & ok_y]) - rmed)
            series_rows.append(dict(city=c, series=tag, season=y, **{f"rel_{k}": rel[k][-1] for k in rel}))
        rel["informal_minus_formal"] = list(np.array(rel["informal"]) - np.array(rel["formal"]))
        for k, v in rel.items():
            sl, z, p = mann_kendall(v)
            tr_rows.append(dict(city=c, series=tag, zone=k, sen_slope_C_per_yr=sl, mk_z=z, p_value=p, significant_0_05=p < 0.05))
TR = pd.DataFrame(tr_rows); TS = pd.DataFrame(series_rows)
TR.to_csv(RES / "T_R6_trend.csv", index=False); TS.to_csv(RES / "T_R6_relative_series.csv", index=False)
print("R6 Sen slope (°C/yr) of LST relative to the rural ring, 2014-2025:\n",
      TR.pivot_table(index=["city", "zone"], columns="series", values="sen_slope_C_per_yr").round(3).to_string())
era = EXP / "M3_scene_counts_era5.csv"
if era.exists():
    E = pd.read_csv(era); rur = SU[(SU.ring_km == 10) & (SU.series == "L8+L9")][["city", "season", "rural_C"]]
    J = E.merge(rur, on=["city", "season"])
    print("\nERA5 check: correlation of rural-ring LST with ERA5 2 m air temperature per city:")
    print(J.groupby("city").apply(lambda t: round(stats.pearsonr(t.era5_t2m_C, t.rural_C)[0], 2)).to_string())
fig, axs = plt.subplots(1, 4, figsize=(18, 3.6), sharey=True)
for ax, c in zip(axs, D):
    t = TS[(TS.city == c) & (TS.series == "L8+L9")]
    for k, col in [("rel_informal", "tab:red"), ("rel_formal", "tab:blue")]: ax.plot(t.season, t[k], "-o", ms=3, color=col, label=k[4:])
    ax.axhline(0, color="grey", lw=0.8); ax.set_title(c); ax.set_xlabel("warm season")
axs[0].set_ylabel("LST − rural ring (°C)"); axs[0].legend(); plt.tight_layout(); plt.savefig(RES / "F_R6_trend.png", dpi=200); plt.show()

# %% CELL 4 ===== R7 RANDOM FOREST: random vs block vs buffered CV, LOCO, residual Moran's I, with/without elevation =====
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.spatial import cKDTree
FEAT = ["L_NDVI", "L_NDBI", "L_MNDWI", "L_ALBEDO", "S2_NDVI", "S2_NDBI", "S2_MNDWI", "S2_BSI", "DW_built", "DW_bare",
        "DW_trees", "DW_grass", "ELEV", "SLOPE", "POP_per30m", "PSLUM"]
NPC = 5000; SHARE = {"informal": 0.25, "formal": 0.25, "other_urban": 0.30, "non_urban": 0.20}
rows = []
for c, d in D.items():
    m = masks(d); near = (d["AOI"] | (d["DIST"] <= 5000)) & m["ok"]
    cls = np.full(m["ok"].shape, "", object)
    cls[near] = "non_urban"; cls[d["AOI"] & m["ok"] & (np.nan_to_num(d["DW_built"]) >= BUILT_INF)] = "other_urban"
    cls[m["frm"]] = "formal"; cls[m["inf"]] = "informal"
    rr, cc = np.indices(cls.shape); key = (rr // 2) * 100000 + cc // 2          # ≥ 180 m spacing: one cell per 2x2
    for k, sh in SHARE.items():
        idx = np.flatnonzero(cls.ravel() == k); rng.shuffle(idx)
        _, first = np.unique(key.ravel()[idx], return_index=True); idx = idx[np.sort(first)][: int(NPC * sh)]
        r_, c_ = np.unravel_index(idx, cls.shape)
        t = pd.DataFrame({f: d[f][r_, c_] for f in FEAT}); t["LST"] = d["LST"][-1][r_, c_]
        t["city"], t["cls"], t["block"], t["x"], t["y"] = c, k, d["BLOCK"][r_, c_], d["X"][r_, c_], d["Y"][r_, c_]
        rows.append(t)
SMP = pd.concat(rows, ignore_index=True).dropna(subset=FEAT + ["LST"]); SMP.to_csv(RES / "S2_RF_sample.csv", index=False)
print("RF sample:", SMP.groupby(["city", "cls"]).size().unstack().to_string())

def morans_i(xy, res, k=8):
    tree = cKDTree(xy); _, nn = tree.query(xy, k + 1); z = res - res.mean()
    return float((len(z) / (len(z) * k)) * np.sum(z[:, None] * z[nn[:, 1:]]) / np.sum(z ** 2))
def fit_eval(tr_, te_, feats, seed):
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=seed)
    rf.fit(tr_[feats], tr_.LST); p = rf.predict(te_[feats]); res = te_.LST.values - p
    return dict(R2=r2_score(te_.LST, p), RMSE=np.sqrt(mean_squared_error(te_.LST, p)), MAE=mean_absolute_error(te_.LST, p),
                MoranI_resid=morans_i(te_[["x", "y"]].values, res) if len(te_) > 20 else np.nan)
cv = []
for feats, fname in [(FEAT, "all predictors"), ([f for f in FEAT if f not in ("ELEV", "SLOPE")], "without ELEV/SLOPE")]:
    for seed in [42, 7, 2026]:
        for scheme in ["random", "block_1km", "buffered_block_1km"]:
            for c, t in SMP.groupby("city"):
                t = t.reset_index(drop=True)
                folds = KFold(5, shuffle=True, random_state=seed).split(t) if scheme == "random" else \
                        GroupKFold(5).split(t, groups=t.block)
                for k, (a, b) in enumerate(folds):
                    tr_, te_ = t.iloc[a], t.iloc[b]
                    if scheme == "buffered_block_1km":
                        dist, _ = cKDTree(te_[["x", "y"]].values).query(tr_[["x", "y"]].values)
                        tr_ = tr_[dist > 1000]
                    cv.append(dict(model=fname, seed=seed, scheme=scheme, city=c, fold=k, n_train=len(tr_), **fit_eval(tr_, te_, feats, seed)))
CV = pd.DataFrame(cv); CV.to_csv(RES / "T_R7_cv_all_folds.csv", index=False)
CVS = CV.groupby(["model", "scheme", "city"])[["R2", "RMSE", "MAE", "MoranI_resid"]].agg(["mean", "std"]).round(3)
CVS.to_csv(RES / "T_R7_cv_summary.csv"); print("R7 CV summary (mean, sd over 5 folds x 3 seeds):\n", CVS.to_string())
loco = []
for feats, fname in [(FEAT, "all predictors"), ([f for f in FEAT if f not in ("ELEV", "SLOPE")], "without ELEV/SLOPE")]:
    for c in D:
        r = fit_eval(SMP[SMP.city != c], SMP[SMP.city == c], feats, SEED)
        loco.append(dict(model=fname, held_out_city=c, **r))
LOCO = pd.DataFrame(loco); LOCO.to_csv(RES / "T_R7_LOCO.csv", index=False); print("\nR7 leave-one-city-out:\n", LOCO.round(3).to_string(index=False))

# %% CELL 5 ===== R8 SHAP (pooled model, with and without elevation; per-city importance) =====
try:
    import shap
except ImportError:
    shap = None; print("shap not installed -> permutation importance only (install: conda install -c conda-forge shap)")
from sklearn.inspection import permutation_importance
imp_rows = []
for feats, fname in [(FEAT, "all"), ([f for f in FEAT if f not in ("ELEV", "SLOPE")], "noELEV")]:
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=-1, random_state=SEED).fit(SMP[feats], SMP.LST)
    sub = pd.concat([t.sample(min(250, len(t)), random_state=SEED) for _, t in SMP.groupby("city")])
    if shap is not None:
        sv = shap.TreeExplainer(rf).shap_values(sub[feats], check_additivity=False)
        for c in D:
            msk = (sub.city == c).values
            for j, f in enumerate(feats): imp_rows.append(dict(model=fname, city=c, feature=f, mean_abs_SHAP=np.abs(sv[msk, j]).mean()))
        plt.figure(); shap.summary_plot(sv, sub[feats], show=False, max_display=12)
        plt.title(f"SHAP, pooled RF ({fname})"); plt.tight_layout(); plt.savefig(RES / f"F_R8_SHAP_{fname}.png", dpi=200); plt.show()
    pi = permutation_importance(rf, sub[feats], sub.LST, n_repeats=5, random_state=SEED, n_jobs=-1)
    for j, f in enumerate(feats): imp_rows.append(dict(model=fname, city="ALL", feature=f, permutation_importance=pi.importances_mean[j]))
IMP = pd.DataFrame(imp_rows); IMP.to_csv(RES / "T_R8_importance.csv", index=False)
if "mean_abs_SHAP" in IMP:
    top = IMP.dropna(subset=["mean_abs_SHAP"]).sort_values("mean_abs_SHAP", ascending=False).groupby(["model", "city"]).head(5)
    print("R8 top-5 drivers by mean |SHAP| (°C):\n", top.pivot_table(index=["model", "city"], columns="feature", values="mean_abs_SHAP").round(2).to_string())
vif = SMP[FEAT].corr().abs().round(2); vif.to_csv(RES / "T_R8_predictor_correlation.csv")

# %% CELL 6 ===== R9 HOTSPOTS (Getis-Ord Gi*), R10 EXPOSURE (population), R11 NIGHT (MODIS) =====
hs_rows, night_rows = [], []
fig, axs = plt.subplots(1, 4, figsize=(20, 5))
for ax, (c, d) in zip(axs, D.items()):
    m = masks(d); v = d["AOI"] & m["ok"]; x = np.where(v, d["LST"][-1], 0.0); w = np.ones((5, 5))  # 450 m window
    sw = ndimage.convolve(v.astype(float), w, mode="constant"); swx = ndimage.convolve(x, w, mode="constant")
    n = v.sum(); xb = x[v].mean(); s = x[v].std()
    gi = (swx - xb * sw) / (s * np.sqrt(np.maximum(n * sw - sw ** 2, 1e-9) / (n - 1))); gi[~v] = np.nan
    hot = (gi > 1.96) & v; pop = np.nan_to_num(d["POP_per30m"])
    hs_rows.append(dict(city=c, AOI_cells=int(n), hotspot_cells=int(hot.sum()), hotspot_share_of_city=hot.sum() / n,
                        informal_share_of_city=m["inf"].sum() / n, informal_share_of_hotspots=(hot & m["inf"]).sum() / max(hot.sum(), 1),
                        share_of_informal_in_hotspots=(hot & m["inf"]).sum() / max(m["inf"].sum(), 1),
                        pop_total=pop[v].sum(), pop_informal=pop[m["inf"]].sum(), pop_informal_hotspot=pop[hot & m["inf"]].sum()))
    im = ax.imshow(gi, cmap="RdBu_r", vmin=-4, vmax=4); ax.set_title(f"{c} Gi* z (LST 2025)"); ax.axis("off")
    ax.contour(m["inf"], levels=[0.5], colors="k", linewidths=0.4)
    k = 11; inf_share = blocks_mean(m["inf"].astype(float)); built = blocks_mean(np.nan_to_num(d["DW_built"]))
    for mod in ["MOD_NIGHT", "MYD_NIGHT"]:
        nt = blocks_mean(d[mod]); ok = np.isfinite(nt) & (built > 0.3) & np.isfinite(inf_share)
        rho, p = stats.spearmanr(inf_share[ok], nt[ok]) if ok.sum() > 10 else (np.nan, np.nan)
        night_rows.append(dict(city=c, modis=mod, n_1km_built=int(ok.sum()), spearman_informal_share_vs_nightLST=rho, p_value=p))
plt.colorbar(im, ax=axs, shrink=0.6); plt.savefig(RES / "F_R9_hotspots.png", dpi=200); plt.show()
HS = pd.DataFrame(hs_rows); HS["informal_hotspot_overrepresentation"] = HS.informal_share_of_hotspots / HS.informal_share_of_city
HS.to_csv(RES / "T_R9_R10_hotspots_exposure.csv", index=False); NT = pd.DataFrame(night_rows); NT.to_csv(RES / "T_R11_night.csv", index=False)
print("R9/R10 hotspots and exposure:\n", HS.round(3).to_string(index=False)); print("\nR11 night (1 km):\n", NT.round(3).to_string(index=False))

# %% CELL 7 ===== SUMMARY: one table to send to Claude =====
summary = {
    "R2_LST_vs_MODIS_r": QA.groupby("city").r.mean().round(2).to_dict(),
    "R3_SUHI_2025_10km_C": CR.set_index("city").SUHI_2025_C.round(2).to_dict(),
    "R4_penalty_2025_C": {c: f"{r.penalty_C:.2f} [{r.CI_low:.2f}, {r.CI_high:.2f}]" for c, r in main.iterrows()},
    "R5_within_city_rho": DEC.set_index("city").spearman_rho.round(2).to_dict(),
    "R6_informal_minus_formal_slope_C_yr": TR[(TR.zone == "informal_minus_formal") & (TR.series == "L8+L9")].set_index("city").sen_slope_C_per_yr.round(3).to_dict(),
    "R7_block_cv_R2_all": CV[(CV.scheme == "block_1km") & (CV.model == "all predictors")].groupby("city").R2.mean().round(2).to_dict(),
    "R7_random_cv_R2_all": CV[(CV.scheme == "random") & (CV.model == "all predictors")].groupby("city").R2.mean().round(2).to_dict(),
    "R7_LOCO_R2": LOCO[LOCO.model == "all predictors"].set_index("held_out_city").R2.round(2).to_dict(),
    "R9_informal_overrep_in_hotspots": HS.set_index("city").informal_hotspot_overrepresentation.round(2).to_dict(),
}
json.dump(summary, open(RES / "SUMMARY.json", "w"), indent=1)
for k, v in summary.items(): print(f"{k}: {v}")
print("\nAll tables and figures are in", RES)
