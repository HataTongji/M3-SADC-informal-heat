# ===== M3 FIGURES FIX: redraws Fig. 1, 6, 7, 8 only (PNG 600 dpi + PDF) =====
import os, sys
_lib = os.path.join(sys.prefix, "Library", "bin")
if os.path.isdir(_lib):
    os.environ["PATH"] = _lib + os.pathsep + os.environ["PATH"]
    if hasattr(os, "add_dll_directory"): os.add_dll_directory(_lib)
import warnings, traceback; warnings.filterwarnings("ignore")
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy import ndimage
from affine import Affine

RES = Path.home() / "Desktop" / "M3_RESULTS"; OUT = RES / "FIGURES"; OUT.mkdir(exist_ok=True)
CITY = {"JNB": "Johannesburg", "WDH": "Windhoek", "GBE": "Gaborone", "MPM": "Maputo"}
COL = {"JNB": "#0072B2", "WDH": "#E69F00", "GBE": "#009E73", "MPM": "#CC79A7"}
P_INF, P_FRM, BUILT_INF, BUILT_FRM, MIN_OBS = 0.7, 0.3, 0.3, 0.5, 3
FEAT_R = ["L_NDVI", "L_NDBI", "L_MNDWI", "L_ALBEDO", "S2_NDBI", "DW_built", "DW_bare", "DW_trees", "DW_grass", "ELEV", "SLOPE", "POP_per30m", "PSLUM"]
NICE = {"L_NDVI": "NDVI (Landsat)", "L_NDBI": "NDBI (Landsat)", "L_MNDWI": "MNDWI (Landsat)", "L_ALBEDO": "Albedo (Landsat)",
        "S2_NDBI": "NDBI (Sentinel-2)", "DW_built": "Built (DW)", "DW_bare": "Bare (DW)", "DW_trees": "Trees (DW)", "DW_grass": "Grass (DW)",
        "ELEV": "Elevation", "SLOPE": "Slope", "POP_per30m": "Population", "PSLUM": "Informal probability"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False})
WHITE = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)

def save(fig, name):
    for nm in [name, name + "_v2", name + "_v3"]:
        try:
            fig.savefig(OUT / f"{nm}.png", dpi=600, bbox_inches="tight"); fig.savefig(OUT / f"{nm}.pdf", bbox_inches="tight")
            print("  saved", OUT / f"{nm}.png"); break
        except OSError:
            print(f"  {nm}.png is locked (open in another program?) -> trying another name")
    plt.close(fig)

def masks(d):
    water = (np.nan_to_num(d["JRC_OCC"]) >= 50) | (np.nan_to_num(d["DW_water"]) >= 0.5)
    ok = ~water & np.isfinite(d["LST"][-1]) & (d["NOBS"][-1] >= MIN_OBS)
    built = np.nan_to_num(d["DW_built"]); P = d["PSLUM"]
    return dict(ok=ok, inf=d["AOI"] & ok & (P > P_INF) & (built >= BUILT_INF), water=water)

def extent(d):
    tr = Affine(*d["tr90"]); H, W = d["LST"].shape[1:]
    return [tr.c / 1000, (tr.c + W * tr.a) / 1000, (tr.f + H * tr.e) / 1000, tr.f / 1000]

def crop(d, pad=12):
    r, c = np.where(d["AOI"]); H, W = d["AOI"].shape
    return slice(max(r.min() - pad, 0), min(r.max() + pad, H)), slice(max(c.min() - pad, 0), min(c.max() + pad, W))

def scalebar(ax, ext, km=10):
    w, h = ext[1] - ext[0], ext[3] - ext[2]; x0, y0 = ext[0] + 0.05 * w, ext[2] + 0.06 * h
    ax.plot([x0, x0 + km], [y0, y0], color="k", lw=2, solid_capstyle="butt")
    ax.text(x0 + km / 2, y0 + 0.025 * h, f"{km} km", ha="center", va="bottom", fontsize=7, bbox=WHITE)
    ax.annotate("N", xy=(0.93, 0.95), xytext=(0.93, 0.80), xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="center", fontsize=8, fontweight="bold", bbox=WHITE, arrowprops=dict(arrowstyle="-|>", color="k", lw=1))

print("loading stacks ..."); D = {c: dict(np.load(RES / f"stack90_{c}.npz", allow_pickle=True)) for c in CITY}
print("CHECK: cells with LST < 5 C that pass the analysis mask (should be 0 everywhere)")
for c, d in D.items():
    m = masks(d); L0 = np.nan_to_num(d["LST"][-1], nan=99); low = m["ok"] & (L0 < 5)
    print(f"  {c}: all={int(low.sum())}  inside city={int((low & d['AOI']).sum())}  fill-like cells shown in old Fig 1={int((L0 < 5).sum())}")

def fig1():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.8))
    for k, (ax, c) in enumerate(zip(axs.ravel(), CITY)):
        d = D[c]; m = masks(d); ext = extent(d); L = d["LST"][-1]
        good = m["ok"] & (np.nan_to_num(L, nan=-99) > 5); lst = np.where(good, L, np.nan)
        ref = lst[d["AOI"] & good] if (d["AOI"] & good).sum() > 100 else lst[good]
        vmin, vmax = np.nanpercentile(ref, [2, 98])
        im = ax.imshow(lst, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, extent=ext, interpolation="nearest")
        ax.contour(d["AOI"].astype(float), levels=[0.5], colors="k", linewidths=0.9, extent=ext, origin="upper")
        if m["inf"].any(): ax.contour(m["inf"].astype(float), levels=[0.5], colors="#6A00C8", linewidths=0.45, extent=ext, origin="upper")
        cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02, extend="both"); cb.set_label("LST, 2025 warm season (°C)", fontsize=7)
        ax.set_title(f"({'abcd'[k]}) {CITY[c]}", loc="left"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        ax.set_facecolor("#D9D9D9"); ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True); scalebar(ax, ext)
    fig.legend(handles=[Line2D([], [], color="k", lw=1, label="City boundary"),
                        Line2D([], [], color="#6A00C8", lw=1, label="Informal cells (P > 0.7, built ≥ 0.3)"),
                        Patch(fc="#D9D9D9", ec="none", label="Water or no valid LST")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.03, 1, 1]); save(fig, "Fig1_study_area")

def fig6():
    import shap
    from sklearn.ensemble import RandomForestRegressor
    SMP = pd.read_csv(RES / "S2_RF_sample.csv")
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=8, random_state=42).fit(SMP[FEAT_R], SMP.LST)
    sub = pd.concat([t.sample(min(250, len(t)), random_state=42) for _, t in SMP.groupby("city")])
    print("  computing SHAP (a few minutes) ...")
    sv = shap.TreeExplainer(rf).shap_values(sub[FEAT_R], check_additivity=False)
    plt.figure(); shap.summary_plot(sv, sub[FEAT_R].rename(columns=NICE), show=False, max_display=13, plot_size=(4.6, 3.9))
    fig = plt.gcf()
    for a in fig.axes: a.tick_params(labelsize=7); a.xaxis.label.set_size(8); a.yaxis.label.set_size(7)
    fig.axes[0].set_xlabel("SHAP value (°C contribution to predicted LST)", fontsize=8)
    try: pd.DataFrame({"city": sub.city.values}).join(pd.DataFrame(np.abs(sv), columns=FEAT_R)).groupby("city").mean().T.round(3).to_csv(OUT / "Fig6_meanabsSHAP_by_city.csv")
    except OSError: print("  Fig6_meanabsSHAP_by_city.csv is open in Excel -> not saved")
    save(fig, "Fig6_SHAP_summary")

def fig7():
    PD = pd.read_csv(RES / "T_F3_PSLUM_partial_dependence.csv"); MG = pd.read_csv(RES / "T_F3_PSLUM_marginal_bins.csv")
    mid = {"(0.0, 0.1]": 0.05, "(0.1, 0.3]": 0.2, "(0.3, 0.5]": 0.4, "(0.5, 0.7]": 0.6, "(0.7, 0.9]": 0.8, "(0.9, 1.0]": 0.95, "(0.9, 1.0001]": 0.95}
    REF = "(0.1, 0.3]"; fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for c in CITY:
        t = PD[(PD.city == c) & (PD.model == "reduced")]; axs[0].plot(t.PSLUM, t.PD_minus_P0_C, "-", color=COL[c], lw=1.4)
        t2 = PD[(PD.city == c) & (PD.model == "reduced_noELEV")]; axs[0].plot(t2.PSLUM, t2.PD_minus_P0_C, "--", color=COL[c], lw=0.8)
        g = MG[MG.city == c].copy(); r0 = g.loc[g.PSLUM_bin == REF, "mean_LST_C"]
        g = g[g.n >= 30]; g["x"] = g.PSLUM_bin.map(mid); g = g.dropna(subset=["x"]).sort_values("x")
        if len(g) and len(r0): axs[1].plot(g.x, g.mean_LST_C - float(r0.iloc[0]), "-o", color=COL[c], ms=3.5, lw=1.4)
    for a in axs: a.axhline(0, color="grey", lw=0.8)
    axs[1].axvspan(0.1, 0.3, color="#EEEEEE", zorder=0)
    axs[0].set_title("(a) Model: partial dependence", loc="left", fontsize=8); axs[0].set_xlabel("Informal-settlement probability")
    axs[0].set_ylabel("Change in predicted LST vs P = 0 (°C)")
    axs[0].legend(handles=[Line2D([], [], color=COL[c], label=CITY[c]) for c in CITY] + [Line2D([], [], color="k", ls="--", lw=0.8, label="without elevation/slope")],
                  frameon=False, fontsize=6, loc="lower left")
    axs[1].set_title("(b) Observed: mean LST by probability bin", loc="left", fontsize=8); axs[1].set_xlabel("Informal-settlement probability (bin centre)")
    axs[1].set_ylabel("Mean LST minus the 0.1–0.3 bin (°C)"); axs[1].set_xlim(0, 1)
    fig.tight_layout(); save(fig, "Fig7_PSLUM_dependence")

def fig8():
    cls_col = ["#2166AC", "#92C5DE", "#EDEDED", "#F4A582", "#B2182B"]
    cmap, norm = ListedColormap(cls_col), BoundaryNorm([-1e9, -2.58, -1.96, 1.96, 2.58, 1e9], 5)
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 7.0), layout="constrained")
    for k, (ax, c) in enumerate(zip(axs.ravel(), CITY)):
        d = D[c]; m = masks(d); v = d["AOI"] & m["ok"]; x = np.where(v, d["LST"][-1], 0.0); w = np.ones((5, 5))
        sw = ndimage.convolve(v.astype(float), w, mode="constant"); swx = ndimage.convolve(x, w, mode="constant")
        n = v.sum(); xb = x[v].mean(); s = x[v].std()
        gi = (swx - xb * sw) / (s * np.sqrt(np.maximum(n * sw - sw ** 2, 1e-9) / (n - 1))); gi[~v] = np.nan
        print(f"  {c}: hotspot share (z > 1.96) = {np.nanmean(gi[v] > 1.96):.3f}")
        rs, cs = crop(d); ext = extent(d); tr = Affine(*d["tr90"])
        e2 = [ext[0] + cs.start * tr.a / 1000, ext[0] + cs.stop * tr.a / 1000, ext[3] + rs.stop * tr.e / 1000, ext[3] + rs.start * tr.e / 1000]
        ax.imshow(gi[rs, cs], cmap=cmap, norm=norm, extent=e2, interpolation="nearest")
        inf = m["inf"][rs, cs]
        if inf.any(): ax.contour(inf.astype(float), levels=[0.5], colors="k", linewidths=0.45, extent=e2, origin="upper")
        ax.contour(d["AOI"][rs, cs].astype(float), levels=[0.5], colors="#555555", linewidths=0.8, extent=e2, origin="upper")
        ax.set_title(f"({'abcd'[k]}) {CITY[c]}", loc="left"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True); scalebar(ax, e2, km=5)
    lab = ["Cold spot, 99% (z < −2.58)", "Cold spot, 95%", "Not significant", "Hotspot, 95%", "Hotspot, 99% (z > 2.58)"]
    h = [Patch(fc=cc, ec="#999999", lw=0.3, label=l) for cc, l in zip(cls_col, lab)]
    h += [Line2D([], [], color="k", lw=0.8, label="Informal cells"), Line2D([], [], color="#555555", lw=1, label="City boundary")]
    fig.legend(handles=h, loc="outside lower center", ncol=4, frameon=False)
    save(fig, "Fig8_Gi_hotspots")

for name, fn in [("Fig 1", fig1), ("Fig 6", fig6), ("Fig 7", fig7), ("Fig 8", fig8)]:
    print(name, "...")
    try: fn()
    except Exception as e: print(f"  FAILED {name}: {type(e).__name__}: {e}"); traceback.print_exc()
print("\nDONE -> figures in", OUT)