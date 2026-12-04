# ===== M3 FIGURES: Fig. 1 and Figs. 3-8 (PNG 600 dpi + PDF) =====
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

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig); print("  saved", OUT / f"{name}.png")

def masks(d):
    water = (np.nan_to_num(d["JRC_OCC"]) >= 50) | (np.nan_to_num(d["DW_water"]) >= 0.5)
    ok = ~water & np.isfinite(d["LST"][-1]) & (d["NOBS"][-1] >= MIN_OBS)
    built = np.nan_to_num(d["DW_built"]); P = d["PSLUM"]
    inf = d["AOI"] & ok & (P > P_INF) & (built >= BUILT_INF)
    return dict(ok=ok, inf=inf, water=water)

def extent(d):
    tr = Affine(*d["tr90"]); H, W = d["LST"].shape[1:]
    return [tr.c / 1000, (tr.c + W * tr.a) / 1000, (tr.f + H * tr.e) / 1000, tr.f / 1000]

def crop(d, pad=12):
    r, c = np.where(d["AOI"]); H, W = d["AOI"].shape
    return slice(max(r.min() - pad, 0), min(r.max() + pad, H)), slice(max(c.min() - pad, 0), min(c.max() + pad, W))

def scalebar(ax, ext, km=10):
    w, h = ext[1] - ext[0], ext[3] - ext[2]; x0, y0 = ext[0] + 0.05 * w, ext[2] + 0.06 * h
    ax.plot([x0, x0 + km], [y0, y0], color="k", lw=2, solid_capstyle="butt")
    ax.text(x0 + km / 2, y0 + 0.025 * h, f"{km} km", ha="center", va="bottom", fontsize=7)
    ax.annotate("N", xy=(ext[1] - 0.07 * w, ext[3] - 0.06 * h), xytext=(ext[1] - 0.07 * w, ext[3] - 0.2 * h),
                ha="center", fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color="k", lw=1))

print("loading stacks ..."); D = {c: dict(np.load(RES / f"stack90_{c}.npz", allow_pickle=True)) for c in CITY}

def fig1():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 6.8))
    for k, (ax, c) in enumerate(zip(axs.ravel(), CITY)):
        d = D[c]; m = masks(d); ext = extent(d)
        lst = np.where(m["water"] | ~np.isfinite(d["LST"][-1]), np.nan, d["LST"][-1])
        vmin, vmax = np.nanpercentile(lst, [2, 98])
        im = ax.imshow(lst, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, extent=ext, interpolation="nearest")
        ax.contour(d["AOI"].astype(float), levels=[0.5], colors="k", linewidths=0.9, extent=ext, origin="upper")
        if m["inf"].any(): ax.contour(m["inf"].astype(float), levels=[0.5], colors="#6A00C8", linewidths=0.45, extent=ext, origin="upper")
        cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02); cb.set_label("LST, 2025 warm season (°C)", fontsize=7)
        ax.set_title(f"({'abcd'[k]}) {CITY[c]}", loc="left"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True); scalebar(ax, ext)
    fig.legend(handles=[Line2D([], [], color="k", lw=1, label="City boundary"),
                        Line2D([], [], color="#6A00C8", lw=1, label="Informal cells (P > 0.7, built ≥ 0.3)")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.03, 1, 1]); save(fig, "Fig1_study_area")

def fig3():
    P = pd.read_csv(RES / "T_R4_penalty.csv")
    var = {"main (P>0.7, DW built, L8+L9)": ("Main", "o", "k"), "P>0.6": ("P > 0.6", "^", "#555555"), "P>0.8": ("P > 0.8", "v", "#555555"),
           "no DW built mask": ("No built rule", "s", "#999999"), "Landsat-8 only": ("Landsat 8 only", "D", "#999999"),
           "elevation-matched (25 m bins)": ("Elevation-matched", "x", "#333333")}
    order = ["JNB", "MPM", "GBE", "WDH"]; off = dict(zip(var, [0, 0.22, 0.14, -0.14, -0.22, 0.30]))
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for i, c in enumerate(order):
        y = len(order) - 1 - i
        for v, (lab, mk, col) in var.items():
            r = P[(P.city == c) & (P.variant == v)]
            if r.empty: continue
            r = r.iloc[0]; yy = y + off[v]
            if v.startswith("main"):
                ax.errorbar(r.penalty_C, yy, xerr=[[r.penalty_C - r.CI_low], [r.CI_high - r.penalty_C]], fmt="o", color="k", ms=5, capsize=3, lw=1.2, zorder=3)
            else:
                ax.plot(r.penalty_C, yy, mk, color=col, ms=4, mfc="none" if mk != "x" else col, mew=0.9)
    ax.axvline(0, color="grey", lw=0.8, ls="--"); ax.set_yticks(range(len(order))); ax.set_yticklabels([CITY[c] for c in order[::-1]])
    ax.set_xlabel("Informal − formal median LST, 2025 (°C)")
    ax.legend(handles=[Line2D([], [], marker=mk, color=col, ls="", mfc="none" if mk not in ("o", "x") else col, label=lab) for lab, mk, col in var.values()],
              loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=6.5)
    fig.tight_layout(); save(fig, "Fig3_penalty_2025")

def fig4():
    G = pd.read_csv(RES / "T_F1_gap_by_year.csv")
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for c in CITY:
        t = G[(G.city == c) & (G.series == "L8+L9")]; ax.plot(t.season, t.gap_median_C, "-o", color=COL[c], ms=3.5, lw=1.4)
        t8 = G[(G.city == c) & (G.series == "L8only")]; ax.plot(t8.season, t8.gap_median_C, "--", color=COL[c], lw=0.8, alpha=0.8)
    ax.axhline(0, color="grey", lw=0.8); ax.set_xlabel("Warm season (October–March, labelled by end year)")
    ax.set_ylabel("Informal − formal median LST (°C)"); ax.set_xticks(range(2014, 2026, 2))
    h = [Line2D([], [], color=COL[c], marker="o", ms=3.5, label=CITY[c]) for c in CITY] + [Line2D([], [], color="k", ls="--", lw=0.8, label="Landsat 8 only")]
    ax.legend(handles=h, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout(); save(fig, "Fig4_penalty_by_season")

def fig5():
    S = pd.read_csv(RES / "T_R6_relative_series.csv"); S = S[S.series == "L8+L9"]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
    for k, (ax, c) in enumerate(zip(axs, CITY)):
        t = S[S.city == c]
        ax.plot(t.season, t.rel_informal, "-o", color="#C0392B", ms=2.5, lw=1.2, label="Informal")
        ax.plot(t.season, t.rel_formal, "-o", color="#2471A3", ms=2.5, lw=1.2, label="Formal")
        ax.plot(t.season, t.rel_urban_built, "-", color="#7F8C8D", lw=0.8, label="Urban built-up")
        ax.axhline(0, color="grey", lw=0.6); ax.set_title(f"({'abcd'[k]}) {CITY[c]}", loc="left", fontsize=8); ax.set_xticks([2014, 2018, 2022])
    axs[0].set_ylabel("LST − rural reference (°C)"); axs[0].legend(frameon=False, fontsize=6)
    fig.supxlabel("Warm season", fontsize=8); fig.tight_layout(); save(fig, "Fig5_relative_LST_series")

def fig6():
    import shap
    from sklearn.ensemble import RandomForestRegressor
    SMP = pd.read_csv(RES / "S2_RF_sample.csv")
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=8, random_state=42).fit(SMP[FEAT_R], SMP.LST)
    sub = pd.concat([t.sample(min(250, len(t)), random_state=42) for _, t in SMP.groupby("city")])
    print("  computing SHAP (a few minutes) ...")
    sv = shap.TreeExplainer(rf).shap_values(sub[FEAT_R], check_additivity=False)
    plt.figure(); shap.summary_plot(sv, sub[FEAT_R].rename(columns=NICE), show=False, max_display=13, plot_size=(5.6, 4.4))
    fig = plt.gcf(); fig.axes[0].set_xlabel("SHAP value (°C contribution to predicted LST)"); save(fig, "Fig6_SHAP_summary")

def fig7():
    PD = pd.read_csv(RES / "T_F3_PSLUM_partial_dependence.csv"); MG = pd.read_csv(RES / "T_F3_PSLUM_marginal_bins.csv")
    mid = {"(0.0, 0.1]": 0.05, "(0.1, 0.3]": 0.2, "(0.3, 0.5]": 0.4, "(0.5, 0.7]": 0.6, "(0.7, 0.9]": 0.8, "(0.9, 1.0]": 0.95, "(0.9, 1.0001]": 0.95}
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for c in CITY:
        t = PD[(PD.city == c) & (PD.model == "reduced")]; axs[0].plot(t.PSLUM, t.PD_minus_P0_C, "-", color=COL[c], lw=1.4)
        t2 = PD[(PD.city == c) & (PD.model == "reduced_noELEV")]; axs[0].plot(t2.PSLUM, t2.PD_minus_P0_C, "--", color=COL[c], lw=0.8)
        g = MG[(MG.city == c) & (MG.n >= 30)].copy(); g["x"] = g.PSLUM_bin.map(mid); g = g.dropna(subset=["x"]).sort_values("x")
        if len(g): axs[1].plot(g.x, g.mean_LST_C - g.mean_LST_C.iloc[0], "-o", color=COL[c], ms=3.5, lw=1.4)
    for a in axs: a.axhline(0, color="grey", lw=0.8)
    axs[0].set_title("(a) Model: partial dependence", loc="left", fontsize=8); axs[0].set_xlabel("Informal-settlement probability")
    axs[0].set_ylabel("Change in predicted LST vs P = 0 (°C)")
    axs[0].legend(handles=[Line2D([], [], color=COL[c], label=CITY[c]) for c in CITY] + [Line2D([], [], color="k", ls="--", lw=0.8, label="without elevation/slope")], frameon=False, fontsize=6)
    axs[1].set_title("(b) Observed: mean LST by probability bin", loc="left", fontsize=8); axs[1].set_xlabel("Informal-settlement probability (bin centre)")
    axs[1].set_ylabel("Mean LST minus lowest bin (°C)")
    fig.tight_layout(); save(fig, "Fig7_PSLUM_dependence")

def fig8():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 7.0), layout="constrained")
    for k, (ax, c) in enumerate(zip(axs.ravel(), CITY)):
        d = D[c]; m = masks(d); v = d["AOI"] & m["ok"]; x = np.where(v, d["LST"][-1], 0.0); w = np.ones((5, 5))
        sw = ndimage.convolve(v.astype(float), w, mode="constant"); swx = ndimage.convolve(x, w, mode="constant")
        n = v.sum(); xb = x[v].mean(); s = x[v].std()
        gi = (swx - xb * sw) / (s * np.sqrt(np.maximum(n * sw - sw ** 2, 1e-9) / (n - 1))); gi[~v] = np.nan
        rs, cs = crop(d); ext = extent(d); tr = Affine(*d["tr90"])
        e2 = [ext[0] + cs.start * tr.a / 1000, ext[0] + cs.stop * tr.a / 1000, ext[3] + rs.stop * tr.e / 1000, ext[3] + rs.start * tr.e / 1000]
        im = ax.imshow(gi[rs, cs], cmap="RdBu_r", vmin=-4, vmax=4, extent=e2, interpolation="nearest")
        inf = m["inf"][rs, cs]
        if inf.any(): ax.contour(inf.astype(float), levels=[0.5], colors="k", linewidths=0.4, extent=e2, origin="upper")
        ax.contour(d["AOI"][rs, cs].astype(float), levels=[0.5], colors="#444444", linewidths=0.8, extent=e2, origin="upper")
        ax.set_title(f"({'abcd'[k]}) {CITY[c]}", loc="left"); ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True); scalebar(ax, e2, km=5)
    cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label("Gi* z-score, 2025 LST (hotspot: z > 1.96)")
    fig.legend(handles=[Line2D([], [], color="k", lw=0.8, label="Informal cells"), Line2D([], [], color="#444444", lw=1, label="City boundary")],
               loc="outside lower center", ncol=2, frameon=False)
    save(fig, "Fig8_Gi_hotspots")

for name, fn in [("Fig 1", fig1), ("Fig 3", fig3), ("Fig 4", fig4), ("Fig 5", fig5), ("Fig 6", fig6), ("Fig 7", fig7), ("Fig 8", fig8)]:
    print(name, "...")
    try: fn()
    except Exception as e: print(f"  FAILED {name}: {type(e).__name__}: {e}"); traceback.print_exc()
print("\nDONE -> figures in", OUT)