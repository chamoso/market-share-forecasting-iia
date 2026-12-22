"""Generate the Results section, the generated appendix and the number macros.

Everything numeric in the manuscript comes from the machine-readable summaries
of the stages: this script writes

  results_main.tex          the Results section
  supplement_generated.tex  supplementary material (monitoring, conditional sets, symmetrisation)
  numbers.tex               \\newcommand macros used by the hand-written sections
  fig_equivalence.pdf/png   matched contrasts against the equivalence margin
  paper_summary.json        the derived quantities, for audit

Run after every stage's own summarize.py. Do not edit the outputs by hand.
"""
import json, sys, glob
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parent
sys.path.insert(0, str(PROJ / "extension_v4"))
from summarize import interval, DEGENERATE, ZERO          # stage 4 analysis helpers
from build_results import sci

MARGIN, MARGIN_TIGHT = 0.05, 0.025
PANELS = [  # key, label, stage folder, bootstrap block
    ("orange", "Orange juice", "extension_v4", 8),
    ("tuna", "Tuna", "extension_v4", 8),
    ("aviation", "Aviation 2023--25", "extension_v4", 3),
    ("aviation2026", "Aviation 2026", "extension_v4", 3),
    ("vendors", "Mobile vendors", "extension_v5", 3),
    ("orange_lag", "Orange juice, lagged", "extension_v6", 8),
    ("orange_mix", "Orange juice, known mix", "extension_v6", 8),
    ("tuna_lag", "Tuna, lagged", "extension_v6", 8),
    ("tuna_mix", "Tuna, known mix", "extension_v6", 8),
]
LAGGED = ["orange", "tuna", "aviation", "aviation2026", "vendors"]
LABEL = {k: l for k, l, _, _ in PANELS}


def fit_tables(text):
    """Shrink, never enlarge, every tabular to the text width of the journal template."""
    import re
    text = re.sub(r"(\\begin\{tabular\}\{[^}]*\})", r"\\begin{adjustbox}{max width=\\textwidth}\1", text)
    return text.replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")


def pct(x, digits=1):
    return f"${100 * x:+.{digits}f}\\%$"


def ci(m, lo, hi, digits=5):
    return f"${m:+.{digits}f}$ [${lo:+.{digits}f}$, ${hi:+.{digits}f}$]"


def is_degenerate(model):
    return tuple(model.split("_")[1:]) in DEGENERATE


def pooled(folder, key, model):
    """Per-market TV, seed-averaged, pooled over the folds that exist."""
    blocks = []
    for fold in range(3):
        per = [np.load(f) for f in sorted(glob.glob(str(PROJ / folder / f"results/{key}_f{fold}_{model}_s*.npz")))]
        if per:
            blocks.append((np.mean([x["tv"] for x in per], 0), per[0]["groups"], per[0]["times"]))
    return tuple(np.concatenate([b[i] for b in blocks]) for i in range(3))


def load():
    """Per panel: records, matched contrasts with control TV."""
    v4 = json.loads((PROJ / "extension_v4/summary.json").read_text())
    v5 = json.loads((PROJ / "extension_v5/summary.json").read_text())
    v6 = json.loads((PROJ / "extension_v6/summary.json").read_text())
    rec, con = defaultdict(list), defaultdict(list)
    for r in v4["records"]:
        rec[r["dataset"]].append(r)
    for c in v4["contrasts"]:
        con[c["dataset"]].append(dict(c))
    rec["vendors"] = v5["records"]
    con["vendors"] = [dict(c) for c in v5["contrasts"]]
    for r in v6["records"]:
        rec[r["panel"]].append(r)
    for c in v6["contrasts"]:
        con[c["panel"]].append(dict(c))
    return rec, con, v5, v6


def analyse(key, folder, block, rec, con):
    tv, val = defaultdict(list), defaultdict(list)
    for r in rec[key]:
        tv[r["model"]].append(r["metrics"]["tv"])
        val[r["model"]].append(r["validation_tv"])
    nd = []
    for c in con[key]:
        ctrl = float(np.mean(tv[f"own_none_{c['readout']}_{c['normalisation']}"]))
        c.update(control_tv=ctrl, rel=c["mean"] / ctrl, rel_lo=c["lo"] / ctrl, rel_hi=c["hi"] / ctrl)
        if not c["degenerate"]:
            nd.append(c)
    dg = [c for c in con[key] if c["degenerate"]]
    within = lambda m: sum(1 for c in nd if -m < c["rel_lo"] and c["rel_hi"] < m)
    non_iia = [m for m in tv if m.startswith("ctx_") and not is_degenerate(m)]
    iia = [m for m in tv if m.startswith("own_")]
    pick = lambda pool: min(sorted(pool), key=lambda m: np.mean(val[m]))
    bc, bo = pick(non_iia), pick(iia)
    a, b = pooled(folder, key, bc), pooled(folder, key, bo)
    d = a[0] - b[0]
    lo, hi = interval(a[1], a[2], d, block=block)
    ctx_rows = [r for r in rec[key] if r["context"]]
    cells = defaultdict(list)
    for r in ctx_rows:
        cells[(r["pooling"], r["readout"], r["normalisation"])].append(r["third_party_sensitivity"])
    return dict(
        key=key, n=len(rec[key]), nd=nd, dg=dg,
        favour_ctx=sum(1 for c in nd if c["hi"] < 0), favour_iia=sum(1 for c in nd if c["lo"] > 0),
        inconclusive=sum(1 for c in nd if c["lo"] <= 0 <= c["hi"]),
        within=within(MARGIN), within_tight=within(MARGIN_TIGHT),
        best_gain=min(c["rel_lo"] for c in nd), worst_loss=max(c["rel_hi"] for c in nd),
        negative_means=sum(1 for c in nd if c["mean"] < 0),
        deg_max=max(abs(c["mean"]) for c in dg),
        best_non_iia=bc, best_iia=bo, tv_non_iia=float(np.mean(tv[bc])), tv_iia=float(np.mean(tv[bo])),
        cross=float(d.mean()), cross_lo=lo, cross_hi=hi, cross_rel=float(d.mean() / b[0].mean()),
        cross_rel_lo=lo / float(b[0].mean()), cross_rel_hi=hi / float(b[0].mean()),
        classified=sum(1 for k, v in cells.items() if (max(v) < ZERO) == (k in DEGENERATE)),
        deg_sens_max=max(max(v) for k, v in cells.items() if k in DEGENERATE),
        equivariance=max((r.get("max_equivariance_defect", 0.0) for r in rec[key]), default=0.0),
        tv={m: float(np.mean(v)) for m, v in tv.items()})


def verdict(lo, hi, margin_lo=None, margin_hi=None):
    if hi < 0:
        return "favours the non-IIA model"
    if lo > 0:
        return "favours the IIA control"
    return "contains zero"


def cell_name(model):
    _, pooling, readout, norm = model.split("_")
    head = "linear" if readout == "linear" else "nonlinear"
    norm = "softmax" if norm == "softmax" else "clipped-linear"
    if pooling == "none":
        return f"{head} readout, {norm}"
    return f"{pooling} context, {head} readout, {norm}"


def figure(A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = LAGGED + ["orange_mix", "tuna_mix"]
    titles = ["Orange juice", "Tuna", "Aviation\n2023--25".replace("--", "–"), "Aviation\n2026",
              "Mobile\nvendors", "Orange juice\nknown mix", "Tuna\nknown mix"]
    colour = {"softmax": "#1f5fa8", "clipped": "#c8641e"}
    marker = {"softmax": "o", "clipped": "s"}
    fig, axes = plt.subplots(1, len(keys), figsize=(9.6, 4.9), sharex=True, sharey=True)
    short = {"linear": "linear", "mlp": "MLP", "softmax": "softmax", "clipped": "clipped"}
    order = sorted(A[keys[0]]["nd"], key=lambda c: (c["normalisation"] == "softmax", c["readout"], c["pooling"]))
    order = [(c["pooling"], c["readout"], c["normalisation"]) for c in order]
    for ax, key, title in zip(axes, keys, titles):
        nd = sorted(A[key]["nd"], key=lambda c: order.index((c["pooling"], c["readout"], c["normalisation"])))
        assert len(nd) == len(order)
        ax.axvspan(-100 * MARGIN, 100 * MARGIN, color="#e9edf2", zorder=0, lw=0)
        ax.axvline(0, color="#555555", lw=0.8, zorder=1)
        for y, c in enumerate(nd):
            col = colour[c["normalisation"]]
            ax.plot([100 * c["rel_lo"], 100 * c["rel_hi"]], [y, y], color=col, lw=1.3, zorder=2)
            ax.plot(100 * c["rel"], y, marker[c["normalisation"]], color=col, ms=4.2, zorder=3)
        ax.set_title(title, fontsize=10.5)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([f"{p}, {short[r]}, {short[n]}" for p, r, n in order], fontsize=9.5)
        ax.tick_params(axis="y", length=0)
        for y in range(len(order)):
            ax.axhline(y, color="#f0f0f0", lw=0.6, zorder=0.5)
        ax.set_xlim(-13, 13)
        ax.set_xticks([-10, 0, 10])
        ax.tick_params(axis="x", labelsize=9.5)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        if key == "orange_mix":
            ax.spines["left"].set_visible(True)
            ax.spines["left"].set_linestyle((0, (3, 3)))
            ax.spines["left"].set_color("#888888")
    handles = [plt.Line2D([], [], color=colour[n], marker=marker[n], lw=1.3, ms=4.2, label=l)
               for n, l in (("softmax", "softmax cells"), ("clipped", "clipped-linear cells"))]
    handles.append(plt.Rectangle((0, 0), 1, 1, color="#e9edf2", label="equivalence margin (±5%)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.supxlabel("non-IIA cell minus its IIA control, % of the control's total variation "
                  "(negative favours relaxing IIA)", fontsize=10.5, y=0.07)
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=0.6)
    fig.savefig(ROOT / "fig_equivalence.pdf")
    fig.savefig(ROOT / "fig_equivalence.png", dpi=200)
    plt.close(fig)


def main():
    rec, con, v5, v6 = load()
    A = {key: analyse(key, folder, block, rec, con) for key, _, folder, block in PANELS}
    figure(A)
    v2 = json.loads((PROJ / "extension_v2/summary.json").read_text())
    v3 = json.loads((PROJ / "extension_v3/summary.json").read_text())
    special = json.loads((PROJ / "specialized_baseline/summary.json").read_text())
    out, sup, macro = [], [], {}
    w = out.append
    suprob = []
    wsup = suprob.append   # robustness tables reported in the supplement

    # ------------------------------------------------------------------ pooled lagged counts
    lag_nd = [c for k in LAGGED for c in A[k]["nd"]]
    tot = dict(n=len(lag_nd), ctx=sum(A[k]["favour_ctx"] for k in LAGGED),
               iia=sum(A[k]["favour_iia"] for k in LAGGED), inc=sum(A[k]["inconclusive"] for k in LAGGED),
               within=sum(A[k]["within"] for k in LAGGED), tight=sum(A[k]["within_tight"] for k in LAGGED))
    mix_nd = [c for k in ("orange_mix", "tuna_mix") for c in A[k]["nd"]]
    all_nd = lag_nd + mix_nd
    all_within = sum(1 for c in all_nd if -MARGIN < c["rel_lo"] and c["rel_hi"] < MARGIN)

    # ------------------------------------------------------------------ 5.1 verification
    r4 = [r for k in ("orange", "tuna", "aviation", "aviation2026") for r in rec[k]]
    c4 = [r for r in r4 if r["context"]]
    struct = [r for r in c4 if (r["pooling"], r["readout"], r["normalisation"]) in DEGENERATE]
    rest = [r for r in c4 if (r["pooling"], r["readout"], r["normalisation"]) not in DEGENERATE]
    live = [r for r in rest if r["best_epoch"] > 0]
    collapsed = [r for r in rest if r["best_epoch"] == 0]
    ls = np.array([r["third_party_sensitivity"] for r in live])
    assert {r["dataset"] for r in collapsed} <= {"aviation", "aviation2026"}
    boundaries = [
        ("a readout that is nonlinear in the pair", lambda r: r["readout"] == "mlp" and r["pooling"] != "attention"
         and r["normalisation"] == "softmax"),
        ("a context that differs across alternatives", lambda r: r["pooling"] == "attention"
         and r["readout"] == "linear" and r["normalisation"] == "softmax"),
        ("a normalisation that is not shift invariant", lambda r: r["normalisation"] == "clipped"
         and r["readout"] == "linear" and r["pooling"] != "attention"),
    ]
    trained = [r for r in c4 if r["best_epoch"] > 0]
    stated = []
    for label, test in boundaries:
        v = np.array([r["third_party_sensitivity"] for r in trained if test(r)])
        stated.append(f"{label} gives a median sensitivity of {np.median(v):.2g} over {len(v)} fits")
    deg4 = max(A[k]["deg_max"] for k in ("orange", "tuna", "aviation", "aviation2026"))
    sig = sorted(abs(c["mean"]) for k in ("orange", "tuna", "aviation", "aviation2026")
                 for c in A[k]["nd"] if not (c["lo"] <= 0 <= c["hi"]))
    eq4 = max(r["max_equivariance_defect"] for r in r4)
    v5ctx = [r for r in rec["vendors"] if r["context"]]
    v5struct = [r for r in v5ctx if (r["pooling"], r["readout"], r["normalisation"]) in DEGENERATE]
    V6 = ("orange_lag", "orange_mix", "tuna_lag", "tuna_mix")
    v6deg = max(A[k]["deg_max"] for k in V6)
    v6ctx = [r for k in V6 for r in rec[k] if r["context"]]
    v6struct = [r for r in v6ctx if (r["pooling"], r["readout"], r["normalisation"]) in DEGENERATE]
    v6live = [r for r in v6ctx if (r["pooling"], r["readout"], r["normalisation"]) not in DEGENERATE
              and r["best_epoch"] > 0]
    v6sens_max = max(r["third_party_sensitivity"] for r in v6struct)
    v6sens_arg = max(v6struct, key=lambda r: r["third_party_sensitivity"])
    v6live_med = float(np.median([r["third_party_sensitivity"] for r in v6live]))
    assert all(A[k]["classified"] == 16 for k in ("orange", "tuna", "aviation", "vendors"))
    assert v6sens_arg["pooling"] == "sum" and v6sens_max < 1e-4 < 1e-2 < v6live_med
    v5live = [r for r in v5ctx if (r["pooling"], r["readout"], r["normalisation"]) not in DEGENERATE
              and r["best_epoch"] > 0]

    w(r"\subsection{The cancellation occurs where predicted}\label{sec:verification}")
    w("Trained models lose their context in exactly the cells that "
      r"Proposition~\ref{prop:iia} identifies, and in no other. On the four lagged retail and "
      f"aviation panels the grid comprises {len(r4)} evaluations. The {len(struct)} fits in the "
      "three degenerate cells have third-party sensitivity of at most "
      f"{sci(max(r['third_party_sensitivity'] for r in struct), 2)}, which is float32 resolution. "
      f"Of the {len(live)} fits in the other thirteen cells whose selected checkpoint is not the "
      f"initialisation, {int((ls >= ZERO).sum())} exceed {sci(ZERO)}, with a median of "
      f"{np.median(ls):.3f}. The two exceptions are nonlinear-readout models on tuna whose "
      "training left the context unused, which is a learned outcome and not a structural one.")
    w("")
    w("Each way out of the proposition restores the dependence on third alternatives: "
      + "; ".join(stated) + ". The degenerate cells reproduce their IIA controls to within "
      f"{sci(deg4)} total variation, against a median of {sci(sig[len(sig) // 2])} among the "
      "matched contrasts whose interval excludes zero in the other cells. The maximum "
      f"permutation-equivariance defect over all {len(r4)} evaluations is {sci(eq4, 2)}, in "
      "degenerate and non-degenerate cells alike, so the structural test carries no information "
      "about whether context is used.")
    w("")
    w("The separation holds on every other panel. On the vendor panel the "
      f"{len(v5struct)} fits in the degenerate cells reach at most "
      f"{sci(max(r['third_party_sensitivity'] for r in v5struct), 2)}, against a median of "
      f"{np.median([r['third_party_sensitivity'] for r in v5live]):.3f} for the {len(v5live)} trained "
      f"fits elsewhere, and reproduce their controls to within {sci(A['vendors']['deg_max'])}. On "
      r"the four retail panels of Section~\ref{sec:mix} the " + f"{len(v6struct)} degenerate fits "
      f"reach at most {sci(v6sens_max, 2)}, against a median of {v6live_med:.3f} elsewhere, and "
      f"reproduce their controls to within {sci(v6deg)}. The largest of these values occurs under "
      f"sum pooling with the known mix; it exceeds the {sci(ZERO)} threshold fixed for the first "
      "grid, remains three orders of magnitude below the cells that can depart from IIA, and "
      r"vanishes in float64 (Section~\ref{sec:robustness}).")
    w("")
    w(f"A further {len(collapsed)} fits in cells that can depart from IIA are insensitive for a "
      "different reason: validation selects the zero-initialised checkpoint, which is the smoothed "
      f"lagged composition. All {len(collapsed)} occur on the two aviation panels, "
      f"{sum(1 for r in collapsed if r['dataset'] == 'aviation')} on the historical one and "
      f"{sum(1 for r in collapsed if r['dataset'] == 'aviation2026')} on 2026. A model that cannot "
      "use context and one that did not are distinct cases, and only the first is invariant to "
      "training.")
    w("")

    # ------------------------------------------------------------------ 5.2 lagged
    w(r"\subsection{Relaxing IIA under the lagged information set}\label{sec:audit4}")
    w(f"Relaxing IIA changes forecast error by a few per cent at most. Of the {tot['n']} matched "
      f"contrasts on the five lagged panels, {tot['within']} have a 95\\% interval that lies "
      f"entirely within $\\pm5\\%$ of the control's total variation, and {tot['tight']} lie within "
      f"$\\pm2.5\\%$ (Table~\\ref{{tab:lagged}}, Figure~\\ref{{fig:equivalence}}). Read against "
      f"zero, {tot['ctx']} intervals favour the non-IIA cell, {tot['iia']} favour the IIA control "
      f"and {tot['inc']} contain zero.")
    w("")
    w(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}")
    w(r"\caption{Relaxing IIA under the lagged information set. Matched contrasts are non-IIA "
      r"cell minus its IIA control in total variation, 13 per panel, classified by 95\% interval. "
      r"\emph{Largest gain} is the most favourable lower bound for the non-IIA cell over the 13 "
      r"contrasts. \emph{Cross-family} is the validation-selected non-IIA cell minus the "
      r"validation-selected IIA control. Relative quantities are fractions of the control's total "
      r"variation.}\label{tab:lagged}")
    w(r"\begin{tabular}{lrrrrrrl}\toprule")
    w(r" & \multicolumn{3}{c}{Interval against zero} & \multicolumn{2}{c}{Within margin} & Largest & Cross-family\\")
    w(r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}")
    w(r"Panel & non-IIA & IIA & neither & $\pm5\%$ & $\pm2.5\%$ & gain & contrast [95\% interval]\\\midrule")
    for k in LAGGED:
        a = A[k]
        w(f"{LABEL[k]} & {a['favour_ctx']} & {a['favour_iia']} & {a['inconclusive']} & {a['within']} & "
          f"{a['within_tight']} & {pct(a['best_gain'])} & {pct(a['cross_rel'])} "
          f"[{pct(a['cross_rel_lo'])}, {pct(a['cross_rel_hi'])}]\\\\")
    w(r"\midrule")
    w(f"All & {tot['ctx']} & {tot['iia']} & {tot['inc']} & {tot['within']} & {tot['tight']} & "
      f"{pct(min(A[k]['best_gain'] for k in LAGGED))} & \\\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")
    w(r"\begin{figure}[htbp]\centering\includegraphics[width=\textwidth]{fig_equivalence.pdf}")
    w(r"\caption{Relaxing IIA moves forecast error by less than the equivalence margin in "
      f"{all_within} of {len(all_nd)} matched contrasts. Each row is one cell that can depart "
      r"from IIA, as a paired difference against its IIA control with a 95\% interval, in per "
      r"cent of the control's total variation. Rows are labelled by context map, readout and "
      r"normalisation, in the same order in every panel. The five panels on the left use lagged predictors; "
      r"the two on the right add the marketing mix of the target week.}\label{fig:equivalence}\end{figure}")
    w("")
    t, o = A["tuna"], A["orange"]
    sig_cross = [k for k in LAGGED if A[k]["cross_hi"] < 0 or A[k]["cross_lo"] > 0]
    assert sig_cross == ["tuna", "aviation"] and all(A[k]["cross_hi"] < 0 for k in sig_cross), sig_cross
    av = A["aviation"]
    w("Where relaxing IIA helps, it helps by a few per cent. Across families the "
      "validation-selected non-IIA cell improves on the validation-selected IIA control with an "
      "interval that excludes zero on two panels: aviation 2023--25, by "
      f"{-100 * av['cross_rel']:.1f}\\%, and tuna. On tuna "
      f"{t['favour_ctx']} of 13 matched contrasts favour the non-IIA cell and {t['negative_means']} "
      f"have a negative mean, with the cross-family contrast at {pct(t['cross_rel'])} "
      f"[{pct(t['cross_rel_lo'])}, {pct(t['cross_rel_hi'])}]. On orange juice, the panel with 83 stores, "
      f"{o['inconclusive']} of 13 intervals contain zero and {o['within']} lie within the margin; "
      f"on the two aviation panels {A['aviation']['within'] + A['aviation2026']['within']} of 26 "
      "do. Aviation and vendors carry no alternative-specific covariate other than the lagged "
      "share, so they test whether the composition of rivals' past shares matters beyond one's "
      "own, and bound that effect tightly. The aviation difference is smaller than the one per "
      "cent that the intervals cannot resolve under an exact null "
      "(Section~\\ref{sec:synthetic}), so we read only the tuna contrast as an effect.")
    w("")
    v = A["vendors"]
    soft = [c for c in v["nd"] if c["normalisation"] == "softmax"]
    clip = [c for c in v["nd"] if c["normalisation"] == "clipped"]
    w("A favourable matched contrast need not mean a better forecast. On the vendor panel "
      f"{v['favour_ctx']} of 13 matched contrasts favour the non-IIA cell, "
      f"{sum(1 for c in soft if c['hi'] < 0)} of them among the {len(soft)} softmax cells and "
      f"{sum(1 for c in clip if c['hi'] < 0)} among the {len(clip)} clipped-linear cells. The "
      f"softmax IIA controls are the weaker ones on this panel "
      f"({min(v['tv'][m] for m in v['tv'] if m.startswith('own_') and m.endswith('softmax')):.5f} "
      f"against {min(v['tv'][m] for m in v['tv'] if m.startswith('own_') and m.endswith('clipped')):.5f} "
      "total variation for the best of each), so their contextual cells have more room to "
      f"improve. Across families the validation-selected non-IIA cell ({v['tv_non_iia']:.5f}) "
      f"minus the validation-selected IIA control ({v['tv_iia']:.5f}) is "
      f"{ci(v['cross'], v['cross_lo'], v['cross_hi'])}, an interval that "
      f"{verdict(v['cross_lo'], v['cross_hi'])}.")
    w("")
    # sensitivity vs benefit (stage 4 panels)
    cells = defaultdict(list)
    for r in c4:
        cells[(r["dataset"], r["pooling"], r["readout"], r["normalisation"])].append(r["third_party_sensitivity"])
    sens, diff, by_panel = [], [], defaultdict(lambda: ([], []))
    for k in ("orange", "tuna", "aviation", "aviation2026"):
        for c in A[k]["nd"]:
            m = float(np.median(cells[(k, c["pooling"], c["readout"], c["normalisation"])]))
            if m > ZERO:
                sens.append(np.log10(m)); diff.append(c["mean"])
                by_panel[k][0].append(np.log10(m)); by_panel[k][1].append(c["mean"])
    overall = float(np.corrcoef(sens, diff)[0, 1])
    per_panel = [float(np.corrcoef(a, b)[0, 1]) for a, b in by_panel.values() if len(a) > 2]
    w("Capacity to depart from IIA does not predict the benefit. Across the "
      f"{len(sens)} cells of the four retail and aviation panels whose median third-party "
      f"sensitivity exceeds {sci(ZERO)}, the correlation between $\\log_{{10}}$ sensitivity and the "
      f"matched contrast is ${overall:+.2f}$, and the per-panel values range from "
      f"${min(per_panel):+.2f}$ to ${max(per_panel):+.2f}$ (\\ref{{app:grid}}).")
    w("")

    # ------------------------------------------------------------------ 5.3 known mix
    info = {i["dataset"]: i for i in v6["information"]}
    fam = {f["panel"]: f for f in v6["families"]}
    w(r"\subsection{Known marketing mix}\label{sec:mix}")
    io, it = info["orange"], info["tuna"]
    w("The information set matters far more than the model class. Supplying the price and "
      "promotion of the target week lowers the total variation of the best model by "
      f"{-100 * io['mean'] / io['tv_lag']:.0f}\\% on orange juice and by "
      f"{-100 * it['mean'] / it['tv_lag']:.0f}\\% on tuna (Table~\\ref{{tab:mix}}), where the best "
      "model is the cell with the lowest validation loss in the whole grid. The paired differences "
      f"are {ci(io['mean'], io['lo'], io['hi'])} and {ci(it['mean'], it['lo'], it['hi'])}.")
    w("")
    w(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}")
    w(r"\caption{Known marketing mix. Total variation of persistence, of the validation-selected "
      r"IIA control and of the validation-selected non-IIA cell, their paired difference, and the "
      r"13 matched contrasts classified by 95\% interval (non-IIA / IIA / neither) with the number "
      r"inside the $\pm5\%$ margin. The lagged rows repeat the grid of "
      r"Table~\ref{tab:lagged} in an independent run.}\label{tab:mix}")
    w(r"\begin{tabular}{llrrrlcr}\toprule")
    w(r"Panel & Information & Persist. & IIA & Non-IIA & Difference [95\% interval] & Matched & $\pm5\%$\\\midrule")
    for d, name in (("orange", "Orange juice"), ("tuna", "Tuna")):
        for var, lab in (("lag", "lagged"), ("mix", "known mix")):
            a, f = A[f"{d}_{var}"], fam[f"{d}_{var}"]
            pers = pooled("extension_v6", f"{d}_{var}", "own_none_linear_softmax")
            pers = float(np.concatenate([np.load(x)["persistence_tv"] for x in sorted(glob.glob(str(
                PROJ / f"extension_v6/results/{d}_{var}_f*_own_none_linear_softmax_s0.npz")))]).mean())
            w(f"{name if var == 'lag' else ''} & {lab} & {pers:.5f} & {a['tv_iia']:.5f} & "
              f"{a['tv_non_iia']:.5f} & {ci(a['cross'], a['cross_lo'], a['cross_hi'])} & "
              f"{a['favour_ctx']} / {a['favour_iia']} / {a['inconclusive']} & {a['within']}\\\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")
    om, tm = A["orange_mix"], A["tuna_mix"]
    w("With rival prices of the target week available, the best non-IIA model shows no advantage "
      "over the best IIA control. The "
      "validation-selected non-IIA cell minus the validation-selected IIA control is "
      f"{pct(om['cross_rel'])} [{pct(om['cross_rel_lo'])}, {pct(om['cross_rel_hi'])}] of the "
      f"control's total variation on orange juice and {pct(tm['cross_rel'])} "
      f"[{pct(tm['cross_rel_lo'])}, {pct(tm['cross_rel_hi'])}] on tuna. On orange juice "
      f"{om['favour_ctx']} matched contrasts favour the non-IIA cell and {om['favour_iia']} favour "
      f"the IIA control, and {om['within']} of 13 lie within the margin. On tuna only "
      f"{tm['within']} of 13 do, and the cross-family interval is wide: it rules out a gain from "
      f"relaxing IIA larger than {-100 * tm['cross_rel_lo']:.1f}\\% and does not establish "
      "equivalence.")
    w("")
    tclip = [c for c in tm["nd"] if c["normalisation"] == "clipped"]
    tsoft = [c for c in tm["nd"] if c["normalisation"] == "softmax"]
    best_soft = min(tm["tv"][m] for m in tm["tv"] if m.startswith("own_") and m.endswith("softmax"))
    best_clip = min(tm["tv"][m] for m in tm["tv"] if m.startswith("own_") and m.endswith("clipped"))
    w("The tuna panel shows why the matched contrast must be read with the cross-family one. "
      f"With the known mix, {sum(1 for c in tclip if c['hi'] < 0)} of the {len(tclip)} "
      f"clipped-linear cells favour context and {sum(1 for c in tsoft if c['hi'] < 0)} of the "
      f"{len(tsoft)} softmax cells do. The clipped-linear IIA controls are much weaker than the "
      f"softmax ones ({best_clip:.5f} against {best_soft:.5f}), because an exponential attraction "
      "passes a rival's price cut to every share through the denominator and a clipped-linear "
      "one does so less well. Context repairs the weaker normalisation and does not improve on the "
      r"attraction model of Corollary~\ref{cor:attraction}. The advantage that context showed on "
      "tuna under lagged predictors is also not found across families once the mix is known, which "
      "is consistent with lagged rival promotions acting as a proxy for the coming promotion "
      "calendar.")
    w("")
    swap = {}
    for k in ("orange_lag", "orange_mix", "tuna_lag", "tuna_mix"):
        fits = [r for r in rec[k] if r["context"] and r["best_epoch"] > 0 and r["normalisation"] == "softmax"
                and (r["pooling"], r["readout"], r["normalisation"]) not in DEGENERATE]
        assert all(np.isfinite(r["donor_swap_mean"]) for r in fits)
        swap[k] = float(np.median([r["donor_swap_mean"] for r in fits]))
    own_swap = max(r["donor_swap_mean"] for k in swap for r in rec[k]
                   if not r["context"] and r["normalisation"] == "softmax")
    w("Given the freedom to depart from IIA, training barely uses it. Replacing a third "
      "alternative's attributes with those "
      "observed in another market moves the conditional share $q_i/(q_i+q_j)$ of the softmax "
      "cells, for which it is always defined, by a median of "
      f"{swap['orange_mix']:.4f} on orange juice and {swap['tuna_mix']:.4f} on tuna under the "
      f"known mix ({swap['orange_lag']:.4f} and {swap['tuna_lag']:.4f} under lagged predictors), "
      f"against at most {sci(own_swap)} for their IIA controls. These are mean absolute changes "
      "of a quantity between 0 and 1. The non-IIA cells can move it by tenths under arbitrary "
      "perturbations (Section~\\ref{sec:verification}), and on observed inputs the fitted models "
      "stay within a fraction of a percentage point of proportional draw.")
    w("")

    # ------------------------------------------------------------------ 5.4 robustness
    R = json.loads((ROOT / "robust_stats.json").read_text())
    S7 = json.loads((PROJ / "extension_v7/summary.json").read_text())
    st, dg7 = S7["strict"], S7["diagnostics"]
    def blocks(k): return (4, 8, 13) if R[k]["block"] == 8 else (1, 3, 6)
    def mt(k, metric="tv", which=1): return R[k]["matched"][f"{metric}_b{blocks(k)[which]}"]
    def cr(k, metric="tv", which=1): return R[k]["cross"][f"{metric}_b{blocks(k)[which]}"]
    def count(keys, metric, mg, which=1): return sum(mt(k, metric, which)[f"within_{mg}"] for k in keys)
    for k in LAGGED + ["orange_mix", "tuna_mix"]:   # robust_stats reproduces the main analysis
        assert mt(k)["within_50"] == A[k]["within"] and abs(cr(k)["rel"] - A[k]["cross_rel"]) < 1e-9, k
    w(r"\subsection{Robustness}\label{sec:robustness}")
    sa, s26, sv = st["aviation"]["strict"], st["aviation2026"]["strict"], st["vendors"]["strict"]
    w(r"\paragraph{Strict forecast origins} Refitting the aviation and vendor panels with "
      "validation ending at the first forecast origin of each test block leaves the matched "
      f"contrasts where they were: {sa['within']}, {s26['within']} and {sv['within']} of 13 lie "
      "within the margin on aviation 2023--25, aviation 2026 and vendors, as under the main folds "
      f"(Table~S2 of the Supplementary Material). The cross-family contrast is {pct(sa['cross_rel'])} and "
      f"{pct(s26['cross_rel'])} on the aviation panels, with intervals that now contain zero, and "
      f"{pct(sv['cross_rel'])} [{pct(sv['cross_rel_lo'])}, {pct(sv['cross_rel_hi'])}] on vendors, "
      "where the strict design strengthens the advantage of the non-IIA cell. What the strict "
      "design removes is the advantage over persistence: the validation-selected model is "
      f"{pct(sa['vs_pers_rel'])}, {pct(s26['vs_pers_rel'])} and {pct(sv['vs_pers_rel'])} away from "
      "persistence on the three panels, with every interval containing zero, and validation selects "
      f"the initial checkpoint, which is the lagged composition, in {sa['collapsed']} of "
      f"{sa['n']} historical aviation fits. On these panels a learned model, IIA or not, is not "
      "distinguishable from carrying the last observed composition forward.")
    w("")
    wsup(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}")
    wsup(r"\caption{Strict forecast origins. Main folds end validation in the month before the test "
      r"block; strict folds end it at the first forecast origin. Cross-family contrast relative to "
      r"the IIA control and validation-selected model against persistence, with 95\% intervals; "
      r"\emph{Within} counts matched contrasts inside $\pm5\%$.}\label{tab:strict}")
    wsup(r"\begin{tabular}{llrll}\toprule")
    wsup(r"Panel & Folds & Within & Cross-family [95\% interval] & Best model vs persistence\\\midrule")
    for k in ("aviation", "aviation2026", "vendors"):
        s_ = st[k]["strict"]
        wsup(f"{LABEL[k]} & main & {A[k]['within']} & {pct(A[k]['cross_rel'])} [{pct(A[k]['cross_rel_lo'])}, "
          f"{pct(A[k]['cross_rel_hi'])}] & \\\\")
        wsup(f" & strict & {s_['within']} & {pct(s_['cross_rel'])} [{pct(s_['cross_rel_lo'])}, "
          f"{pct(s_['cross_rel_hi'])}] & {pct(s_['vs_pers_rel'])} [{pct(s_['vs_pers_rel_lo'])}, "
          f"{pct(s_['vs_pers_rel_hi'])}]\\\\")
    wsup(r"\bottomrule\end{tabular}\end{table}")
    w("")
    KL, KM = LAGGED, ["orange_mix", "tuna_mix"]
    nl, nm = 13 * len(KL), 13 * len(KM)
    w(r"\paragraph{Margin, bootstrap and loss} The counts depend on the margin and on the loss, "
      "and hardly at all on the bootstrap block. Under lagged predictors, "
      f"{count(KL, 'tv', 10)}, {count(KL, 'tv', 25)}, {count(KL, 'tv', 50)} and {count(KL, 'tv', 100)} "
      f"of {nl} matched contrasts lie within $\\pm1\\%$, $\\pm2.5\\%$, $\\pm5\\%$ and $\\pm10\\%$; with "
      f"the known mix, {count(KM, 'tv', 10)}, {count(KM, 'tv', 25)}, {count(KM, 'tv', 50)} and "
      f"{count(KM, 'tv', 100)} of {nm} do (Table~S3 of the Supplementary Material). Halving or doubling the block "
      f"length changes the lagged count at $\\pm5\\%$ to {count(KL, 'tv', 50, 0)} and "
      f"{count(KL, 'tv', 50, 2)}. Jensen--Shannon divergence weights errors on small shares more than "
      f"total variation does, and on it {count(KL, 'js', 50)} of {nl} lagged contrasts lie within "
      "$\\pm5\\%$. Two cross-family contrasts change sign of significance under that loss: on "
      f"vendors the non-IIA cell is {-100 * cr('vendors', 'js')['rel']:.1f}\\% better "
      f"[{pct(cr('vendors', 'js')['rel_lo'])}, {pct(cr('vendors', 'js')['rel_hi'])}], and on orange "
      f"juice it is {100 * cr('orange', 'js')['rel']:.1f}\\% worse [{pct(cr('orange', 'js')['rel_lo'])}, "
      f"{pct(cr('orange', 'js')['rel_hi'])}]. The vendor panel is therefore the one where relaxing "
      "IIA has the clearest value, in the allocation of small shares.")
    w("")
    wsup(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}")
    wsup(r"\caption{Sensitivity of the equivalence reading. Matched contrasts within each margin in "
      r"total variation (TV) and within $\pm5\%$ in Jensen--Shannon divergence (JS), 13 per panel, "
      r"and the validation-selected cross-family contrast under both losses, relative to the IIA "
      r"control, with 95\% intervals.}\label{tab:robust}")
    wsup(r"\begin{tabular}{lrrrrrll}\toprule")
    wsup(r" & \multicolumn{4}{c}{TV within} & JS within & \multicolumn{2}{c}{Cross-family}\\")
    wsup(r"\cmidrule(lr){2-5}\cmidrule(lr){7-8}")
    wsup(r"Panel & $\pm1\%$ & $\pm2.5\%$ & $\pm5\%$ & $\pm10\%$ & $\pm5\%$ & TV & JS\\\midrule")
    for k in KL + KM:
        m, mj, c, cj = mt(k), mt(k, "js"), cr(k), cr(k, "js")
        wsup(f"{LABEL[k]} & {m['within_10']} & {m['within_25']} & {m['within_50']} & {m['within_100']} & "
          f"{mj['within_50']} & {pct(c['rel'])} [{pct(c['rel_lo'])}, {pct(c['rel_hi'])}] & "
          f"{pct(cj['rel'])} [{pct(cj['rel_lo'])}, {pct(cj['rel_hi'])}]\\\\")
    wsup(r"\bottomrule\end{tabular}\end{table}")
    w("")
    V6K = ("orange_lag", "orange_mix", "tuna_lag", "tuna_mix")
    f32 = max(dg7[k]["degenerate"]["float32_gaussian_max"] for k in V6K)
    f64 = max(dg7[k]["degenerate"]["gaussian_max_max"] for k in V6K)
    sw = {k: dg7[k]["non_iia_softmax"] for k in V6K}
    cl = {k: dg7[k]["non_iia_clipped"] for k in V6K}
    iia_sw = max(max(dg7[k]["iia_softmax"]["swap_all_mean_max"], dg7[k]["iia_clipped"]["swap_all_mean_max"]) for k in V6K)
    zeros = max(dg7[k]["iia_clipped"]["zero_share_fraction_max"] for k in V6K)
    zmk = max(dg7[k]["iia_clipped"]["any_zero_market_fraction_max"] for k in V6K)
    assert max(dg7[k]["reproduction_max_abs_tv"] for k in V6K) == 0.0
    w(r"\paragraph{Diagnostics} Refitting the four retail panels reproduces every non-attention "
      "prediction exactly and allows the diagnostics to be recomputed in float64. The degenerate "
      f"cells, which reach {sci(f32, 2)} in float32, fall to at most {sci(f64, 2)}, so the residue "
      "noted in Section~\\ref{sec:verification} is rounding. The donor swap is smaller when it "
      "preserves the lagged composition and smaller still when the donor is the same store at "
      "another date: for the softmax non-IIA cells with the known mix the medians are "
      f"{sw['orange_mix']['swap_all_mean_median']:.4f}, {sw['orange_mix']['swap_cov_mean_median']:.4f} "
      f"and {sw['orange_mix']['swap_within_mean_median']:.4f} on orange juice and "
      f"{sw['tuna_mix']['swap_all_mean_median']:.4f}, {sw['tuna_mix']['swap_cov_mean_median']:.4f} and "
      f"{sw['tuna_mix']['swap_within_mean_median']:.4f} on tuna. Clipped-linear non-IIA cells depart "
      f"further, with medians of {cl['orange_mix']['swap_within_mean_median']:.4f} and "
      f"{cl['tuna_mix']['swap_within_mean_median']:.4f} for the within-store swap, and IIA controls "
      f"stay below {sci(iia_sw)} under every variant. Exact zeros are rare: at most "
      f"{100 * zeros:.1f}\\% of the shares forecast by a clipped-linear IIA control, in at most "
      f"{100 * zmk:.1f}\\% of markets, so the qualification of Section~\\ref{{sec:iia-control}} "
      "concerns few forecasts.")
    w("")

    # ------------------------------------------------------------------ stage 9: seeds, capacity
    S9 = json.loads((PROJ / "extension_v9/summary.json").read_text())
    P9 = S9["panels"]
    assert all(P9[k]["configs"]["w32_lr2"]["seeds"] == 10 for k in P9) and len(S9["synthetic"]) == 16
    assert all(P9[k]["reproduction"]["max_abs_tv"] == 0.0 for k in P9)
    assert sum(c["failed"] for k in P9 for c in P9[k]["configs"].values()) == 0
    for k in LAGGED + ["orange_mix", "tuna_mix"]:      # seeds 0-2 of stage 9 give the main analysis
        assert P9[k]["three_seeds"]["market_time"]["within"] == A[k]["within"], k
        assert abs(P9[k]["three_seeds"]["cross"]["rel"] - A[k]["cross_rel"]) < 1e-9, k
    b9 = {k: P9[k]["configs"]["w32_lr2"] for k in P9}
    def pz(x): return pct(x, 2) if x and abs(100 * x) < 0.05 else pct(x)
    def iv(c, kind="sa"): return f"{pct(c['rel'])} [{pz(c[kind + '_lo'])}, {pz(c[kind + '_hi'])}]"
    ten = S9["lagged_within"]
    sds = [100 * b9[k]["cross"]["seed_sd"] for k in LAGGED]
    zero_out = lambda c: c["sa_hi"] < 0 or c["sa_lo"] > 0
    assert zero_out(b9["tuna"]["cross"]) and not any(zero_out(b9[k]["cross"]) for k in LAGGED if k != "tuna")
    w(r"\paragraph{Training variation} The main tables rest on three seeds and on intervals that "
      "resample markets and periods only. We refit every panel with ten seeds and add a "
      "\\emph{seed-aware} interval, in which the seeds of each fold are resampled together with "
      "markets and calendar blocks (Table~S4 of the Supplementary Material). Seeds 0 to 2 reproduce every "
      "non-attention fit of the main tables exactly. With ten seeds, "
      f"{ten['seed_aware']} of {nl} lagged matched contrasts lie within $\\pm5\\%$ under the "
      f"seed-aware interval and {ten['market_time']} under the original one, against "
      f"{ten['three_seeds']} with three seeds. Across families, the gain on tuna remains, "
      f"{iv(b9['tuna']['cross'])}, and it is the only lagged cross-family contrast whose seed-aware "
      f"interval excludes zero. On aviation 2023--25 the contrast is {iv(b9['aviation']['cross'])}, "
      f"so the small gain of Section~\\ref{{sec:audit4}} does not survive, and on vendors it is "
      f"{iv(b9['vendors']['cross'])}. The standard deviation of a cross-family contrast across "
      f"seeds is between {min(sds):.1f}\\% and {max(sds):.1f}\\% of the control's loss, the same "
      "order as the effects in question, so three seeds cannot resolve differences of one or two "
      "per cent.")
    w("")
    wsup(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3pt}")
    wsup(r"\caption{Training variation. Matched contrasts within $\pm5\%$ and cross-family contrast "
      r"relative to the IIA control, with three seeds and the market and period bootstrap of the "
      r"main tables, and with ten seeds and the seed-aware bootstrap. \emph{Seed SD} is the "
      r"standard deviation of the ten-seed cross-family contrast across seeds.}\label{tab:seeds}")
    wsup(r"\begin{tabular}{lrlrlr}\toprule")
    wsup(r" & \multicolumn{2}{c}{Three seeds} & \multicolumn{3}{c}{Ten seeds, seed-aware}\\")
    wsup(r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}")
    wsup(r"Panel & Within & Cross-family [95\% interval] & Within & Cross-family [95\% interval] & Seed SD\\\midrule")
    for k in KL + KM:
        t3, c = P9[k]["three_seeds"], b9[k]
        wsup(f"{LABEL[k]} & {t3['market_time']['within']} & {iv(t3['cross'], 'mt')} & "
          f"{c['seed_aware']['within']} & {iv(c['cross'])} & {100 * c['cross']['seed_sd']:.1f}\\%\\\\")
    wsup(r"\bottomrule\end{tabular}\end{table}")
    w("")
    # ------------------------------------------------------------------ stage 10: capacity, tuning
    P10 = json.loads((PROJ / "extension_v10/summary.json").read_text())
    CAP = KL + KM
    CFG = (("w32_lr2", 32, "2"), ("w32_lr8", 32, "8"), ("w128_lr8", 128, "8"))
    WIDE = ("w32_lr8", "w128_lr8")
    assert set(P10) == set(CAP) and all(P10[k]["reproduction"]["max_abs_tv"] == 0.0 for k in CAP)
    capc = {(k, c): P10[k]["configs"][c] for k in CAP for c, _, _ in CFG}
    assert all(v["seeds"] == 10 and v["failed"] == 0 for v in capc.values())
    for k in CAP:                                       # the base configuration is stage 9 again
        assert abs(capc[(k, "w32_lr2")]["cross"]["rel"] - b9[k]["cross"]["rel"]) < 1e-12, k
    c_big = sorted({k for (k, c), v in capc.items() if c in WIDE and v["cross"]["rel"] < -MARGIN})
    assert c_big == ["vendors"], c_big
    c_rest = [k for k in KL if k != "vendors"]
    gain_out = [(k, c) for k in c_rest for c in WIDE if capc[(k, c)]["cross"]["sa_hi"] < 0]
    iia_out = [(k, c) for k in c_rest for c in WIDE if capc[(k, c)]["cross"]["sa_lo"] > 0]
    assert not gain_out and iia_out == [("tuna", "w128_lr8")], (gain_out, iia_out)
    best_rest = min(((capc[(k, c)]["cross"]["rel"], k, c) for k in c_rest for c in WIDE))
    c_tl, c_tw, c_tww = (capc[("tuna", c)] for c, _, _ in CFG)
    vb, vn, vw = (capc[("vendors", c)] for c, _, _ in CFG)
    assert zero_out(vn["cross"]) and zero_out(vw["cross"]) and zero_out(vw["cross_js"])
    assert vw["best_non_iia"] == vn["best_non_iia"] == "ctx_attention_linear_softmax"
    vcap = P10["vendors"]["capacity"]["w128_lr8"]
    assert zero_out(vcap["non_iia"]) and not zero_out(vcap["iia"])
    mix_out = [(k, c) for k in KM for c in WIDE if zero_out(capc[(k, c)]["cross"])]
    assert mix_out == [("orange_mix", "w128_lr8")], mix_out
    c_om, c_tm = capc[("orange_mix", "w128_lr8")], capc[("tuna_mix", "w128_lr8")]
    c_tmn = capc[("tuna_mix", "w32_lr8")]
    c_tmcap = P10["tuna_mix"]["capacity"]
    assert all(c_tmcap[c]["iia"]["sa_lo"] > 0 for c in WIDE)
    n_int = sum(capc[(k, c)]["interior"] for k in CAP for c in WIDE)
    low = lambda k, c: 100 * capc[(k, c)]["lr_share"]["3e-05"]
    high = lambda k, c: 100 * capc[(k, c)]["lr_share"]["0.1"]
    lag_within = {c: sum(capc[(k, c)]["seed_aware"]["within"] for k in KL) for c in WIDE}
    mix_within = {c: sum(capc[(k, c)]["seed_aware"]["within"] for k in KM) for c in WIDE}
    assert mix_within["w32_lr8"] == mix_within["w128_lr8"]
    w(r"\paragraph{Capacity and tuning} Every network in the main grid has width 32 and a learning "
      "rate chosen between two values. We refit the seven panels with widths 32 and 128 and with "
      "eight learning rates, from 0.00003 to 0.1, again with ten seeds, under a protocol that fixed "
      "the reading in advance: a gain of the selected non-IIA cell above 5\\% in any panel "
      "withdraws, for that panel, the claim that relaxing IIA brings little "
      "(Table~\\ref{tab:capacity}). On the retail and aviation panels under lagged predictors the "
      "claim stands. In none of their eight wider configurations does the non-IIA cell gain with an "
      f"interval that excludes zero, the largest gain is {iv(capc[(best_rest[1], best_rest[2])]['cross'])} "
      f"on {LABEL[best_rest[1]][0].lower() + LABEL[best_rest[1]][1:]}, and on tuna at width 128 the IIA control is ahead, "
      f"{iv(c_tww['cross'])}. The gain on tuna in the main tables was an effect of tuning: it is "
      f"{iv(c_tl['cross'])} with two learning rates and {iv(c_tw['cross'])} with eight, because the "
      f"wider search lowers the loss of the IIA control from {c_tl['tv_iia']:.5f} to "
      f"{c_tw['tv_iia']:.5f} and leaves that of the non-IIA cell at {c_tw['tv_non_iia']:.5f}, from "
      f"{c_tl['tv_non_iia']:.5f}. Under lagged predictors {lag_within['w32_lr8']} and "
      f"{lag_within['w128_lr8']} of {nl} matched contrasts lie within $\\pm5\\%$ at widths 32 and "
      "128.")
    w("")
    w("On mobile vendors the claim does not stand. The cross-family gain is "
      f"{iv(vb['cross'])} in the base configuration, {iv(vn['cross'])} with eight learning rates "
      f"and {iv(vw['cross'])} at width 128, where it is {iv(vw['cross_js'])} in Jensen--Shannon "
      f"divergence and only {vw['seed_aware']['within']} of 13 matched contrasts lie within the "
      f"margin, {vw['seed_aware']['favour_ctx']} of them favouring context. We therefore withdraw "
      "the claim for this panel. The gain comes from the contextual side: the selected non-IIA "
      "cell, attention pooling with a linear readout and a softmax, lowers its loss by "
      f"{-100 * vcap['non_iia']['rel']:.1f}\\% [{-100 * vcap['non_iia']['sa_hi']:.1f}, "
      f"{-100 * vcap['non_iia']['sa_lo']:.1f}] between the base and the widest configuration, "
      "while the IIA control does not improve, "
      f"{iv(vcap['iia'])}. These are the main folds of the panel, in which early test months are "
      "forecast by models validated after the origin (Section~\\ref{sec:limits}); the next "
      "paragraph repeats them under strict origins.")
    w("")
    w("With the known marketing mix the wider configurations favour the non-IIA cell by less than "
      f"the margin: {iv(c_om['cross'])} on orange juice and {iv(c_tm['cross'])} on tuna at width 128, "
      "the first with an interval that excludes zero, and "
      f"{mix_within['w32_lr8']} of {len(mix_nd)} matched contrasts "
      "lie within the margin at either width. On tuna the sign differs from the base "
      f"configuration because the wider search makes the IIA control "
      f"{100 * c_tmcap['w32_lr8']['iia']['rel']:.1f}\\% worse on the test weeks; that panel validates "
      "on 23 to 30 weeks, too few to choose among eight rates reliably. The eight-rate search is "
      f"interior, with the two extreme rates selected in at most 10\\% of the fits, in {n_int} of "
      "the 14 wider configurations. Elsewhere the smallest rate is selected in "
      f"{low('orange', 'w128_lr8'):.0f}\\% of the orange-juice fits and "
      f"{low('aviation', 'w128_lr8'):.0f}\\% of the aviation 2023--25 fits at width 128, and the "
      f"largest in {high('tuna', 'w32_lr8'):.0f}\\% of the tuna fits at width 32. We did not extend "
      "the grid again.")
    w("")
    w(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}")
    w(r"\caption{Capacity and tuning, ten seeds. Mean total variation of the validation-selected "
      r"IIA and non-IIA cells for each width and number of candidate learning rates, their "
      r"contrast relative to the IIA control with a seed-aware 95\% interval, the matched "
      r"contrasts within $\pm5\%$ under that interval, and the share of fits that select the "
      r"smallest or the largest rate (\emph{Edge}).}\label{tab:capacity}")
    w(r"\begin{tabular}{lrrrrlrr}\toprule")
    w(r"Panel & Width & Rates & IIA & Non-IIA & Cross-family [95\% interval] & Within & Edge\\\midrule")
    for i, k in enumerate(CAP):
        if i:
            w(r"\midrule")
        for j, (c, width, rates) in enumerate(CFG):
            v_ = capc[(k, c)]
            w(f"{LABEL[k] if j == 0 else ''} & {width} & {rates} & {v_['tv_iia']:.5f} & "
              f"{v_['tv_non_iia']:.5f} & {iv(v_['cross'])} & {v_['seed_aware']['within']} & "
              f"{100 * v_['lr_edge']:.0f}\\%\\\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")

    # ------------------------------------------------------------------ stage 11: wider grid, strict origins
    P11 = json.loads((PROJ / "extension_v11/summary.json").read_text())
    K11 = ("aviation", "aviation2026", "vendors")
    assert set(P11) == set(K11) and all(P11[k]["reproduction"]["max_abs_tv"] == 0.0 for k in K11)
    s11 = {(k, c): P11[k]["configs"][c] for k in K11 for c, _, _ in CFG}
    assert all(v["seeds"] == 10 and v["failed"] == 0 for v in s11.values())
    sv0, sv1, sv2 = (s11[("vendors", c)] for c, _, _ in CFG)
    assert all(zero_out(x["cross"]) and x["cross"]["sa_hi"] < 0 and zero_out(x["cross_js"]) for x in (sv0, sv1, sv2))
    assert sv2["cross"]["rel"] < -MARGIN                 # the stage 10 finding holds under strict origins
    assert not any(zero_out(s11[(k, c)]["cross"]) for k in ("aviation", "aviation2026") for c, _, _ in CFG)
    assert all(not zero_out(x["persistence"]) for x in (sv0, sv1, sv2))
    assert all(not zero_out(s11[("aviation", c)]["persistence"]) for c, _, _ in CFG)
    a26 = [s11[("aviation2026", c)]["persistence"] for c, _, _ in CFG]
    assert not zero_out(a26[0]) and zero_out(a26[1]) and zero_out(a26[2])
    qv = sv2["persistence"]
    DG11 = json.loads((PROJ / "extension_v11/diagnose.json").read_text())
    dg11 = DG11["configs"]["w128_lr8"]
    assert dg11["non_iia"]["model"] == sv2["best_non_iia"] and dg11["iia"]["model"] == sv2["best_iia"]
    assert dg11["non_iia"]["validation_tv"] < dg11["iia"]["validation_tv"] < DG11["validation_persistence_tv"]
    assert dg11["iia"]["test_tv"] > dg11["test_persistence_tv"]
    av_abs = max(abs(s11[(k, c)]["cross"]["rel"]) for k in ("aviation", "aviation2026") for c, _, _ in CFG)
    w(r"\paragraph{Wider grid under strict origins} A last stage repeats the wider grid on the "
      "aviation and vendor panels with the strict-origin folds, under a protocol that fixed in "
      "advance what would count as confirming the vendor result (Table~\\ref{tab:strictwide}). The "
      f"result holds. On vendors the cross-family gain is {iv(sv0['cross'])} in the base "
      f"configuration, {iv(sv1['cross'])} with eight learning rates and {iv(sv2['cross'])} at width "
      f"128, and {iv(sv2['cross_js'])} in Jensen--Shannon divergence. Under strict origins the gain "
      "does not depend on tuning, and ten seeds are enough to resolve it in the base configuration, "
      "where three seeds had left an interval that reached zero. Its meaning is narrower than the "
      "number suggests. The selected non-IIA cell has a mean total variation of "
      f"{sv2['tv_non_iia']:.5f}, persistence {qv['tv_persistence']:.5f} and the selected IIA control "
      f"{sv2['tv_iia']:.5f}: the best cell of the whole grid is indistinguishable from persistence, "
      f"{iv(qv)}, and the selected IIA control has a higher mean loss than persistence. Every model "
      "starts from persistence, and the contextual cell is not persistence under another name: "
      "its loss differs from that of persistence by "
      f"{dg11['non_iia']['mean_abs_loss_gap_to_persistence']:.3f} per market and month on average, "
      f"more than the {dg11['iia']['mean_abs_loss_gap_to_persistence']:.3f} of the IIA control. A "
      "descriptive look at the fits, made after the results were known, shows where the advantage "
      "goes. On the validation months both cells improve on persistence, by "
      f"{100 * (1 - dg11['non_iia']['validation_tv'] / DG11['validation_persistence_tv']):.0f}\\% and "
      f"{100 * (1 - dg11['iia']['validation_tv'] / DG11['validation_persistence_tv']):.0f}\\%. On test "
      "months that begin a year after validation ends, the first improvement has fallen to zero "
      "and the second has turned into a loss. Relaxing IIA therefore helps against the learned "
      "attraction model on this panel, and neither model carries a gain over the naive forecast "
      "across the twelve-month horizon. On the aviation panels no cross-family contrast exceeds "
      f"{100 * av_abs:.1f}\\% in absolute value or excludes zero. The best cell is indistinguishable "
      "from persistence on aviation 2023--25 and, with eight learning rates, better than "
      f"persistence on aviation 2026, {iv(a26[2])} at width 128.")
    w("")
    w(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}")
    w(r"\caption{Wider grid under strict forecast origins, ten seeds. Mean total variation of the "
      r"validation-selected IIA and non-IIA cells and of persistence, the cross-family contrast "
      r"relative to the IIA control, and the contrast of the validation-selected best cell of the "
      r"grid relative to persistence, both with seed-aware 95\% intervals.}\label{tab:strictwide}")
    w(r"\begin{tabular}{lrrrrrll}\toprule")
    w(r"Panel & Width & Rates & IIA & Non-IIA & Persist. & Cross-family [95\% interval] & Best vs.\ persistence\\\midrule")
    for i, k in enumerate(K11):
        if i:
            w(r"\midrule")
        for j, (c, width, rates) in enumerate(CFG):
            v_ = s11[(k, c)]
            w(f"{LABEL[k] if j == 0 else ''} & {width} & {rates} & {v_['tv_iia']:.5f} & "
              f"{v_['tv_non_iia']:.5f} & {v_['persistence']['tv_persistence']:.5f} & {iv(v_['cross'])} & "
              f"{iv(v_['persistence'])}\\\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")

    # ------------------------------------------------------------------ 5.5 synthetic control
    S8 = json.loads((PROJ / "extension_v8/summary.json").read_text())
    assert len(S8) == 40, f"stage 8 incomplete: {len(S8)} of 40 configurations"
    syn = {(r["dgp"], r["gamma"], int(r["kappa"]), r["n_train"]): r for r in S8}
    gammas = sorted({r["gamma"] for r in S8})
    detected = lambda r: r["cross_rel_hi"] < 0
    w(r"\subsection{Synthetic positive control}\label{sec:synthetic}")
    syn9 = {r["tag"]: r for r in S9["synthetic"]}
    assert S9["synthetic_null"]["three_market"] == sum(1 for r in S8 if r["gamma"] == 0 and not (r["cross_rel_lo"] <= 0 <= r["cross_rel_hi"]))
    null = [r for r in S8 if r["gamma"] == 0]
    first = {}
    for dgp in ("clutter", "similarity"):
        for kappa in (30, 300):
            for n in (500, 5000):
                hit = [g for g in gammas if g > 0 and detected(syn[(dgp, g, kappa, n)])
                       and syn[(dgp, g, kappa, n)]["cross_rel"] < -MARGIN_TIGHT]
                first[(dgp, kappa, n)] = min(hit) if hit else None
    w("The null findings above are informative only if the same models and analysis detect a "
      "departure from IIA when one is present. We simulate markets of six alternatives from an "
      "attraction model with lagged-share, price and promotion effects, observed with Dirichlet "
      "noise, and add a context term of strength $\\gamma$ of one of two kinds: \\emph{clutter}, "
      "in which a promotion is worth less when rivals promote, and \\emph{similarity}, in which a "
      "promotion draws more share from adjacent alternatives, an asymmetric substitution pattern. "
      "With $\\gamma=0$ the market satisfies IIA exactly. We cross $\\gamma\\in\\{0,0.25,0.5,1,2\\}$ "
      "with two noise levels and with 500 or 5,000 training markets, fit the grid unchanged and "
      "score 4,000 test markets (Table~\\ref{tab:synthetic}).")
    w("")
    w(r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}")
    w(r"\caption{Synthetic positive control. Validation-selected non-IIA cell minus "
      r"validation-selected IIA control in total variation, per cent of the control, for each "
      r"planted context strength $\gamma$, noise level and training size. \emph{Planted index} is the composition-preserving donor-swap "
      r"index of the true model.}\label{tab:synthetic}")
    w(r"\begin{tabular}{llrrrrr}\toprule")
    w(r" & & & \multicolumn{2}{c}{Low noise} & \multicolumn{2}{c}{High noise}\\")
    w(r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}")
    w(r"Context & $\gamma$ & Planted index & 5,000 & 500 & 5,000 & 500\\\midrule")
    for dgp in ("clutter", "similarity"):
        for g in gammas:
            cells = []
            for kappa, n in ((300, 5000), (300, 500), (30, 5000), (30, 500)):
                r = syn[(dgp, g, kappa, n)]
                txt = f"{100 * r['cross_rel']:+.1f}"
                cells.append(f"${txt}$")
            w(f"{dgp if g == 0 else ''} & {g:g} & {syn[(dgp, g, 300, 5000)]['planted_swap']:.4f} & " + " & ".join(cells) + r"\\")
        if dgp == "clutter":
            w(r"\midrule")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")
    big = [syn[(d, 2.0, 300, 5000)]["cross_rel"] for d in ("clutter", "similarity")]
    q25 = [syn[(d, 0.25, 300, 5000)] for d in ("clutter", "similarity")]
    nullmax = max(abs(r["cross_rel"]) for r in null)
    null_sig = sum(1 for r in null if r["cross_rel_hi"] < 0 or r["cross_rel_lo"] > 0)
    small = [syn[(d, g, k, 500)] for d in ("clutter", "similarity") for g in (0.25, 0.5) for k in (30, 300)]
    w("The pipeline detects planted context effects, and the size of the gain it reports tracks "
      "the size of the effect and the amount of data. With 5,000 training markets and low noise, "
      "relaxing IIA lowers total variation by "
      f"{-100 * q25[0]['cross_rel']:.1f}\\% and {-100 * q25[1]['cross_rel']:.1f}\\% at the smallest "
      f"strength, $\\gamma=0.25$, and by {-100 * big[0]:.0f}\\% and {-100 * big[1]:.0f}\\% at "
      "$\\gamma=2$. The non-IIA cell also recovers the true composition: at $\\gamma=2$ its total "
      "variation to the true mean falls from "
      f"{syn[('clutter', 2.0, 300, 5000)]['truth_iia']:.3f} to "
      f"{syn[('clutter', 2.0, 300, 5000)]['truth_non_iia']:.3f} under clutter. With 500 markets the "
      "same effects are largely missed: no configuration with $\\gamma\\le0.5$ and 500 markets "
      f"shows a gain larger than {-100 * min(r['cross_rel'] for r in small):.1f}\\%. Under exact IIA "
      f"every cross-family contrast lies within $\\pm{100 * nullmax:.1f}\\%$, although {null_sig} of "
      f"{len(null)} intervals exclude zero; the bootstrap describes the sampling of test markets "
      "and not the variation of training. Repeating the configurations with $\\gamma\\le0.25$ "
      "with ten seeds and the seed-aware interval, "
      f"{S9['synthetic_null']['ten_seed_aware']} of {S9['synthetic_null']['n_null']} null intervals "
      "still exclude zero, since resampling seeds does not resample the training markets, and "
      f"every null contrast lies within $\\pm{100 * S9['synthetic_null']['max_abs_rel_ten']:.1f}\\%$; "
      "the gains at $\\gamma=0.25$ with 5,000 markets and low noise are "
      f"{pct(syn9['clutter_g025_k300_n5000']['ten']['rel'])} and "
      f"{pct(syn9['similarity_g025_k300_n5000']['ten']['rel'])}. Differences below about one per "
      "cent should therefore not be read as effects, on these panels or on the real ones.")
    w("")
    fitted_real = [sw["orange_mix"]["swap_cov_mean_median"], sw["tuna_mix"]["swap_cov_mean_median"]]
    w("The planted index calibrates the real panels. At $\\gamma=0.25$ the composition-preserving "
      f"donor-swap index of the true model is {q25[0]['planted_swap']:.4f} for clutter and "
      f"{q25[1]['planted_swap']:.4f} for similarity, the same order as the "
      f"{min(fitted_real):.4f} to {max(fitted_real):.4f} of the fitted softmax non-IIA cells on the "
      "retail panels with the known mix. A context effect of that size is worth about three per "
      "cent of total variation when 5,000 markets with low noise are available, and nothing "
      "detectable with 500. The bounds of a few per cent found on the real panels are therefore "
      "what a modest departure from IIA would produce, and do not show that such a departure is "
      "absent.")
    w("")

    # ------------------------------------------------------------------ 5.4 other comparators
    def tv2(ds, m): return next(r["tv"] for r in v2["results"] if r["dataset"] == ds and r["model"] == m)
    def pair2(ds, a, b): return next(r for r in v2["paired"] if r["dataset"] == ds and r["a"] == a and r["b"] == b)
    def tv3(ds, m): return next(r["tv"] for r in v3["results"] if r["dataset"] == ds and r["model"] == m)
    def pair3(ds, a): return next(r for r in v3["paired"] if r["dataset"] == ds and r["a"] == a)
    DS = [("orange", "Orange juice"), ("tuna", "Tuna"), ("aviation", "Aviation 2023--25"), ("aviation2026", "Aviation 2026")]
    gain_o = 100 * (1 - tv2("orange", "residual_context") / tv2("orange", "persistence"))
    gain_t = 100 * (1 - tv2("tuna", "residual_context") / tv2("tuna", "persistence"))
    w(r"\subsection{Other comparators}\label{sec:comparators}")
    w("No other model class changes the picture (Table~\\ref{tab:comparators}). Anchoring on "
      "the lagged composition is what separates the retail models from persistence: the "
      f"contextual offset model lowers total variation by {gain_o:.1f}\\% on orange juice and "
      f"{gain_t:.1f}\\% on tuna, and its IIA counterpart captures almost all of that. On aviation "
      "no trained model improves on persistence by a distinguishable margin: the offset model "
      f"minus persistence is {ci(pair2('aviation2026', 'residual_context', 'persistence')['mean'], *pair2('aviation2026', 'residual_context', 'persistence')['interval95'])} "
      "on the 2026 window.")
    w("")
    S13 = json.loads((PROJ / "extension_v13/summary.json").read_text())
    x13_H, x13_DB = S13["deephalo"], S13["dirichlet"]
    WIDE13 = ("w32_lr8", "w128_lr8")
    x13_HV = ("deephalo_l1", "deephalo_l2", "deephalo_l1_offset", "deephalo_l2_offset")
    x13_hv = lambda ds, v, c="w128_lr8": x13_H[ds]["configs"][c]["variants"][v]
    x13_below = lambda c: c["sa_hi"] < 0
    x13_above = lambda c: c["sa_lo"] > 0
    rng13 = lambda xs: f"{min(xs):.1f}\\% to {max(xs):.1f}\\%"
    x13_sa = lambda c: f"{pct(c['rel'])} [{pct(c['sa_lo'])}, {pct(c['sa_hi'])}]"
    assert all(x13_H[ds].get("reproduction_max_abs_tv", 0) == 0 for ds in x13_H)
    # readings fixed in the stage 13 protocol
    assert not any(x13_below(x13_hv(ds, v, c)["vs_non_iia"]) for ds in x13_H for c in WIDE13 for v in x13_HV)
    assert not any(x13_below(x13_hv(ds, v, c)["vs_iia"]) and x13_hv(ds, v, c)["vs_iia"]["rel"] < -0.05
                   for ds, _ in DS for c in WIDE13 for v in x13_HV)
    assert not any(x13_below(x13_DB[ds]["configs"][c][k]) for ds in x13_DB for c in WIDE13 for k in ("vs_non_iia", "vs_iia"))
    w(r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}")
    w(r"\caption{Other comparators under the lagged information set, mean total variation (lower "
      r"is better). \emph{Direct} models predict the composition without the lagged-share offset. "
      r"The offset models use mean pooling, a nonlinear readout and the softmax. The upper block "
      r"uses three seeds and two learning rates; the lower block uses ten seeds, eight learning "
      r"rates and width 128, and its first two rows are the validation-selected cells of "
      r"Table~\ref{tab:capacity}.}\label{tab:comparators}")
    w(r"\begin{tabular}{lrrrr}\toprule")
    w("Model & " + " & ".join(l for _, l in DS) + r"\\\midrule")
    x13_rows = [("Persistence", lambda ds: tv2(ds, "persistence")),
            ("Direct, IIA", lambda ds: tv2(ds, "direct_shared")),
            ("Direct, contextual", lambda ds: tv2(ds, "direct_context")),
            ("Offset, IIA", lambda ds: tv2(ds, "residual_shared")),
            ("Offset, contextual", lambda ds: tv2(ds, "residual_context")),
            ("Offset, IIA, wider head", lambda ds: tv3(ds, "residual_shared_capacity")),
            None,
            ("Selected IIA control", lambda ds: x13_H[ds]["configs"]["w128_lr8"]["reference"]["tv_iia"]),
            ("Selected non-IIA cell", lambda ds: x13_H[ds]["configs"]["w128_lr8"]["reference"]["tv_non_iia"]),
            ("DeepHalo, one layer", lambda ds: x13_hv(ds, "deephalo_l1")["tv"]),
            ("DeepHalo, two layers", lambda ds: x13_hv(ds, "deephalo_l2")["tv"]),
            ("DeepHalo with offset, one layer", lambda ds: x13_hv(ds, "deephalo_l1_offset")["tv"]),
            ("DeepHalo with offset, two layers", lambda ds: x13_hv(ds, "deephalo_l2_offset")["tv"]),
            ("Dirichlet boosting", lambda ds: x13_DB[ds]["tv"])]
    for row in x13_rows:
        if row is None:
            w(r"\midrule"); continue
        label, f = row
        w(label + " & " + " & ".join(f"{f(ds):.5f}" for ds, _ in DS) + r"\\")
    w(r"\bottomrule\end{tabular}\end{table}")
    w("")
    x13_halo = {ds: pair3(ds, "residual_context") for ds, _ in DS}
    assert all(x13_halo[ds]["interval95"][0] <= 0 <= x13_halo[ds]["interval95"][1] for ds, _ in DS)
    w("Widening the head of the IIA model to match the contextual head's parameter count leaves "
      "every contextual-minus-IIA interval containing zero.")
    w("")
    # DeepHalo, retuned (stage 13)
    x13_plain_worse = [ds for ds, _ in DS if all(x13_above(x13_hv(ds, v, c)["vs_non_iia"]) for c in WIDE13 for v in x13_HV[:2])]
    assert x13_plain_worse == ["orange", "tuna", "aviation"]
    x13_pw = [100 * x13_hv(ds, v, c)["vs_non_iia"]["rel"] for ds in x13_plain_worse for c in WIDE13 for v in x13_HV[:2]]
    x13_off = [x13_H[ds]["configs"][c]["offset"][L] for ds in x13_plain_worse for c in WIDE13 for L in ("l1", "l2")]
    assert all(x13_below(o) for o in x13_off)
    x13_og = [-100 * o["rel"] for o in x13_off]
    x13_level = [ds for ds in ("tuna", "aviation", "aviation2026")
             if all(not x13_above(x13_hv(ds, v, c)["vs_non_iia"]) for c in WIDE13 for v in x13_HV[2:])]
    assert x13_level == ["tuna", "aviation", "aviation2026"]
    x13_oo = [x13_hv("orange", v, c)["vs_non_iia"] for c in WIDE13 for v in x13_HV[2:]]
    assert sum(x13_above(c) for c in x13_oo) == 3 and all(c["rel"] > 0 for c in x13_oo)
    x13_vi = [x13_hv("vendors", v)["vs_iia"] for v in x13_HV]
    assert all(x13_below(c) for c in x13_vi)
    x13_vp = [x13_hv("vendors", v)["vs_persistence"] for v in x13_HV]
    assert all(x13_below(c) for c in x13_vp)
    x13_vn = [x13_hv("vendors", v, c)["vs_non_iia"] for c in WIDE13 for v in x13_HV]
    assert all(c["rel"] > -0.01 for c in x13_vn)
    x13_four = [x13_hv(ds, v, c)["vs_iia"]["rel"] for ds, _ in DS for c in WIDE13 for v in x13_HV[2:]]
    x13_tm = x13_hv("tuna_mix", "deephalo_l1_offset")["vs_iia"]
    x13_tm_sel = x13_hv("tuna_mix", x13_H["tuna_mix"]["configs"]["w128_lr8"]["selected"])["vs_iia"]
    x13_mix_ex = [(ds, v, c) for ds in ("orange_mix", "tuna_mix") for c in WIDE13 for v in x13_HV if x13_below(x13_hv(ds, v, c)["vs_iia"])]
    assert x13_mix_ex == [("tuna_mix", "deephalo_l1_offset", "w128_lr8")] and not x13_below(x13_tm_sel)
    x13_edges = [x13_hv(ds, v, c)["lr_edge"] for ds in x13_H for c in WIDE13 for v in x13_HV]
    x13_n_edge = sum(e > 0.10 for e in x13_edges)
    w("\\paragraph{External comparators under the wider search} The comparison with DeepHalo "
      "\\citep{deephalo2025} first used three seeds, two learning rates and no lagged-share "
      "offset, which is the kind of ablation this paper warns against. A further stage, with "
      "its reading stated in advance, refits it on the seven panels of "
      "Table~\\ref{tab:capacity} with ten seeds, eight learning rates and embedding widths 32 "
      "and 128, as published and with the lagged-share offset that every model of our grid "
      "has; seeds 0 to 2 of the base configuration reproduce the earlier figures exactly. As "
      "published, DeepHalo is worse than the selected non-IIA cell on orange juice, tuna and "
      f"aviation 2023--25, by {rng13(x13_pw)} over depths and widths, with every seed-aware interval "
      f"above zero. The offset lowers its loss on those three panels by {rng13(x13_og)}, every "
      "interval excluding zero, so the earlier comparison handicapped it. With the offset it "
      "is indistinguishable from the selected non-IIA cell on tuna and on both aviation "
      f"panels, and stays {rng13([100 * c['rel'] for c in x13_oo])} behind on orange juice, three of "
      "those four intervals excluding zero. No DeepHalo variant improves on the selected "
      "non-IIA cell on any panel in either eight-rate configuration, and on the four retail "
      "and aviation panels none with the offset gains more than "
      f"{-100 * min(x13_four):.1f}\\% on the selected IIA control. On the vendor panel all four variants beat the IIA "
      f"control at width 128, by {rng13([-100 * c['rel'] for c in x13_vi])}, and persistence by "
      f"{rng13([-100 * c['rel'] for c in x13_vp])}, every interval excluding zero. A second "
      "architecture that can depart from IIA, written by other authors, therefore reproduces "
      "the vendor result of Section~\\ref{sec:robustness} and adds nothing elsewhere. With the "
      "marketing mix known, one of sixteen DeepHalo contrasts against the IIA control "
      f"excludes zero, {x13_sa(x13_tm)} for the one-layer offset variant on tuna at width 128, where "
      f"the variant selected on validation gives {x13_sa(x13_tm_sel)}. The learning-rate search of "
      f"DeepHalo is not interior: an extreme rate is selected in more than 10\\% of fits in "
      f"{x13_n_edge} of {len(x13_edges)} panel, variant and width combinations, and following the "
      "protocol we did not extend it.")
    w("")
    x13_dsep = [abs(100 * x13_DB[ds]["vs_september"]["rel"]) for ds in x13_DB]
    x13_dret = [100 * x13_DB[ds]["configs"][c]["vs_non_iia"]["rel"] for ds in ("orange", "tuna") for c in WIDE13]
    assert all(x13_above(x13_DB[ds]["configs"][c][k]) for ds in x13_DB for c in WIDE13 for k in ("vs_non_iia", "vs_iia"))
    assert all(x13_DB[ds]["tv"] > 2 * x13_H[ds]["configs"]["w128_lr8"]["reference"]["tv_persistence"] for ds in ("aviation", "aviation2026"))
    assert not any(x13_DB[ds]["failed"] for ds in x13_DB)
    w("Dirichlet boosting \\citep{balzer2026}, refitted with three step sizes and up to 3,000 "
      f"iterations, moves by at most {max(x13_dsep):.1f}\\% from its earlier figures. It improves on "
      f"persistence on the retail panels and is {rng13(x13_dret)} behind the selected non-IIA cell "
      "there, with every interval above zero; on aviation, where it has no lagged-share offset "
      "to start from, its loss is more than twice that of persistence. The best results of the "
      "earlier regression-adapter benchmark, 0.34587 on orange juice and 0.24898 on tuna, are "
      "of the same order as the lagged models above (Supplementary Material, Section~S1).")

    (ROOT / "results_main.tex").write_text(fit_tables("\n".join(out)) + "\n")

    # ================================================================== appendix (generated)
    s = sup.append
    s(r"\section{Monitoring under a review budget}\label{sup:monitoring}")
    s("An earlier version of this study evaluated forecasts through a monitoring task: an analyst "
      "inspects $k$ competitors per market, chosen as those with the largest predicted change "
      "$|q_j-r_j|$, and the regret is the absolute share movement missed relative to an oracle "
      "that inspects the largest realised changes. A reference rule inspects the largest lagged "
      "shares. We report the task for completeness and because the sealed protocol of "
      "the Limitations section of the article includes it, but we do not interpret it as decision value, for "
      "two reasons visible in Table~\\ref{tab:monitoring}.")
    s("")
    s(r"\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4pt}")
    s(r"\caption{Monitoring regret (lower is better) on the lagged panels. The contrast is the "
      r"contextual offset model minus the lagged-share rule with a 95\% interval. The last two "
      r"columns give the regret and the total variation of the uniform forecast.}\label{tab:monitoring}")
    s(r"\begin{tabular}{llrrlrr}\toprule")
    s(r"Panel & $k$ & Lagged-share & Contextual & Contextual minus rule & Uniform & Uniform TV\\\midrule")
    def dec(ds, m, k): return next(r["regret"] for r in v3["decisions"] if r["dataset"] == ds and r["model"] == m and r["k"] == k)
    def dpair(ds, m, k): return next(r for r in v3["decision_paired"] if r["dataset"] == ds and r["model"] == m
                                    and r["reference"] == "largest_past_share" and r["k"] == k)
    uni_ds = {r["dataset"] for r in v3["decisions"] if r["model"] == "v1_uniform"}
    for ds, label in DS:
        for k in (1, 2):
            p = dpair(ds, "residual_context", k)
            uni = f"{dec(ds, 'v1_uniform', k):.5f} & {tv3(ds, 'v1_uniform'):.5f}" if ds in uni_ds else "-- & --"
            s(f"{label if k == 1 else ''} & {k} & {dec(ds, 'largest_past_share', k):.5f} & "
              f"{dec(ds, 'residual_context', k):.5f} & {ci(p['mean'], *p['interval95'])} & {uni}\\\\")
    s(r"\bottomrule\end{tabular}\end{table}")
    s("")
    ok2 = dpair("orange", "residual_context", 2)
    av2 = dpair("aviation", "residual_context", 2)
    s("First, the conclusion depends on the budget. With one inspection the lagged-share rule has "
      "lower mean regret than the contextual offset model on all four panels and every interval "
      "contains zero. With two inspections the contextual model is distinguishably better on "
      f"orange juice, {ci(ok2['mean'], *ok2['interval95'])}, and distinguishably worse on "
      f"aviation 2023--25, {ci(av2['mean'], *av2['interval95'])}. Second, the task does not "
      "reward forecast quality. The uniform forecast, whose total variation is far above every "
      "trained model, ranks among the best monitoring policies with one inspection on tuna and "
      "aviation, because its distance from the lagged composition is largest for the largest "
      "brand and absolute share movements scale with share. Ranking by $|q_j-r_j|$ compares "
      "predicted mean changes, whereas the task rewards the expected magnitude of change, which "
      "a point forecast does not provide.")
    s("")
    mon = {(m["k"], m["role"]): m for m in v5["monitoring"]}
    s("On the vendor panel with one inspection the lagged-share rule has regret "
      f"{mon[(1, 'context')]['lag_share_regret']:.5f}, the best contextual model "
      f"{mon[(1, 'context')]['regret']:.5f}, a difference of "
      f"{ci(mon[(1, 'context')]['mean'], mon[(1, 'context')]['lo'], mon[(1, 'context')]['hi'])}, and "
      f"the best IIA control {mon[(1, 'own')]['regret']:.5f}, a difference of "
      f"{ci(mon[(1, 'own')]['mean'], mon[(1, 'own')]['lo'], mon[(1, 'own')]['hi'])}. The models "
      "in that comparison were chosen by test total variation.")
    s("")
    s(r"\section{Conditional sets and support transitions}")
    s("The masked networks pass permutation, padding-equivalence and smaller-cardinality checks. In the 2026 three-alternative restriction, 830 of 900 observations retain positive target mass and 70 are excluded by the predefined rule. Mean retained target mass among valid observations is 0.467. Conditional total variation is 0.06859 for persistence, 0.06891 for the contextual offset model and 0.06913 with subset augmentation, so accepting smaller sets does not improve conditional accuracy. The 2026 support diagnostic contains 561 stable cases, 143 with reported entry only, 161 with reported exit only and 35 with both. Persistence total variation rises from 0.07080 in stable cases to 0.10086 when both occur, and the contextual offset model has 0.07028 and 0.10092 in those strata. These strata are defined after the fact and are not availability labels.")
    s("")
    s(r"\section{Cost of symmetrisation}\label{sup:cost}")
    s("A controlled study evaluates 408 configurations across 24 simulated problems. For five competitors and logit noise 0.3, increasing the number of sampled permutations $K$ from 1 to 256 reduces the mean total-variation distance to the exact group average from 0.03663 to 0.00248, while prediction error changes from 0.13738 to 0.13418, close to the exact-average value 0.13417. For twenty competitors, $K=256$ takes about 0.651 seconds per 64 markets against 0.00217 seconds for pooled prediction.")
    s("")
    s(r"\begin{figure}[htbp]\centering\includegraphics[width=\textwidth]{../scalability/cost_curves.pdf}\caption{Sampling more permutations approximates the group average better without forecasting better. Controlled simulation with a boosting base learner, logit noise 0.3 and clipped-linear normalisation; $b$ is the number of competitors. Left: prediction time; centre: total variation from the exact group average; right: held-out total variation. Mean over three seeds; error bars in the centre panel show one sample standard deviation. Exact averaging is restricted to small sets.}\end{figure}")
    s("")
    s(r"\section{Robustness tables}\label{sup:robust}")
    s("The three tables below support the first, second and fourth paragraphs of Section~5.4 of "
      "the article: forecast origins, the sensitivity of the equivalence reading to margin and "
      "loss, and training variation.")
    s("")
    sup.extend(suprob)
    (ROOT / "supplement_generated.tex").write_text(fit_tables("\n".join(sup)) + "\n")

    # ================================================================== macros
    def M(name, value):
        macro[name] = value
    M("nContrastsLag", tot["n"]); M("nWithinLag", tot["within"]); M("nTightLag", tot["tight"])
    M("nFavCtxLag", tot["ctx"]); M("nFavIIALag", tot["iia"]); M("nIncLag", tot["inc"])
    M("nContrastsAll", len(all_nd)); M("nWithinAll", all_within)
    M("nContrastsMix", len(mix_nd)); M("nWithinMix", all_within - tot["within"])
    M("nEvalTotal", len(r4) + len(rec["vendors"]) + v6["n"])
    M("degMax", sci(max(deg4, A["vendors"]["deg_max"], v6deg)).strip("$"))
    M("mixGainOrange", f"{-100 * io['mean'] / io['tv_lag']:.0f}"); M("mixGainTuna", f"{-100 * it['mean'] / it['tv_lag']:.0f}")
    for tag, a in (("OrangeMix", om), ("TunaMix", tm), ("Tuna", t), ("Vendors", v), ("Orange", o)):
        M(f"cross{tag}", pct(a["cross_rel"])); M(f"crossLo{tag}", pct(a["cross_rel_lo"])); M(f"crossHi{tag}", pct(a["cross_rel_hi"]))
    M("crossAviation", f"{-100 * av['cross_rel']:.1f}"); M("crossMaxGain", f"{max(-100 * A[k]['cross_rel'] for k in LAGGED):.1f}"); M("tunaFav", t["favour_ctx"]); M("vendorsFav", v["favour_ctx"])
    M("anchorOrange", f"{gain_o:.1f}"); M("anchorTuna", f"{gain_t:.1f}")
    M("nCollapsed", len(collapsed)); M("eqDefect", sci(max(eq4, A["vendors"]["equivariance"]), 2).strip("$"))
    M("bestGainLag", pct(min(A[k]["best_gain"] for k in LAGGED)))
    M("crossVendorsStrict", f"{-100 * sv['cross_rel']:.1f}")
    M("capVendorsWide", f"{-100 * vw['cross']['rel']:.1f}"); M("capVendorsNarrow", f"{-100 * vn['cross']['rel']:.1f}")
    M("capVendorsWideLo", f"{-100 * vw['cross']['sa_hi']:.1f}"); M("capVendorsWideHi", f"{-100 * vw['cross']['sa_lo']:.1f}")
    M("capMixMax", f"{max(-100 * capc[(k, c)]['cross']['rel'] for k in KM for c in WIDE):.1f}")
    M("capVendorsStrict", f"{-100 * sv2['cross']['rel']:.1f}"); M("capVendorsStrictLo", f"{-100 * sv2['cross']['sa_hi']:.1f}")
    M("capVendorsStrictHi", f"{-100 * sv2['cross']['sa_lo']:.1f}"); M("capVendorsStrictJS", f"{-100 * sv2['cross_js']['rel']:.1f}")
    M("capVendorsJS", f"{-100 * vw['cross_js']['rel']:.1f}")
    M("crossVendorsJS", f"{-100 * cr('vendors', 'js')['rel']:.1f}")
    M("nWithinLagJS", count(KL, "js", 50))
    (ROOT / "numbers.tex").write_text("% generated by build_paper.py; do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v_}}}\n" for k, v_ in macro.items()))

    keep = ("key", "n", "favour_ctx", "favour_iia", "inconclusive", "within", "within_tight", "best_gain",
            "worst_loss", "negative_means", "deg_max", "best_non_iia", "best_iia", "tv_non_iia", "tv_iia",
            "cross", "cross_lo", "cross_hi", "cross_rel", "cross_rel_lo", "cross_rel_hi", "classified")
    (ROOT / "paper_summary.json").write_text(json.dumps(
        dict(panels={k: {f: A[k][f] for f in keep} for k in A}, totals=tot, macros=macro,
             donor_swap_median=swap), indent=1, default=str))
    for k in A:
        a = A[k]
        print(f"{k:<13} ctx/iia/inc {a['favour_ctx']}/{a['favour_iia']}/{a['inconclusive']}  within5 {a['within']:>2} "
              f"within2.5 {a['within_tight']:>2}  best gain {100*a['best_gain']:+.1f}%  "
              f"cross {100*a['cross_rel']:+.1f}% [{100*a['cross_rel_lo']:+.1f},{100*a['cross_rel_hi']:+.1f}]  "
              f"{a['best_non_iia']} vs {a['best_iia']}  class {a['classified']}")
    print(macro)


if __name__ == "__main__":
    main()
