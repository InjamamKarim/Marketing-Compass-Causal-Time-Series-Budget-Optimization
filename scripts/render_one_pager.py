"""Generate executive 1-page PDF (docs/one_pager.pdf) via Typst from results_summary.json."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _fmt_k(v: float) -> str:
    if abs(v) >= 1e6:
        return f"\\${v/1e6:.2f}M"
    return f"\\${v/1e3:,.0f}K"


def render() -> None:
    with (REPO_ROOT / "reports" / "results_summary.json").open("r", encoding="utf-8") as fh:
        res = json.load(fh)

    hm = res["headline_metrics"]
    sh = res["shapley_attribution"]
    ch_map = {r["channel"]: r for r in sh["channels"]}
    gh = res["geo_holdout"]
    opt = res["budget_scenarios"]["optimal_guardrails"]
    mv = res["budget_scenarios"]["shift_20pct_search_to_ctv"]
    diag = res["bsts_mcmc_diagnostics"]
    cv_map = {r["model"]: r for r in res["cv_summary"]}
    pt_pass = sum(1 for p in res["placebo_in_time"] if p["covers_zero"])
    pt_tot = len(res["placebo_in_time"])

    rows_typ = []
    label_map = {
        "ctv": "CTV",
        "paid_social": "Paid Social",
        "paid_search": "Paid Search",
        "display": "Display",
        "email": "Email (Owned)",
        "radio_decoy": "Radio (Decoy)",
    }
    for ch in ["ctv", "paid_social", "paid_search", "display", "email", "radio_decoy"]:
        r = ch_map[ch]
        rows_typ.append(
            f"[{label_map[ch]}], "
            f"[{_fmt_k(r['spend_usd'])}], "
            f"[{r['est_roi']:.2f}× ({r['est_roi_lower_95']:.2f}–{r['est_roi_upper_95']:.2f})], "
            f"[{r['est_mroi']:.2f}×], "
            f"[{r['pip']:.2f}], "
            f"[{r['last_click_share_pct']:.1f}%],"
        )
    table_body = "\n      ".join(rows_typ)

    typ_source = f"""
#set page(paper: "us-letter", margin: (x: 0.55in, y: 0.45in))
#set text(font: "Helvetica Neue", size: 8.5pt, fill: rgb("#1e293b"))
#set par(leading: 0.52em)

// Header banner
#block(
  fill: rgb("#14213d"),
  width: 100%,
  inset: (x: 16pt, y: 12pt),
  radius: 5pt,
)[
  #text(fill: rgb("#94a3b8"), size: 7.2pt, weight: "bold", tracking: 0.9pt)[EXECUTIVE ONE-PAGER  •  MARKETING MIX MODELING & CAUSAL TIME SERIES]
  #v(2pt)
  #text(fill: white, size: 16.5pt, weight: "bold")[The Marketing Compass]
  #h(1fr)
  #text(fill: rgb("#99f6e4"), size: 8.4pt, weight: "bold")[\\$4.0M/yr Paid Media Reallocation]
  #v(3pt)
  #text(fill: rgb("#e2e8f0"), size: 8.6pt)[
    Replacing misleading last-click attribution with exact Bayesian Structural Time Series (CausalImpact-style), validated by a 4-week geo-holdout experiment.
  ]
]

#v(8pt)

// KPI strip
#grid(
  columns: (1fr, 1fr, 1fr, 1fr),
  gutter: 8pt,
  ..((
    ("CTV vs. Search mROI", "{hm['ctv_vs_paid_search_mroi_ratio']:.1f}×", "Avg ROI ratio: {hm['ctv_vs_paid_search_roi_ratio']:.1f}×"),
    ("20% Search → CTV Shift", "+${mv['annual_rev_delta_usd']/1e3:,.0f}K/yr", "{mv['new_customer_rev_lift_pct']:+.1f}% new-customer revenue"),
    ("Optimal Guardrail Mix", "+${opt['annual_rev_delta_usd']/1e3:,.0f}K/yr", "P(beats status quo) = {opt['prob_beats_status_quo_pct']:.0f}%"),
    ("Geo-Holdout iROI", "{gh['est_holdout_iroi']:.2f}×", "Placebo-space p = {gh['placebo_space_rank_pvalue']:.3f}"),
  )).map(item => block(
    fill: rgb("#f8fafc"),
    stroke: 0.7pt + rgb("#cbd5e1"),
    radius: 4pt,
    width: 100%,
    inset: 8pt,
  )[
    #text(size: 7.0pt, fill: rgb("#64748b"), weight: "bold")[#item.at(0)]
    #v(1.5pt)
    #text(size: 13.5pt, fill: rgb("#0f766e"), weight: "bold")[#item.at(1)]
    #v(1pt)
    #text(size: 6.9pt, fill: rgb("#475569"))[#item.at(2)]
  ])
)

#v(8pt)

#grid(
  columns: (1.05fr, 1fr),
  gutter: 12pt,
  [
    #text(size: 9.8pt, weight: "bold", fill: rgb("#14213d"))[The Business Problem]
    #v(2pt)
    A DTC brand spending *\\$4M/year* on paid media relied on last-click attribution claiming *Email drove {hm['email_last_click_share_pct']:.1f}% of revenue* on *under 2%* of spend while crediting *Paid Search* for organic demand it cannibalized and starving upper-funnel *CTV*.

    #v(6pt)
    #text(size: 9.8pt, weight: "bold", fill: rgb("#14213d"))[Recommended Decision]
    #v(2pt)
    *CTV's marginal incremental ROI is {hm['ctv_vs_paid_search_mroi_ratio']:.1f}× paid search's* (average ROI {hm['ctv_vs_paid_search_roi_ratio']:.1f}×). Shifting *20% of Paid Search budget* into CTV (budget-neutral) projects #box[*+\\${mv['annual_rev_delta_usd']/1e3:,.0f}K/yr*] in total revenue (*{mv['new_customer_rev_lift_pct']:+.1f}%* new-customer revenue, *P(> status quo) = {mv['prob_beats_status_quo_pct']:.0f}%*). Full constrained optimization unlocks #box[*+\\${opt['annual_rev_delta_usd']/1e3:,.0f}K/yr*].
  ],
  [
    #text(size: 9.8pt, weight: "bold", fill: rgb("#14213d"))[Why This Model Is Trustworthy]
    #v(2pt)
    - *Exact BSTS MCMC* (Durbin–Koopman smoother + spike-and-slab Zellner g-prior; max $hat(R)$ = *{diag['max_rhat']}*, min ESS = *{diag['min_ess']:.0f}*).
    - *Leak-free validation:* 4-fold rolling CV with 4-week purge gap + untouched 13-week Q4 test (BSTS CRPS *{cv_map['bsts_causal_impact']['crps']:.4f}* vs. Seasonal Naive *{cv_map['seasonal_naive']['crps']:.4f}*).
    - *Causal falsification:* {pt_pass}/{pt_tot} non-holiday placebo-in-time CIs cover 0 (July 4th week intentionally flags); 4-wk geo-holdout blackout matches truth (*{_fmt_k(gh['est_treated_rev_loss_4w'])}* est. vs. *{_fmt_k(gh['true_treated_rev_loss_4w'])}* true; rank p = {gh['placebo_space_rank_pvalue']:.3f}).
    - *Decoy control:* `radio_decoy` (true β = 0) shrunk to *PIP = {hm['radio_decoy_pip']:.2f}*.
  ]
)

#v(8pt)

#align(center)[#image("infographic_where_money_went.png", width: 96%)]

#v(8pt)
#line(length: 100%, stroke: 0.5pt + rgb("#cbd5e1"))
#v(4pt)
#text(size: 7.0pt, fill: rgb("#64748b"))[
  *Methodology & Disclosure:* Local open-source stack (Python 3.11, NumPy/SciPy/statsmodels/scikit-learn/pytest/Typst, seed=42, zero paid APIs or scraping). Synthetic DTC ground-truth benchmark simulating known geometric adstock + Hill saturation + ARMA(1,1) noise across 10 DMAs × 156 weeks so estimation error and interval coverage can be audited exactly. Key assumptions: conditional exogeneity, no unmeasured time-varying confounding, SUTVA across DMAs, historical positivity. Monitoring: quarterly refresh + PSI spend-drift & residual CUSUM alerts. Full evidence: `README.md`, `docs/model_card.md`, `reports/results_summary.json`.
]
"""

    typ_path = REPO_ROOT / "docs" / "one_pager.typ"
    pdf_path = REPO_ROOT / "docs" / "one_pager.pdf"
    typ_path.write_text(typ_source.strip() + "\n", encoding="utf-8")

    typst_bin = shutil.which("typst")
    if typst_bin is None:
        print("WARN: typst not found on PATH; wrote docs/one_pager.typ only.")
        return
    subprocess.run([typst_bin, "compile", str(typ_path), str(pdf_path)], check=True)
    print(f"Compiled {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    render()
