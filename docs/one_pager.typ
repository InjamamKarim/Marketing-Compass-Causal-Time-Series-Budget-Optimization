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
  #text(fill: rgb("#99f6e4"), size: 8.4pt, weight: "bold")[\$4.0M/yr Paid Media Reallocation]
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
    ("CTV vs. Search mROI", "3.4×", "Avg ROI ratio: 1.2×"),
    ("20% Search → CTV Shift", "+$443K/yr", "+6.4% new-customer revenue"),
    ("Optimal Guardrail Mix", "+$1,169K/yr", "P(beats status quo) = 100%"),
    ("Geo-Holdout iROI", "1.77×", "Placebo-space p = 0.125"),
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
    A DTC brand spending *\$4M/year* on paid media relied on last-click attribution claiming *Email drove 30.0% of revenue* on *under 2%* of spend while crediting *Paid Search* for organic demand it cannibalized and starving upper-funnel *CTV*.

    #v(6pt)
    #text(size: 9.8pt, weight: "bold", fill: rgb("#14213d"))[Recommended Decision]
    #v(2pt)
    *CTV's marginal incremental ROI is 3.4× paid search's* (average ROI 1.2×). Shifting *20% of Paid Search budget* into CTV (budget-neutral) projects #box[*+\$443K/yr*] in total revenue (*+6.4%* new-customer revenue, *P(> status quo) = 100%*). Full constrained optimization unlocks #box[*+\$1,169K/yr*].
  ],
  [
    #text(size: 9.8pt, weight: "bold", fill: rgb("#14213d"))[Why This Model Is Trustworthy]
    #v(2pt)
    - *Exact BSTS MCMC* (Durbin–Koopman smoother + spike-and-slab Zellner g-prior; max $hat(R)$ = *1.055*, min ESS = *73*).
    - *Leak-free validation:* 4-fold rolling CV with 4-week purge gap + untouched 13-week Q4 test (BSTS CRPS *0.0304* vs. Seasonal Naive *0.0815*).
    - *Causal falsification:* 2/3 non-holiday placebo-in-time CIs cover 0 (July 4th week intentionally flags); 4-wk geo-holdout blackout matches truth (*\$29K* est. vs. *\$25K* true; rank p = 0.125).
    - *Decoy control:* `radio_decoy` (true β = 0) shrunk to *PIP = 0.18*.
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
