# Wave05 dated exploratory analysis plan — 2026-12-08
Title unchanged: A Time-Updated ICU Digital Twin for Mortality Prediction.
Fixed before new Wave05 outcomes are computed, after inspection of both databases. Not prospective registration, independent validation, or a Stage8F amendment. Report favorable, null and adverse results without model selection. No patient-level data, scores, fitted objects or hospital IDs exported.

## Shared design
Use historical read-only extraction (SQL threads=1), conservative lab record/revision clock, original feature mapping, seed 2026, original MIMIC patient-hash split and outcome rules. Every comparison uses identical stays at risk at 24h and identical outcome (24h,48h] ICU mortality; eICU discharge proxy remains imperfect. Frozen LR/RF/XGB trained at 6h only on MIMIC development using accepted settings. Refit LR trained on MIMIC 24h development only as Wave04. No eICU training/recalibration; diagnostic calibration only. Check 41 historical locks, exact prior02/03/04 archives and manifest hashes, cohort gate, 168 historical reference cells and 24h reference score summaries (1e-4 historical tolerance; exact counts where available). Aggregate match is not patient-level archival score identity. No rerun of old bootstrap analyses.

## A — cumulative cutoff
For each frozen classifier evaluate states at 6,12,18,24h on fixed 24h risk set; new adjacent contrasts 12−6,18−12,24−18, each cohort. Full 24−6 already accepted. Stage7B historically evaluated fixed-24h risk sets with measurement-time features; this extension uses conservative timing, three models and paired adjacent contrasts. Cumulative histories change recency, quantity and missingness together; equal-duration rolling-window sensitivity deferred; not isolated recency or optimal update cadence.

## B — selective refresh factorial
Same integrated frozen pipeline: A both blocks at 6h; B vitals24/labs6; C vitals6/labs24; D both24. Age/sex unchanged; copy whole blocks including missing values. Contrasts B−A, C−A, D−C, D−B, D−B−C+A for LR/RF/XGB in both cohorts. Hybrids may be out of training distribution; no causal interpretation.

## C — state/model factorial
LR only: A frozen6+state6, B frozen6+state24, C MIMIC24 refit+state6, D MIMIC24 refit+state24. New C−A, D−C and D−C−B+A. Existing B−A and D−B intervals retained, not rerun. C deliberate stale-input stress test, not deployment candidate. No new nonlinear refits, no universal superiority or causal explanation of freezing.

## Inference A/B/C
Primary metric AUROC; secondary AP (not trapezoidal PR AUC), Brier, log loss (clip p to [1e-15,1−1e-15] for log loss), diagnostic calibration slope/intercept/CITL, mean predicted risk, counts. Positive AUROC/AP and negative Brier/log loss differences favor first arm; interactions are on metric scale. Fixed 1000 paired patient-cluster bootstrap draws per cohort/lane, same weights for all cells in family; >=900 valid. Ordinary percentile 95% intervals for four metrics. AUROC additionally approximate simultaneous centered max-standardized bootstrap intervals within family, Bonferroni allocation .05/6 across three lanes x two cohorts; SD from draws; upper empirical quantile higher order statistic. Numerically constant contrasts have degenerate intervals. No p-values or post-hoc winner. Adjustment conditional on design, not correction for historical selection. A/B/C expected 72/120/24 contrast rows. Site lane independent descriptive analysis.

## D — heterogeneity
 eICU only; fixed 24h cohort; sites >=100 stays and >=20 events/non-events; suppress if <5 eligible sites. Fixed contrasts: A 24−18 all 3 models; B B−A, C−A, interaction all 3; C LR state/model interaction. Unweighted site median/IQR for AUROC/AP/Brier/log loss, calibration slope and CITL differences. 1000 resamples of sites for descriptive median percentile intervals, not within-site patient uncertainty, not all-hospital generalization or adjusted heterogeneity test. No site IDs, per-site values, subgroup counts or threshold cells; 78 rows. DUA/privacy review before aggregate disclosure.

## Acceptance
Technical PASS requires all prior gates, expected finite output grids, all lanes and manifest hashes. Scientific review must reconcile estimates to cells and inspect both interval types and adverse results. Positive results not required for technical pass. No independent validation, clinical utility or first-in-world claim. Third data deferred, ethics and fee waiver unresolved. No title change.
