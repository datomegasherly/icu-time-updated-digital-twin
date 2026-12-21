# Post-run acceptance and release status — 2026-12-21

This is a code-only release candidate; the original archived analysis scripts and protocols are unchanged. The author reported a new clinical Wave05 and Wave06 replay with exit codes 0 and all printed gates passing. Wave06 used the original accepted Wave05 directory as its required prior. New replay output directories were not supplied, so acceptance of the NEW run remains pending. The supplied historical Wave05 and Wave06 aggregate directories were audited separately.

## Evidence
- Historical manifests are pinned to SHA-256 in tools/audit_wave_replay.py.
- 12 Wave05 and 10 Wave06 aggregate hashes verified; 41 historical input locks and 3 prior archive digests matched in the supplied project archive for each wave.
- All 296 contrast rows and 92 model-metric rows reconciled and interval bounds checked; exact fixed evaluation cohort counts maintained.
- Post-run regression suite: 13/13 passed with authorized historical aggregates and temporary mutations. Historical/archive audit and regression are not new clinical runs.
- Repository static audit: 60 locked source files and 7 Stage8F source gates verified; extension hashes matched. Stage8C/8D synthetic checks ran successfully.
- Public temporal/statistical synthetic tests were attempted; this environment is missing XGBoost and DuckDB. Run in the original compatible authors' environment or the documented synthetic environment before accepting the public release. Do not claim these tests passed here.
- Clinical database not opened; no patient records/scored rows/fitted models copied into the release. No external-site validation results or new clinical experiments.

## Closure decision
Current status: historical aggregate audit PASS, new replay acceptance PENDING, full synthetic test suite PENDING (missing dependencies), publication candidate NOT RELEASED. This is not a claim of dataset identity or independent confirmation. The replay gate compares byte-identical aggregate outputs rather than accepting arbitrary tolerance changes. A different aggregate output may be scientifically legitimate; exit 2 requires review instead of automatic rejection of the research. The locked Stage8F future plan specifies integrated-minus-lab-only AUROC at 24 hours and [t,t+24h); the retrospective Wave05/06 target uses (t,t+24h]. Preserve the historical plan, explicitly version any amendment to endpoint or primary estimand before inspecting SICdb/HiRID results, and distinguish primary confirmation from secondary exploratory analyses.
