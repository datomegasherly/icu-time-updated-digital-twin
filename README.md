# Temporal Compatibility for ICU Mortality Prediction: A Digital Twin Surrogate

Research software accompanying the manuscript by Majid Salehi and M. J. Tarokh.

The study asks whether refreshing a patient's measurements changes discrimination differently for models trained on early and updated histories. The matched experiment trains two logistic regression pipelines on the same hour-24 development stays and ICU mortality labels. Each receives both hour-6 and hour-24 histories at evaluation. The fixed outcome is ICU death in (24, 48] hours.

MIMIC-IV supplies development and internal evaluation data. Earlier eICU-CRD inspection influenced feature selection, so cross-database results are exploratory. No SICdb or HiRID results are included. This retrospective predictive digital twin surrogate has no validated clinical use.

## Run the public checks

From the repository root, use a fresh Python 3.12 environment. The integrity check uses the standard library. The remaining commands exercise synthetic fixtures only.

```console
python -B tools/verify_release.py
python -m pip install -r requirements-synthetic.txt
python -B tools/smoke_test.py
python -B tools/test_temporal.py
python -B tools/test_statistical.py
```

The synthetic environment records the direct packages tested on Linux. For other platforms use [requirements.txt](requirements.txt) in a separate environment if the CPU-only XGBoost wheel is unavailable. The historical Windows smoke-test file covers the earlier code only. The archived analysis enforces its own package and input fingerprints.

## Navigate the analysis

| Manuscript component | Source |
| --- | --- |
| Cohort, harmonization, rolling landmarks and timing sensitivity | [Historical pipeline](docs/PIPELINE.md) and [scripts](scripts/) |
| Model benchmarks, calibration, refits and APACHE comparisons | [Wave02–04](extensions/temporal_compatibility/) |
| Cumulative history, modality refresh and original refit, Table X | [Wave05](extensions/temporal_compatibility/run_jkms_wave05.py) |
| Equal windows, count matching and matched training, Tables XI–XII | [Wave06](extensions/temporal_compatibility/run_jkms_wave06.py) |
| Focused timestamp-tie sensitivity (V8.1) | [Tie sensitivity](extensions/tie_sensitivity/icu_tie_sensitivity_v8_1.py) and [scope](docs/TIE_SENSITIVITY_V8_1.md) |

The rolling endpoint uses (t, t + 24 h]. The older Stage 8F plan used a different boundary convention. See [pipeline notes](docs/PIPELINE.md). The matched windows use later coverage and cannot serve as prospective hour-6 forecasts.

## Data and replication limits

See [access requirements](docs/DATA_ACCESS.md) and [extension instructions](extensions/temporal_compatibility/README.md). Clinical replay requires credentialed data, private historical outputs and the accepted execution environment. Source files alone cannot reconstruct the archived runs. The synthetic checks exercise code paths without validating clinical estimates. Earlier Stage 7 comparisons showed numerical drift across runs.

Keep patient records, derived rows, scores, fitted models, private archives and credentials outside the repository. The [MIT license](LICENSE) covers software. Dataset agreements govern access to source records. Cite the software using [CITATION.cff](CITATION.cff) and cite the data sources separately. Dated status notes refer to earlier releases; the [synchronization note](docs/TIE_SENSITIVITY_V8_1.md) records later audited evidence and supersedes earlier pending statuses without modifying historical analysis files.

## Statistical regression checks

The statistical test compares weighted scores with scikit-learn on explicitly repeated observations. For the two training-state analyses it independently evaluates AUROC by counting positive–negative pairs, then resamples synthetic patient clusters 1,000 times using the archived ordering and seeds. It checks ordinary and adjusted bounds and deterministic replay.

The archived Wave05 validator accepts reversed adjusted bounds. The public tests apply an additional check without changing the locked runners. After a private run, apply this extra check to the two aggregate output directories before interpreting results.

```console
python -B tools/check_intervals.py PRIVATE_WAVE05_OUT PRIVATE_WAVE06_OUT
```

The check covers counts, duplicate keys, finite estimates, ordered bounds and containment of the AUROC estimate within its adjusted interval. It cannot establish the correctness of the original clinical inputs or resampling.

## Final historical replay acceptance (2026-12-21)

The post-run gate validates the pinned historical Wave05/06 manifests, their output hashes, fixed risk sets, metric and contrast grids, arithmetic reconciliation, adjusted intervals and reference scores. It optionally verifies private input/source hashes and prior archives. Run it against the original archived directories and the NEW replay directories from the authorized local environment, never against the clinical database itself.

```console
python -B tools/audit_wave_replay.py --project PRIVATE_PROJECT --reference05 ORIGINAL_WAVE05 --reference06 ORIGINAL_WAVE06 --replay05 NEW_WAVE05 --replay06 NEW_WAVE06
python -B tools/test_wave_replay_gate.py --reference05 ORIGINAL_WAVE05 --reference06 ORIGINAL_WAVE06
```

Exit 0 for byte-identical aggregate outputs (or historical-only audit if replay arguments omitted), 2 for validated but differing aggregate outputs requiring review, and 1 for an integrity failure. Neither an exit 0 nor a clinical runner's exit 0 alone certifies independent external validation, dataset identity, or readiness for submission. The Wave06 replay intentionally uses the ORIGINAL pinned Wave05 as its prior, not the newly generated Wave05. Keep the archived runners, protocols and inputs unchanged.

See the [historical acceptance note](docs/POSTRUN_ACCEPTANCE_20261221.md) and the [later synchronization note](docs/TIE_SENSITIVITY_V8_1.md). Do not publish private run directories, derived patient rows, fitted objects, certificates or the reference PDF bundle.
