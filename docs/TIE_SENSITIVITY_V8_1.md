# V8.1 timestamp-tie sensitivity and release synchronization

30 December 2026. This source snapshot adds the exact V8.1 runner to the
historical public code baseline (commit ff2b916537947d973a8c479a641fd24cf564b0c4).
The runner was executed by the study author on 21 December 2026, not by this
release packager. No historical scientific source or protocol was modified.

## Scientific scope

The focused exploratory sensitivity compares maximum, minimum and arithmetic
mean of eligible values at the latest measurement timestamp, preserving all
other features and labels, under the conservative availability proxy. Logistic
regression is refitted for each policy using MIMIC-IV development data. Analyses
cover rolling 6- and 24-hour integrated versus laboratory-only models, fixed
hour-24 cumulative refresh and the matched-training interaction. The analysis
does not address random forests, XGBoost, other clocks or matched-count window
selection. It is not an equivalence test, independent external validation,
or prospective clinical validation.

## Evidence status

- Historical Wave05/06 aggregate replay: the author reported exit 0; later
  aggregate readback was accepted as byte-identical by the post-run gate.
- Owner temporal/statistical regression tests: exit 0; 13/13 synthetic
  checks passed. The archived Wave05 validator accepts a deliberately reversed
  adjusted interval; the supplemental check rejects it. Preserve that limitation.
- V8.1: owner exit 0 after V8 failed its baseline gate. The accepted aggregate
  audit checked 132 baseline references, 40 alignment checks, 60 metric rows
  and 30 contrasts, with 300 valid paired patient-cluster bootstrap draws per
  contrast. These are historical owner-run estimates, not independently
  reconstructed patient-level results.
- V8.1 runner SHA-256:
  f97a491ccfeaaa49edbb41f6d310fcb82a611e00120ab1352d13b0bd0cb5243f.
  Its six repository-resolvable source locks match the historical files.
  Private input/output hashes remain part of the run contract but the files
  themselves are not distributed. The database byte size was checked by the
  owner; full database identity was not independently established.

This note supersedes the pending statuses in the dated post-run note and
earlier release metadata. The original source hashes, protocols and historical
notes are retained. The full inventory hash audit is a static release check,
not clinical-data verification. It excludes the manifest's self-hash.

## Authorized local replay only

The original author environment used Python 3.14.3 and the dependency versions
in the runner's ENV constant (including DuckDB 2.0.0). The runner expects the
original flat, private project root: the six locked source/configuration
files at their original relative paths, the original locked aggregate outputs
and manifests, and the authorized local database. It checks those locks and
rejects incompatible environments. It does not rebuild the private project from
this repository or execute Wave05/06 again.

From this repository, the command is:

```console
python -B extensions/tie_sensitivity/icu_tie_sensitivity_v8_1.py --project PRIVATE_PROJECT --db PRIVATE_DB --out NEW_PRIVATE_OUTPUT
```

Use a new output directory outside the repository. Never publish the database,
patient-level rows, scores, models, private output archives or credentials.
Follow the applicable dataset agreements; source distribution does not grant
data access. No rerun is needed merely to verify this source release.

## Release integrity

Run `python -B tools/verify_release.py` on the exported snapshot. For a local
Git candidate, `python -B tools/verify_release.py --staged` checks the complete
index against the verified worktree, including exact committed bytes and paths.
The optional `--stage` mode explicitly stages only the manifest-listed files
and renormalizes the two Git attribute files to preserve the historical LF
hash. It is intended for an author-reviewed candidate in a clean checkout,
not an unrelated working tree. It does not commit or push.
