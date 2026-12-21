# Temporal state–model compatibility: Wave02–06 extension source

This directory preserves original source bytes of retrospective analysis extensions supporting the manuscript *Temporal State–Model Compatibility in ICU Mortality Prediction*. Wave05 and Wave06 implement fixed hour-24 state comparisons, modality refresh, matched-duration/count windows, and matched-training logistic regression. Legacy jkms filenames and original protocol titles are retained to preserve dated analysis and hash locks; they do not indicate the current journal submission.

## Scope and limits
- Nine Python source files and two dated protocol documents; SHA-256 manifest provided. Python AST parsing and source/protocol hash cross-checks passed during packaging. No clinical or synthetic execution was performed during packaging.
- This is source availability, not an independently reproduced result or a standalone clinical-data release. Runners intentionally fail closed if historical files, manifests and prior-output hashes differ.
- Historical stages and mapping code are in the original repository scripts/ directory. The runtime expects a separately authorized private project root containing historical modules, mappings, aggregate reference outputs and exact prior Wave02–05 archives. Preserve file bytes, original names and original layout when staging there.
- The original Wave05 and Wave06 self-tests require private prior archives. The public test in tools/test_temporal.py uses synthetic fixtures and the same inference functions. Wave02 supplies a standalone synthetic fixture.
- No clinical records, identifiers, predictions, fitted objects, DB files, prior archives, or credentials are included. Do not add the entire private project or such materials to Git. Authors must confirm applicable data-use and licensing compliance before public release.
- Article results are archived and eICU is exploratory, not independent post-selection validation. SICdb and HiRID were not analyzed.

## Private execution (credentialed researchers only)
Use the original authorized research environment and exact prior outputs. Stage the contents of scripts/ and the nine extension Python files and two protocols together at the private project root. Preserve bytes and filenames. Run the commands from that directory. Never overwrite an existing research workspace. Wave06 requires the exact accepted Wave05 manifest and output directory. A new run can differ even with identical parameters. Review each runner's --help and dated protocol. Command templates (not executed here):

    python run_jkms_wave05.py --project PRIVATE_ROOT --db PRIVATE_DB --prior02 PRIVATE_WAVE02_ZIP --prior03 PRIVATE_WAVE03_ZIP --prior04 PRIVATE_WAVE04_ZIP --out PRIVATE_WAVE05_OUT --threads 4 --bootstrap 1000
    python run_jkms_wave06.py --project PRIVATE_ROOT --db PRIVATE_DB --prior02 PRIVATE_WAVE02_ZIP --prior03 PRIVATE_WAVE03_ZIP --prior04 PRIVATE_WAVE04_ZIP --prior05 PRIVATE_WAVE05_DIR --out PRIVATE_WAVE06_OUT --threads 2 --bootstrap 1000

Run the original preflight/tests in the authorized environment before clinical execution. SHA256SUMS.txt records source bytes; directory-level .gitattributes disables text conversion for hash-locked source and protocols.
