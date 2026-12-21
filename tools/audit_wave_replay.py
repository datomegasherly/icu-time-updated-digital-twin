#!/usr/bin/env python3
"""Patient-free post-run acceptance of Wave05/06 aggregates. No clinical DB opened.

Exit 0: byte-identical aggregate replay against pinned historical outputs.
Exit 2: validated replay differs and must be reviewed (not automatically accepted).
Exit 1: structural, provenance or integrity failure.
With no replay directories, only historical evidence is audited.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from check_intervals import check

PIN = {
    5: "6419e2a049635bad576d7e70841b31a77415ce8db65fe114d32791c558764dbf",
    6: "f05b5101df6eefb2302673d56020d830894a0b55783cc178f14e025c24982551",
}
COHORTS = ("internal", "external")
METRICS = ("auroc", "auprc", "brier", "log_loss")
STATES = ("lr", "rf", "xgb")
COUNTS = {"internal": (10256, 148), "external": (116016, 1610)}
LANDMARKS = {"mimic": [(64534,1199),(62715,1043),(58390,927),(51666,808)],
             "eicu": [(158453,2664),(150731,2163),(136928,1876),(116016,1610)]}
PRIOR = {"prior02_sha256":"outputs/jkms_wave02a_20261207-102317.zip",
         "prior03_sha256":"outputs/jkms_wave03_20261207-104532.zip",
         "prior04_sha256":"outputs/jkms_wave04_20261207-111950.zip"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        require(r.fieldnames and len(r.fieldnames) == len(set(r.fieldnames)), f"CSV_HEADER {path.name}")
        rows = list(r)
    require(bool(rows) and all(None not in x and all(v is not None for v in x.values()) for x in rows), f"CSV_SHAPE {path.name}")
    return rows


def lookup(rows, fields, label):
    result = {tuple(r[x] for x in fields): r for r in rows}
    require(len(result) == len(rows), f"DUPLICATE {label}")
    return result


def num(x):
    x = float(x)
    require(math.isfinite(x), "NONFINITE")
    return x


def specs(wave, lane):
    if wave == 5 and lane == "a":
        return {f"{k}_{b}_minus_{a}":{f"{k}_h{b}":1,f"{k}_h{a}":-1}
                for k in STATES for a,b in [(6,12),(12,18),(18,24)]}
    if wave == 5 and lane == "b":
        out = {}
        for k in STATES:
            a,b,c,d = [f"{k}_{s}" for s in ("h6","vital","lab","h24")]
            for key,weights in [("vital_first",{b:1,a:-1}),("lab_first",{c:1,a:-1}),
                    ("vital_after_lab",{d:1,c:-1}),("lab_after_vital",{d:1,b:-1}),
                    ("interaction",{d:1,b:-1,c:-1,a:1})]:
                out[f"{k}_{key}"] = weights
        return out
    if wave == 5 and lane == "c":
        return {"lr_refit_on_stale":{"lr_refit_h6":1,"lr_h6":-1},
                "lr_refresh_with_refit":{"lr_refit_h24":1,"lr_refit_h6":-1},
                "lr_state_model_interaction":{"lr_refit_h24":1,"lr_refit_h6":-1,"lr_h24":-1,"lr_h6":1}}
    if wave == 6 and lane == "b":
        return {f"{k}_{c}":{f"{k}_{late}":1,f"{k}_{early}":-1} for k in STATES
                for c,early,late in [("equal_window","early","late"),("matched_count","early_matched","late_matched")]}
    if wave == 6 and lane == "c":
        return {"lr_target_cohort_change_on_stale":{"lr_staletrain_h6":1,"lr_h6":-1},
                "lr_freshtrain_minus_staletrain_stale":{"lr_refit_h6":1,"lr_staletrain_h6":-1},
                "lr_freshtrain_minus_staletrain_fresh":{"lr_refit_h24":1,"lr_staletrain_h24":-1},
                "lr_matched_training_interaction":{"lr_refit_h24":1,"lr_refit_h6":-1,"lr_staletrain_h24":-1,"lr_staletrain_h6":1}}
    raise ValueError("UNKNOWN_LANE")


def expected_files(wave):
    prefix = f"wave0{wave}"
    files = {"reference_gate.csv","reference_gate_cells.csv",f"{prefix}_cohort_counts.csv"}
    for lane in ("abc" if wave == 5 else "bc"):
        files |= {f"{prefix}_{lane}_metrics.csv",f"{prefix}_{lane}_contrasts.csv"}
    return files | ({"wave05_d_site_distribution.csv","wave05_prior_score_gate.csv","wave05_refit_training.json"}
                    if wave == 5 else {"wave06_window_coverage.csv","wave06_wave05_gate.csv","wave06_training.json"})


def size_gate(folder, filename, count, fields):
    rows = read(folder/filename)
    require(len(rows) == count, f"GATE_COUNT {filename}")
    lookup(rows, fields, filename)
    for r in rows:
        diff = num(r.get("absolute_difference",r.get("max_abs_difference")))
        tol = num(r["tolerance"])
        require(r["status"] == "PASS" and 0 <= diff <= tol, f"GATE_STATUS {filename}")
        if "current" in r:
            require(math.isclose(diff,abs(num(r["current"])-num(r["reference"])),rel_tol=1e-9,abs_tol=1e-12), f"GATE_DELTA {filename}")
    return len(rows)


def validate(folder, wave, base=None, project=None):
    prefix = f"wave0{wave}"
    manifest = folder/"manifest.json"
    if base is None:
        require(digest(manifest) == PIN[wave], "HISTORICAL_MANIFEST_PIN")
    m = json.loads(manifest.read_text(encoding="utf-8"))
    require(m["status"] == f"JKMS_WAVE0{wave}_EXPLORATORY_COMPLETE_REVIEW_REQUIRED", "STATUS")
    require(m["completed_lanes"] == list("ABCD" if wave == 5 else "BC"),"LANES")
    require(m["bootstrap"] == 1000 and m["seed"] == 2026 and m["read_only_db"] is True
            and m["patient_level_export"] is False and m["independent_validation"] is False
            and m["submission_ready"] is False and m["db_content_sha256"] is None, "MANIFEST_SCOPE")
    require(len(m["input_locks"]) == 41, "INPUT_LOCK_COUNT")
    require(wave == 5 or m["prior05_manifest_sha256"] == PIN[5], "WAVE06_PINNED_PRIOR05")
    if base is not None:
        for key in ("runner_sha256","protocol_sha256","input_locks","prior02_sha256","prior03_sha256",
                    "prior04_sha256","db_size_bytes"):
            require(m[key] == base[key], f"REPLAY_PROVENANCE {key}")
    expected = expected_files(wave)
    require(set(m["outputs_sha256"]) == expected, "OUTPUT_MANIFEST_SET")
    require({p.name for p in folder.iterdir()} == expected | {"manifest.json"}, "UNEXPECTED_OUTPUT_ENTRY")
    for name, sha in m["outputs_sha256"].items():
        p = folder/name
        require(p.is_file() and not p.is_symlink() and digest(p) == sha, f"OUTPUT_HASH {name}")
    if project is not None:
        for f, sha in m["input_locks"].items():
            require(not Path(f).is_absolute() and ".." not in Path(f).parts, "LOCK_PATH")
            require(digest(project/f) == sha, f"INPUT_HASH {f}")
        for key, fn in PRIOR.items():
            require(digest(project/fn) == m[key], f"PRIOR_HASH {key}")
        for fn,key in [(f"run_jkms_{prefix}.py","runner_sha256"),(f"JKMS_Wave0{wave}_PROTOCOL.md","protocol_sha256")]:
            require(digest(project/fn) == m[key], f"SOURCE_HASH {fn}")
    r = lookup(read(folder/f"{prefix}_cohort_counts.csv"),("source","landmark_h"),"landmarks")
    require(set(r) == {(s,str(h)) for s in LANDMARKS for h in (6,12,18,24)}, "LANDMARK_GRID")
    for source, values in LANDMARKS.items():
        for h,counts in zip((6,12,18,24),values):
            row=r[source,str(h)]
            require((int(row["n"]),int(row["events"])) == counts,"LANDMARK_COUNTS")
    size_gate(folder,"reference_gate.csv",7,("metric",))
    size_gate(folder,"reference_gate_cells.csv",168,("cohort","model","landmark_h","metric"))
    size_gate(folder,"wave05_prior_score_gate.csv" if wave == 5 else "wave06_wave05_gate.csv",
              68 if wave == 5 else 112,("cohort","score","metric"))
    t=json.loads((folder/("wave05_refit_training.json" if wave == 5 else "wave06_training.json")).read_text())
    require(t["n"] == 41410 and t["events"] == 660 and t["source"] == "MIMIC_DEVELOPMENT_ONLY"
            and (wave == 5 or t["same_training_cohort_and_target"] is True), "TRAINING_SET")
    nmetrics = ncontrasts = 0
    for lane in ("abc" if wave == 5 else "bc"):
        spec=specs(wave,lane)
        names={k for terms in spec.values() for k in terms} | ({"lr_h24"} if wave == 6 and lane == "c" else set())
        l=lookup(read(folder/f"{prefix}_{lane}_metrics.csv"),("cohort","score"),"metrics")
        require(set(l)=={(c,s) for c in COHORTS for s in names},"METRIC_GRID")
        for (c,_),row in l.items():
            require((int(row["n"]),int(row["events"])) == COUNTS[c] and row["landmark_h"]=="24","FIXED_RISK_SET")
            for key in METRICS+("mean_predicted_risk","cal_slope","cal_intercept","calibration_in_large"):
                n=num(row[key])
                if key in ("auroc","auprc","brier","mean_predicted_risk"): require(0 <= n <= 1, "METRIC_RANGE")
                if key=="log_loss":require(n>=0,"METRIC_RANGE")
        rows=read(folder/f"{prefix}_{lane}_contrasts.csv")
        ci=lookup(rows,("cohort","contrast","metric"),"contrast")
        require(set(ci)=={(c,k,m) for c in COHORTS for k in spec for m in METRICS},"CONTRAST_GRID")
        check(rows,1000)
        for (c,k,metric),row in ci.items():
            want=sum(v*num(l[c,s][metric]) for s,v in spec[k].items())
            require(abs(num(row["delta"])-want)<=1e-10,"CONTRAST_RECONCILIATION")
            require(row["adjustment"]== (f"MAX_STANDARDIZED_BOOTSTRAP_BONFERRONI_{6 if wave==5 else 4}_FAMILIES" if metric=="auroc" else "NONE_SECONDARY_EXPLORATORY"),"ADJUSTMENT")
        nmetrics += len(l); ncontrasts += len(ci)
    if wave==5:
        sites=lookup(read(folder/"wave05_d_site_distribution.csv"),("contrast","metric"),"site summary")
        require(len(sites)==78,"SITE_GRID")
        for row in sites.values():
            if row["status"]=="SUPPRESSED":
                require(not row["eligible_sites"] and all(not row[k] for k in ("median","p25","p75","site_median_ci_low","site_median_ci_high")),"SITE_SUPPRESSION")
            else:
                require(row["status"]=="DESCRIPTIVE_SITE_RESAMPLING" and int(float(row["eligible_sites"]))>=5,"SITE_STATUS")
                require(num(row["p25"])<=num(row["median"])<=num(row["p75"]) and num(row["site_median_ci_low"])<=num(row["site_median_ci_high"]),"SITE_INTERVAL")
    else:
        coverage=lookup(read(folder/"wave06_window_coverage.csv"),("cohort","state"),"coverage")
        require(set(coverage)=={(c,s) for c in COHORTS for s in ("early","late","early_matched","late_matched")},"COVERAGE_GRID")
        for (c,s),row in coverage.items():
            require(int(row["n"])==COUNTS[c][0] and num(row["mean_observations_per_stay_variable"])>=0 and 0<=num(row["fraction_stay_variables_observed"])<=1,"COVERAGE_RANGE")
        for c in COHORTS:
            for k in ("mean_observations_per_stay_variable","fraction_stay_variables_observed"):
                require(num(coverage[c,"early_matched"][k])==num(coverage[c,"late_matched"][k]),"MATCHED_COVERAGE")
    return m, {"output_hashes":len(expected),"historical_input_locks":len(m["input_locks"]),
               "metric_rows":nmetrics,"contrast_rows":ncontrasts,"manifest_sha256":digest(manifest)}


def compare(ref, run):
    changed=[k for k,h in ref["outputs_sha256"].items() if run["outputs_sha256"][k]!=h]
    return {"identical":not changed,"changed_files":sorted(changed)}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("reference05","reference06"): ap.add_argument("--"+name,required=True,type=Path)
    for name in ("replay05","replay06","project"): ap.add_argument("--"+name,type=Path)
    args=ap.parse_args(argv)
    try:
        require((args.replay05 is None)==(args.replay06 is None),"PROVIDE_BOTH_REPLAYS")
        result={}
        for wave,old,new in [(5,args.reference05,args.replay05),(6,args.reference06,args.replay06)]:
            m, report=validate(old,wave,project=args.project)
            result[f"wave0{wave}"]={"historical":report}
            if new is not None:
                require(new.resolve()!=old.resolve(),"REPLAY_PATH_EQUALS_REFERENCE")
                current,summary=validate(new,wave,base=m,project=args.project)
                result[f"wave0{wave}"].update(replay=summary,comparison=compare(m,current))
        if args.replay05 is None:
            status="ARCHIVED_AGGREGATE_AUDIT_PASS"
            code=0
        else:
            ok=all(x["comparison"]["identical"] for x in result.values())
            status="REPLAY_AGGREGATES_BYTE_IDENTICAL" if ok else "REPLAY_DRIFT_REVIEW_REQUIRED"
            code=0 if ok else 2
        print(json.dumps({"status":status,"clinical_database_opened":False,"independent_validation":False,
                          "local_input_hashes_checked":args.project is not None,"waves":result},indent=2))
        return code
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print("REPLAY_AUDIT_FAIL:",str(exc),file=sys.stderr)
        return 1

if __name__=="__main__":
    sys.exit(main())
