"""Additional integrity checks for Wave05 and Wave06 contrast tables."""
import math

def check(rows, draws):
    if not rows:
        raise ValueError("Empty contrast table")
    for row in rows:
        count = float(row["valid_replicates"])
        point, low, high = (float(row[k]) for k in ("delta", "ci_low", "ci_high"))
        if not count.is_integer() or not .9*draws <= count <= draws:
            raise ValueError("Invalid bootstrap count")
        if not all(map(math.isfinite, (point, low, high))) or low > high:
            raise ValueError("Invalid ordinary interval or estimate")
        if row["metric"] == "auroc":
            left, right = float(row["adjusted_low"]), float(row["adjusted_high"])
            if not math.isfinite(left) or not math.isfinite(right) or not left <= point <= right:
                raise ValueError("Invalid adjusted AUROC interval")


if __name__ == "__main__":
    import argparse
    import csv
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Check archived aggregate interval bounds locally.")
    parser.add_argument("wave05", type=Path)
    parser.add_argument("wave06", type=Path)
    args = parser.parse_args()
    for folder, name, counts in [(args.wave05, "wave05", {"a":72,"b":120,"c":24}),
                                 (args.wave06, "wave06", {"b":48,"c":32})]:
        for lane, size in counts.items():
            path = folder / f"{name}_{lane}_contrasts.csv"
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            keys = {(r["cohort"], r["contrast"], r["metric"]) for r in rows}
            if len(rows) != size or len(keys) != size:
                raise ValueError("Incomplete or duplicate grid")
            for cohort in ("internal","external"):
                for metric in ("auroc","auprc","brier","log_loss"):
                    if sum(c == cohort and m == metric for c, _, m in keys) != size // 8:
                        raise ValueError("Unexpected cohort or metric counts")
            check(rows, 1000)
            print("PASS", path.name, len(rows))
