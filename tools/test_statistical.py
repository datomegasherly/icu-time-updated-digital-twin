"""Independent, deterministic synthetic regression tests for the archived estimators."""
import sys
from pathlib import Path
import copy
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from threadpoolctl import threadpool_limits

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "tools"), str(root / "extensions/temporal_compatibility"), str(root / "scripts")]
import run_jkms_wave05 as w5
import run_jkms_wave06 as w6
from check_intervals import check

def reject(fn):
    try:
        fn()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Invalid input was accepted")

def independent_auc(y, p):
    diff = p[y == 1, None] - p[y == 0]
    return ((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size

def main():
    rng = np.random.default_rng(712)
    for i in range(100):
        y = np.arange(80) % 2
        p = rng.integers(1, 20, size=80) / 20 if i else np.full(80, .5)
        weights = rng.integers(0, 5, size=80)
        idx = np.repeat(np.arange(80), weights)
        reference = [fn(y[idx], p[idx]) for fn in
                     (roc_auc_score, average_precision_score, brier_score_loss, log_loss)]
        np.testing.assert_allclose(w5.OrderedScores(y, p).metrics(weights), reference,
                                   atol=1e-12, rtol=0)
    reject(lambda: w5.OrderedScores(np.zeros(80), p).metrics(np.ones(80)))
    print("PASS 400 weighted comparisons against repeated observations and single-class rejection")
    ctx, scores = {}, {}
    for j, src in enumerate(("mimic", "eicu")):
        ctx[src, 24] = dict(y=rng.integers(0, 2, 100), groups=np.repeat(np.arange(50), 2),
                            cohort=("internal", "external")[j])
        scores[src] = {k: rng.integers(1, 24, 100) / 25 for k in
                       ("lr_h6","lr_h24","lr_staletrain_h6","lr_staletrain_h24","lr_refit_h6","lr_refit_h24")}
    for wave in (5, 6):
        def run():
            if wave == 5:
                result = w5.lane_inference(ctx, scores, "C", 1000)
                w5.validate_lane("C", result, 1000)
                return result["wave05_c_contrasts"]
            return w6.infer(ctx, scores, "C", 1000)[1]
        rows = run()
        assert rows == run()
        check(rows, 1000)
        bad = copy.deepcopy(rows)
        bad[0]["adjusted_low"], bad[0]["adjusted_high"] = bad[0]["adjusted_high"], bad[0]["adjusted_low"]
        reject(lambda: check(bad, 1000))
        if wave == 5:
            example = w5.lane_inference(ctx, scores, "C", 1000)
            example["wave05_c_contrasts"] = bad
            try:
                w5.validate_lane("C", example, 1000)
            except RuntimeError:
                print("Native validator rejected reversed bounds")
            else:
                print("LIMIT Wave05 native validator accepted reversed adjusted bounds. Supplemental check rejected them.")
        for j, src in enumerate(("mimic","eicu")):
            y = ctx[src, 24]["y"]
            def reference(ix):
                def auc(k):
                    return independent_auc(y[ix], scores[src]["lr_"+k][ix])
                old, new, fresh = auc("h6"), auc("refit_h6"), auc("refit_h24")
                if wave == 5:
                    return [new-old, fresh-new, (fresh-new)-(auc("h24")-old)]
                a,b = auc("staletrain_h6"), auc("staletrain_h24")
                return [a-old, new-a, fresh-b, (fresh-new)-(b-a)]
            obs = np.array(reference(np.arange(100)))
            # Explicitly duplicate both stays of each selected patient.
            gen = np.random.default_rng(2026 + (8500 if wave == 5 else 16000) + 6700 + j)
            ids = gen.integers(50, size=(1000,50))
            # Archived runners sort string cluster labels lexicographically before sampling.
            ids = np.array(sorted(range(50), key=str))[ids]
            draws = np.array([reference(np.column_stack((2*h,2*h+1)).ravel()) for h in ids])
            sd = draws.std(axis=0,ddof=1)
            maxima = np.max(np.abs(draws-obs)/sd,axis=1)
            rank = int(np.ceil(999*(1-.05/(6 if wave == 5 else 4))))
            half = sorted(maxima)[rank]*sd
            expected = np.column_stack((obs,np.percentile(draws,[2.5,97.5],axis=0).T,obs-half,obs+half))
            actual = [[r[k] for k in ("delta","ci_low","ci_high","adjusted_low","adjusted_high")]
                      for r in rows if r["cohort"]==ctx[src,24]["cohort"] and r["metric"]=="auroc"]
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
        print("PASS Wave",wave,"lane C repeated runs and independent paired-cluster AUROC intervals")
    for value in (np.nan, -0.01, 1.01):
        broken = copy.deepcopy(scores)
        broken["mimic"]["lr_h6"][0] = value
        reject(lambda: w6.infer(ctx,broken,"C",20))
    print("PASS Wave06 invalid scores rejected")

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
