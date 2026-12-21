"""Public synthetic integration tests. No study database or prior archives required."""
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Enable Python assertions for the archived self-tests")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "extensions" / "temporal_compatibility"
sys.path[:0] = [str(EXT), str(ROOT / "scripts")]

sys.path.insert(0, str(ROOT / "tools"))
from check_intervals import check
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss
import selftest_wave02 as synthetic
import run_wave02 as base
import run_jkms_wave05 as wave5
import run_jkms_wave06 as wave6


def main():
    for filename, digest in base.LOCKS.items():
        if "/" not in filename:
            assert base.sha(ROOT / "scripts" / filename) == digest, filename
    for module in (wave5, wave6):
        assert base.sha(EXT / module.PROTOCOL) == module.PROTOCOL_SHA
    assert base.sha(EXT / "run_jkms_wave05.py") == wave6.W05_RUNNER
    wave6.sql_preflight()
    print("PASS source dependencies, protocols and SQL window boundaries")
    y = np.array([0, 1, 1, 0, 1, 0])
    pred = np.array([.12, .12, .5, .5, .9, .9])
    expected = [metric(y, pred) for metric in
                (roc_auc_score, average_precision_score, brier_score_loss, log_loss)]
    np.testing.assert_allclose(list(wave5.point(y, pred).values()), expected)
    synthetic.run()
    data = synthetic.fixture()
    train, y6, ctx, _ = base.prepare(data)
    scores, _ = wave5.scores24(data, train, y6, ctx)
    draws = 20
    total = 0
    for lane in "ABC":
        result = wave5.lane_inference(ctx, scores, lane, draws)
        wave5.validate_lane(lane, result, draws)
        check(result[f"wave05_{lane.lower()}_contrasts"], draws)
        total += len(result[f"wave05_{lane.lower()}_contrasts"])
    wave5.validate_lane("D", wave5.site_lane(data, ctx, scores, draws), draws)
    assert total == 216
    models, fresh, stale, info = wave6.fit_base(data, train, y6)
    assert info["same_training_cohort_and_target"]
    matched = wave6.base_scores(data, ctx, models, fresh, stale)
    rng = np.random.default_rng(2026)
    # Synthetic scores isolate inference. SQL window extraction is tested above.
    windows = {src: {f"{model}_{tag}": rng.uniform(.01, .9, len(ctx[src, 24]["y"]))
                     for model in wave5.MODELS for tag in wave6.TAGS} for src in data}
    for lane, values, expected_count in (("B", windows, 48), ("C", matched, 32)):
        metrics, contrasts = wave6.infer(ctx, values, lane, draws)
        check(contrasts, draws)
        assert len(contrasts) == expected_count
        assert all(row["valid_replicates"] == draws for row in contrasts)
        total += len(contrasts)
        try:
            wave6.validate(lane, metrics, contrasts[:-1], draws)
        except RuntimeError:
            pass
        else:
            raise AssertionError("Incomplete contrast grid accepted")
    assert total == 296
    print("PASS tied scores, Wave05 and Wave06 synthetic checks, 296 contrast rows")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
