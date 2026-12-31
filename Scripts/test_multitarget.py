#!/usr/bin/env python3
"""Synthetic-only tests. Use --compare to exercise the complete v2.0 pipeline."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = "61a12c5085b8d762d71bd42353f6b6ee38d498fa"
NAMES = ["signal", "large", "noise"]


def fixture(root):
    """Generate all data in an isolated system temporary directory."""
    rng = np.random.default_rng(777)
    n = 192 + 41 + 41
    z = rng.standard_normal((n, 12))
    y = np.column_stack([
        2 + z[:, 0] + 0.12 * rng.normal(size=n),
        500 + 100 * (z[:, 1] + 0.5 * rng.normal(size=n)),
        0.01 * rng.normal(size=n),
    ])
    label = root / "subjects/fsaverage/label"
    label.mkdir(parents=True)
    for hemi in ("lh", "rh"):
        (label / f"{hemi}.cortex.label").write_text(
            "#!ascii\n125\n" + "".join(f"{i} 0 0 0 0\n" for i in range(125)))
    standard = root / "data/standard"
    standard.mkdir(parents=True)
    mask = nib.Nifti1Image(np.ones((5, 5, 10), dtype="f"), np.eye(4))
    nib.save(mask, standard / "MNI152_T1_2mm_brain_mask.nii.gz")
    splits = {"train": slice(0, 192), "validation": slice(192, 233),
              "test": slice(233, 274)}
    for split, idx in splits.items():
        stem = "training" if split == "train" else split
        np.savetxt(root / f"nIDP_CDRSB_matrix_{stem}.csv", y[idx], delimiter=",")
    for mod in ("CT", "TAU", "PSA", "GM", "AMY"):
        x = z @ rng.normal(size=(12, 250)) / np.sqrt(12)
        x += 0.45 * rng.normal(size=x.shape)
        for split, idx in splits.items():
            folder = root / "all" / f"{mod}_{split}"
            folder.mkdir(parents=True)
            if split != "test":
                view = root / "view"
                view.mkdir(exist_ok=True)
                (view / folder.name).symlink_to(folder, target_is_directory=True)
            data = x[idx].T.astype("f")
            if mod in ("CT", "PSA"):
                for hemi, part in zip(("lh", "rh"), np.split(data, 2)):
                    padded = np.pad(part, ((0, 1), (0, 0)))[:, None, None, :]
                    nib.save(nib.MGHImage(padded, np.eye(4)), folder / f"{hemi}.mgh")
            else:
                volume = data.reshape(5, 5, 10, -1, order="F")
                nib.save(nib.Nifti1Image(volume, np.eye(4)), folder / "image.nii.gz")
    return y


def invoke(root, script, *args):
    env = dict(os.environ, FSLDIR=str(root), FREESURFER_HOME=str(root),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1",
               TMPDIR=str(root), PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                          env=env, capture_output=True, text=True, cwd=root)
    if proc.returncode:
        raise RuntimeError(proc.stdout[-900:] + proc.stderr[-1500:])
    return proc


def baseline(root):
    original = root / "baseline"
    original.mkdir()
    for name in ("run_end_to_end.py", "run_nested_cv.py", "run_loss_ablation.py",
                 "sbf_utils.py", "evaluate_locked_test.py"):
        (original / name).write_bytes(subprocess.check_output(
            ["git", "show", f"{BASE}:Scripts/{name}"], cwd=HERE))
    return original


def train(root, scripts, run, *flags, number=3, seed=777):
    out = root / run / f"results/round{number}_seed{seed}"
    proc = invoke(root, scripts / "run_end_to_end.py", "--round", number, "--seed", seed,
                  "--input-view", root / "view", "--output", out,
                  "--target-train", root / "nIDP_CDRSB_matrix_training.csv",
                  "--target-validation", root / "nIDP_CDRSB_matrix_validation.csv",
                  *flags)
    if run == "default":
        assert "unused" in proc.stderr.lower()
    return out

def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def synthetic_evaluation(root, scripts, run, number, *flags):
    invoke(root, scripts / "evaluate_locked_test.py", "--root", root / run,
           "--round", number, "--input-view", root / "all", "--target-root", root, *flags)


def compare_single(root, old_scripts, old, new):
    import torch
    differences = {}
    with np.load(old / "selected_results.npz") as a, np.load(new / "selected_results.npz") as b:
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
            differences[key] = float(np.max(abs(a[key] - b[key])))
    for file in ("selected_model_state.pth", "selected_uncertainty_state.pth"):
        a, b = [torch.load(directory / file, weights_only=True, map_location="cpu")
                for directory in (old, new)]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    results = [read(directory / "results.json") for directory in (old, new)]
    for key in ("selected_result", "selected_epoch"):
        assert results[0][key] == results[1][key]
    assert rows(old / "training_loss_history.csv") == rows(new / "training_loss_history.csv")
    for scripts, run in ((old_scripts, "old"), (HERE, "default")):
        # Isolated evaluator regression only. The full multi-run test uses real validation.
        (root / run / "_TEN_ROUNDS_VALIDATED").write_text("synthetic fixture only")
        synthetic_evaluation(root, scripts, run, 3)
    evals = [root / run / "test_evaluation/round3_seed777" for run in ("old", "default")]
    assert (evals[0] / "pred_test.csv").read_bytes() == (evals[1] / "pred_test.csv").read_bytes()
    assert read(evals[0] / "test_evaluation.json")["test_metrics"] == read(
        evals[1] / "test_evaluation.json")["test_metrics"]
    print("Single-target baseline and branch (epoch, validation R2, test R2):",
          [(r["selected_epoch"], r["selected_result"]["validation_prediction"]["r2_conventional"],
            read(p / "test_evaluation.json")["test_metrics"]["r2_conventional"])
           for r, p in zip(results, evals)], flush=True)
    return differences


def score_checks(directory, y):
    import target_utils as targets
    from scipy.stats import pearsonr
    cfg = read(directory / "configuration.json")
    result = read(directory / "results.json")
    assert cfg["target_schema"] == targets.schema(3, "all", ",".join(NAMES))
    with np.load(directory / "selected_results.npz") as data:
        assert data["target_names"].tolist() == NAMES
        assert data["prediction_weights"].shape == (50, 3)
        assert data["prediction_validation"].shape == (41, 3)
        val = data["prediction_validation"]
        latent = data["latent_train"]
    history = rows(directory / "target_epoch_metrics.csv")
    assert len(history) == 121 * len(NAMES)
    accepted = []
    for epoch in range(121):
        batch = history[epoch * 3:(epoch + 1) * 3]
        assert [d["target"] for d in batch] == NAMES
        if epoch >= 10 and all(d["gate_prediction_in_training_derived_range"] == "True"
                              for d in batch) and any(d["target_gate_pass"] == "True" for d in batch):
            accepted.append((np.mean([float(d["validation_r2_conventional"]) for d in batch]),
                             -epoch))
    score, negative_epoch = max(accepted)
    assert -negative_epoch == result["selected_epoch"] and score == result["selection_score"]
    correlations = rows(directory / "loading_target_correlations.csv")
    assert len(correlations) == 150
    for i, name in enumerate(NAMES):
        target = y[192:233, i].astype("f").astype(float)
        expected = 1 - np.sum((target - val[:, i])**2) / np.sum((target - target.mean())**2)
        metrics = result["selected_result"]["validation_prediction"][name]
        np.testing.assert_allclose(metrics["r2_conventional"], expected, atol=1e-6)
        for j in range(50):
            entry = correlations[i * 50 + j]
            assert entry["target"] == name and int(entry["component"]) == j + 1
            np.testing.assert_allclose(float(entry["r"]), pearsonr(
                latent[:, j], y[:192, i].astype("f")).statistic, atol=1e-6)
    # For contrast only, replay the untouched baseline function on the same predictions.
    norm = cfg["target_normalization"]
    mean, sd = (np.asarray(norm[k], dtype="f") for k in ("mean", "sd"))
    observed = (y[192:233].astype("f") - mean) / sd * sd + mean
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "old_metrics", directory.parents[2] / "baseline/run_loss_ablation.py")
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    return legacy.prediction_metrics(observed, val)


def exercise_projection(root, multi):
    paths = []
    for i, mod in enumerate(("ct", "tau", "psa", "gm", "amy")):
        path = root / f"{mod}.npy"
        np.save(path, np.random.default_rng(777 + i).normal(size=(41, 250)).astype("f"))
        paths.extend(["--" + mod, path])
    out = root / "projected"
    invoke(root, HERE / "project_external_cohort.py", "--bundle-dir", multi,
           "--output", out, *paths)
    predictions = rows(out / "predictions.csv")
    assert len(predictions) == 41 and list(predictions[0]) == NAMES


def dense_coefficients(root):
    """Independent positive control for CV, with shared feature support across rows."""
    rng = np.random.default_rng(777)
    z = rng.normal(size=(274, 12))
    out = root / "dense"
    (out / "coefficient_diagnostics").mkdir(parents=True)
    (out / "dictionary_artifacts").mkdir()
    for i in range(5):
        a = z[:233] @ rng.normal(size=(12, 250)) / np.sqrt(12)
        a += rng.normal(scale=.45, size=a.shape)
        np.savez(out / f"coefficient_diagnostics/modality_{i}_raw_coefficients.npz",
                 train=a[:192], validation=a[192:])
        np.savez(out / f"dictionary_artifacts/modality_{i}_coefficient_normalization.npz",
                 mean=a[:192].mean(0), sd=a[:192].std(0), active=np.ones(250, bool))
    return out


def check_mismatch(root, multi):
    trial = root / "mismatch"
    (trial / "results").mkdir(parents=True)
    (trial / "results" / multi.name).symlink_to(multi, target_is_directory=True)
    (trial / "_TEN_ROUNDS_VALIDATED").write_text("synthetic rejection fixture only")
    try:
        synthetic_evaluation(root, HERE, "mismatch", 3, "--target-columns", "1,0,2",
                             "--target-names", ",".join(NAMES))
    except RuntimeError as exc:
        assert "Test column order or names differ" in str(exc), str(exc)
    else:
        raise AssertionError("Evaluation accepted a mismatched column order")
    assert not list(trial.glob("test_evaluation/*/pred_test.csv"))


def exercise_diagnostics(root, multi, flags):
    args = ["--adni-root", multi, "--target-train", root / "nIDP_CDRSB_matrix_training.csv",
            "--target-validation", root / "nIDP_CDRSB_matrix_validation.csv",
            "--seed", 777, *flags]
    invoke(root, HERE / "run_loss_ablation.py", "--mode", "adni", "--condition",
           "freeze_auto", "--frozen-utils", HERE / "sbf_utils.py",
           "--max-epoch", 2, "--output", root / "ablation", *args)
    assert len(rows(root / "ablation/target_epoch_metrics.csv")) == 9
    # Small images with 250 atoms can yield singleton-support training
    # coefficients. Use a separate dense fixture to test successful CV.
    args[1] = dense_coefficients(root)
    invoke(root, HERE / "run_nested_cv.py", "--round", 3, "--output", root / "nested", *args)
    nested = read(root / "nested/results.json")
    assert list(nested["external_validation_prediction_single_evaluation"]) == NAMES


def compare(root, ten=False):
    y = fixture(root)
    old_scripts = baseline(root)
    old = train(root, old_scripts, "old")
    new = train(root, HERE, "default")
    diff = compare_single(root, old_scripts, old, new)
    print("Exact single-target match", diff, flush=True)
    flags = ["--target-columns", "all", "--target-names", ",".join(NAMES)]
    multi = train(root, HERE, "multi", *flags)
    pooled = score_checks(multi, y)
    print("Three targets PASS. Original pooled metric", pooled["r2_conventional"], flush=True)
    check_mismatch(root, multi)
    exercise_projection(root, multi)
    exercise_diagnostics(root, multi, flags)
    print("Projection and diagnostic scripts PASS", flush=True)
    if ten:
        from validate_and_summarize import SEEDS
        for number, seed in enumerate(SEEDS, 1):
            if number != 3:
                train(root, HERE, "multi", *flags, number=number, seed=seed)
            print("Synthetic training round", number, "PASS", flush=True)
        invoke(root, HERE / "validate_and_summarize.py", root / "multi")
        for number in range(1, 11):
            synthetic_evaluation(root, HERE, "multi", number, *flags)
        invoke(root, HERE / "summarize_locked_test.py", root / "multi")
        summary = read(root / "multi/test_evaluation/summary/summary.json")
        assert len(summary["rows"]) == 30 and list(summary["aggregate"]) == NAMES
        for name in NAMES:
            values = [r["test_r2_conventional"] for r in summary["rows"] if r["target"] == name]
            assert np.mean(values) == summary["aggregate"][name]["test_r2_conventional"]["mean"]
        print("All ten synthetic rounds and per-target summaries PASS", flush=True)
    return pooled


class MultiTargetTests(unittest.TestCase):
    def test_training_batches(self):
        import torch
        from torch.utils.data import DataLoader
        from sbf_utils import training_loader

        def trace(factory, n, size, explicit):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(13)
                gen = torch.Generator().manual_seed(42) if explicit else None
                loader = factory(range(n), batch_size=size, generator=gen)
                epochs = []
                for _ in range(4):
                    batches = [batch.tolist() for batch in loader]
                    self.assertEqual(len(batches), len(loader))
                    order = [i for batch in batches for i in batch]
                    self.assertEqual(sorted(order), list(range(n)))
                    epochs.append((list(map(len, batches)), order,
                                   torch.rand(3).tolist(), torch.rand(3, generator=gen).tolist()))
                return epochs

        def reference(dataset, **kwargs):
            return DataLoader(dataset, shuffle=True, **kwargs)

        for n, size, expected in [
            (65, 32, [32, 17, 16]), (33, 32, [17, 16]), (7, 3, [3, 2, 2]),
            (9, 4, [4, 3, 2]), (2, 32, [2]), (32, 32, [32]),
            (64, 32, [32, 32]), (66, 32, [32, 32, 2]), (6, 2, [2, 2, 2]),
        ]:
            for explicit in (False, True):
                with self.subTest(n=n, size=size, explicit=explicit):
                    old = trace(reference, n, size, explicit)
                    new = trace(training_loader, n, size, explicit)
                    for before, after in zip(old, new):
                        self.assertEqual(after[0], expected)
                        self.assertEqual(len(before[0]), len(after[0]))
                        self.assertEqual(before[1:], after[1:])

    def test_impossible_training_batches(self):
        from sbf_utils import training_loader
        for n, size, message in [
            (0, 32, "two training examples"), (1, 32, "two training examples"),
            (8, 0, "at least 2"), (8, 1, "at least 2"), (5, 2, "split into pairs"),
        ]:
            with self.subTest(n=n, size=size), self.assertRaisesRegex(ValueError, message):
                training_loader(range(n), size)

    def test_batchnorm_training_updates_each_output(self):
        import torch
        import sbf_utils as sbf

        for targets in (1, 2):
            with self.subTest(targets=targets), torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                x = [torch.randn(65, 8)]
                y = torch.randn(65, targets)
                dataset = sbf.load_Multimodal_data(x, y)
                loader = sbf.training_loader(dataset, 32)
                model = sbf.SupervisedFLICAmodel([8], 50, targets, device="cpu")
                model.train()
                loss = sbf.loss_SuperBigFLICA_regression(
                    targets, 1, len(dataset), device="cpu", auto_weight=[0] * 4)
                optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=len(loader))
                for batch, labels in loader:
                    optimizer.zero_grad(set_to_none=True)
                    before = model.weight_pred.detach().clone()
                    recon, spatial, latent, pred, weights = model(batch)
                    self.assertEqual(pred.shape, labels.shape)
                    total, _, _, prediction_loss, _ = loss(
                        recon, batch, spatial, pred, labels, weights, latent)
                    # Isolate prediction gradients so regularization cannot mask a dead output.
                    grad, = torch.autograd.grad(prediction_loss, weights, retain_graph=True)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue((grad.abs().sum(dim=0) > 0).all())
                    total.backward()
                    optimizer.step()
                    scheduler.step()
                    change = (weights.detach() - before).abs().sum(dim=0)
                    self.assertTrue(torch.isfinite(change).all())
                    self.assertTrue((change > 0).all())
                self.assertEqual(model.batch_norm.num_batches_tracked.item(), 3)
                self.assertEqual(scheduler.last_epoch, 3)

    def test_columns(self):
        import io
        import target_utils as t
        table = "1,2,3\n4,5,6\n"
        with self.assertWarnsRegex(UserWarning, r"unused.*\[1, 2\]"):
            default, _ = t.read_targets(io.StringIO(table), 2)
        np.testing.assert_array_equal(default, [[1], [4]])
        with self.assertWarnsRegex(UserWarning, "unused"):
            values, spec = t.read_targets(io.StringIO(table), 2, "2,0", "third,first")
        np.testing.assert_array_equal(values, [[3, 1], [6, 4]])
        for args in (("3", None), ("1,1", None), ("-1", None), ("0", ""),
                     ("0,1", "x,x"), ("all", "a,b"), ("", None)):
            with self.assertRaises(ValueError):
                t.schema(3, *args)
        with self.assertRaises(ValueError):
            t.read_targets(io.StringIO("2,1\n4,5"), expected=spec)
        with self.assertRaises(ValueError):
            t.read_targets(io.StringIO("2,nan\n4,5"), columns="all")
        t.verify_declaration(spec, "2,0", "third,first")
        for args in ((None, None), ("0,2", "third,first"), ("2,0", "first,third")):
            with self.assertRaises(ValueError):
                t.verify_declaration(spec, *args)

    def test_constant_target_preflight(self):
        from unittest.mock import patch
        import run_end_to_end as workflow
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / "train.csv", root / "validation.csv"]
            for split in (0, 1):
                for multi in (False, True):
                    with self.subTest(split=split, multi=multi):
                        column = 2 if multi else 0
                        name = "third" if multi else "only"
                        for j, n in enumerate((192, 41)):
                            data = np.arange(n * 3 if multi else n).reshape(n, -1)
                            if j == split:
                                data[:, column] = 7
                            np.savetxt(files[j], data, delimiter=",")
                        args = argparse.Namespace(
                            output=root / f"out_{split}_{multi}",
                            target_train=files[0], target_validation=files[1],
                            target_columns="0,2" if multi else "0",
                            target_names="first,third" if multi else name)
                        with patch.object(workflow, "prepare_dictionary_data") as images, \
                                patch.object(workflow, "fresh_dictionary_stage") as learn, \
                                self.assertRaises(ValueError) as error:
                            workflow.run(args)
                        self.assertIn(str(files[split]), str(error.exception))
                        self.assertIn(f"constant target in column {column} ({name})",
                                      str(error.exception))
                        images.assert_not_called()
                        learn.assert_not_called()

    def test_unselected_constant(self):
        import io
        import run_end_to_end as workflow
        with self.assertWarnsRegex(UserWarning, "unused"):
            values = workflow.load_target(io.StringIO("1,7\n2,7\n"), 2)
        np.testing.assert_array_equal(values, [[1], [2]])

    def test_metrics(self):
        import run_loss_ablation as train
        import evaluate_locked_test as evaluate
        y = np.array([[1, 100, 0], [2, 200, 1], [3, 300, 2], [4, 400, 3]])
        p = y.copy()
        p[:, -1] = p[::-1, -1]
        for fn in (train.prediction_metrics, evaluate.prediction_metrics):
            m = fn(y, p, NAMES)
            self.assertEqual([m[n]["n"] for n in NAMES], [4] * 3)
            self.assertEqual([m[n]["r2_conventional"] for n in NAMES], [1, 1, -3])
            with self.assertRaises(ValueError):
                fn(y, p.T)

    def test_bundle(self):
        import target_utils as t
        spec = t.schema(3, "2,0", "last,first")
        arch = {"targets": 2, "target_schema": spec}
        norm = dict(target_names=np.array(["last", "first"]), target_columns=np.array([2, 0]),
                    mean=np.array([2., 1.]), sd=np.array([.5, 5.]))
        config = {"target_schema": spec, "target_normalization": t.normalization(
            norm["mean"], norm["sd"])}
        self.assertEqual(t.check_bundle(arch, norm, config), spec)
        for key in norm:
            with self.assertRaises(ValueError):
                t.check_bundle(arch, dict(norm, **{key: norm[key][::-1]}), config)

    def test_gates(self):
        import target_utils as t
        good = dict(r=.9, r2_conventional=.8, rmse=1., prediction_sd_ratio=1.,
                    calibration_slope_y_on_prediction=1.)
        bad = dict(good, r2_conventional=-1.)
        m = dict(zip(NAMES, (good, bad, bad)))
        pred = np.zeros((4, 3))
        def gate():
            return t.select_targets(m, m, pred, -np.ones(3), np.ones(3), NAMES)
        passed, checks, score = gate()
        self.assertTrue(passed)
        self.assertAlmostEqual(score, -.4)
        self.assertFalse(all(checks["noise"].values()))
        for value in (2., np.nan, np.inf):
            pred[0, 2] = value
            self.assertFalse(gate()[0])
        pred.fill(0)
        m["noise"] = dict(bad, r=float("nan"), calibration_slope_y_on_prediction=float("nan"))
        self.assertTrue(gate()[0])
        m["signal"] = bad
        self.assertFalse(gate()[0])

    def test_model_and_folds(self):
        import run_nested_cv as cv
        rng = np.random.default_rng(777)
        y = rng.normal(size=(128, 3))
        model, _ = cv.build_model([rng.normal(size=(128, 80))], y, 777, .2, "cpu")
        self.assertEqual(model.ntask, 3)
        self.assertEqual(tuple(model.weight_pred.shape), (50, 3))
        labels, _ = cv.make_rank_balanced_folds(y, 3, 777)
        self.assertEqual(len(labels), len(y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--ten", action="store_true", help="Include ten synthetic rounds")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MultiTargetTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.compare or args.ten:
        with tempfile.TemporaryDirectory() as tmp:
            compare(Path(tmp), args.ten)
