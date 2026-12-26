"""Shared target schema, per-outcome metrics and checkpoint selection."""
from __future__ import annotations

import csv
import warnings

import numpy as np


def add_arguments(parser, *, evaluation=False):
    parser.add_argument("--target-columns", default=None if evaluation else "0",
                        help="Ordered zero-based CSV indices, e.g. 2,0, or all")
    parser.add_argument("--target-names", help="Comma-separated names in selected order")


def schema(width, columns="0", names=None):
    if columns == "all":
        indices = list(range(width))
    else:
        tokens = columns.split(",")
        if not all(t.strip().isdecimal() for t in tokens):
            raise ValueError("Use zero-based target columns or 'all'")
        indices = [int(t) for t in tokens]
    if not indices or len(set(indices)) != len(indices) or max(indices) >= width:
        raise ValueError(f"Invalid or duplicate target columns {indices} for width {width}")
    labels = ([f"target_{i}" for i in indices] if names is None else
              [name.strip() for name in names.split(",")])
    if (len(labels) != len(indices) or len(set(labels)) != len(labels)
            or not all(name and name.isprintable() for name in labels)):
        raise ValueError("Supply one distinct nonempty name per selected target")
    return {"width": width, "columns": indices, "names": labels}


def read_targets(path, n=None, columns="0", names=None, *, expected=None,
                 require_variation=False):
    values = np.genfromtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    width = values.shape[1]
    spec = expected if expected is not None else schema(width, columns, names)
    if width != spec["width"]:
        raise ValueError(f"{path}: expected {spec['width']} target columns, got {width}")
    unused = sorted(set(range(width)) - set(spec["columns"]))
    if unused:
        warnings.warn(f"{path}: unused target columns (zero-based) {unused}. "
                      "Use --target-columns all to include every column.", stacklevel=2)
    data = values[:, spec["columns"]].astype(np.float32)
    if not len(data) or (n is not None and len(data) != n) or not np.isfinite(data).all():
        raise ValueError(f"Invalid target shape or nonfinite selected values in {path}: {data.shape}")
    if require_variation:
        # Check the actual float32 values used in training, without a tolerance.
        for i, (column, name) in enumerate(zip(spec["columns"], spec["names"])):
            if np.all(data[:, i] == data[0, i]):
                raise ValueError(f"{path}: constant target in column {column} ({name})")
    return data, spec


def json_metrics(value):
    """Represent undefined per-target statistics as JSON null, never as zero."""
    if isinstance(value, dict):
        return {k: json_metrics(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_metrics(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def normalization(mean, sd):
    return {"mean": mean.tolist(), "sd": sd.tolist(), "ddof": 0}


def check_bundle(architecture, norm, config=None):
    spec = architecture.get("target_schema")
    if spec is None:
        if (architecture["targets"] != 1 or "target_names" in norm or
                (config is not None and "target_schema" in config)):
            raise ValueError("Missing target schema")
        return None  # Original v2.0, one output at index zero.
    names = spec["names"]
    if (schema(spec["width"], ",".join(map(str, spec["columns"])), ",".join(names)) != spec
            or len(names) != architecture["targets"]
            or norm["target_names"].tolist() != names
            or norm["target_columns"].tolist() != spec["columns"]
            or any(norm[key].shape != (len(names),) for key in ("mean", "sd"))
            or not np.isfinite(norm["mean"]).all() or not np.isfinite(norm["sd"]).all()
            or np.any(norm["sd"] <= 0)):
        raise ValueError("Inconsistent target count, order or normalization")
    if config is not None and (
            config.get("target_schema") != spec or
            config.get("target_normalization") != normalization(norm["mean"], norm["sd"])):
        raise ValueError("Configuration differs from the saved target schema or scaling")
    return spec


def verify_declaration(spec, columns, names):
    # Headerless numeric test values cannot establish their own semantic order.
    if len(spec["names"]) > 1 and (columns is None or names is None):
        raise ValueError("Confirm test order with --target-columns and --target-names")
    declared = schema(spec["width"], columns if columns is not None else
                      ",".join(map(str, spec["columns"])),
                      names if names is not None else ",".join(spec["names"]))
    if declared != spec:
        raise ValueError(f"Test column order or names differ from training: expected {spec}")


def per_target(fn, observed, predicted, names=None):
    y, pred = np.asarray(observed), np.asarray(predicted)
    if y.ndim == 1:
        y = y[:, None]
    if pred.ndim == 1:
        pred = pred[:, None]
    if y.ndim != 2 or y.shape != pred.shape or not y.shape[1]:
        raise ValueError(f"Target/prediction shape mismatch: {y.shape}, {pred.shape}")
    if names is None:
        names = [f"target_{i}" for i in range(y.shape[1])]
    if len(names) != y.shape[1] or len(set(names)) != len(names):
        raise ValueError("Target names do not match prediction columns")
    if len(names) == 1:
        return fn(y[:, 0], pred[:, 0])
    return {name: fn(y[:, i], pred[:, i]) for i, name in enumerate(names)}


def named(metrics, names):
    return {names[0]: metrics} if len(names) == 1 else metrics


def write_named(path, values, names):
    if values.ndim != 2 or values.shape[1] != len(names):
        raise ValueError("Wrong number of prediction or weight columns")
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(values.tolist())


def bounds(train, sd):
    low, high = train.min(axis=0), train.max(axis=0)
    span = np.maximum(high - low, sd)
    return low - span, high + span


def prediction_selection_gate(train_metrics: dict, validation_metrics: dict,
                              prediction: np.ndarray,
                              allowed_min: np.ndarray,
                              allowed_max: np.ndarray) -> tuple[bool, dict]:
    """Prespecified gate applied before validation R2 can select an epoch."""
    required = (
        validation_metrics["r"], validation_metrics["r2_conventional"],
        validation_metrics["rmse"], validation_metrics["prediction_sd_ratio"],
        validation_metrics["calibration_slope_y_on_prediction"],
        train_metrics["r2_conventional"],
    )
    finite = bool(np.isfinite(np.asarray(required, dtype=float)).all() and
                  np.isfinite(prediction).all())
    in_range = bool(finite and
                    np.all(prediction >= allowed_min[None, :]) and
                    np.all(prediction <= allowed_max[None, :]))
    positive_r = bool(finite and validation_metrics["r"] > 0.0)
    positive_r2 = bool(finite and validation_metrics["r2_conventional"] > 0.0)
    positive_train_r2 = bool(finite and train_metrics["r2_conventional"] > 0.0)
    sd_valid = bool(finite and
                    0.25 <= validation_metrics["prediction_sd_ratio"] <= 2.0)
    calibration_valid = bool(
        finite and 0.25 <=
        validation_metrics["calibration_slope_y_on_prediction"] <= 2.0)
    audit = {
        "finite": finite,
        "prediction_in_training_derived_range": in_range,
        "positive_validation_r": positive_r,
        "positive_validation_conventional_r2": positive_r2,
        "positive_training_conventional_r2": positive_train_r2,
        "validation_prediction_sd_ratio_in_0p25_to_2": sd_valid,
        "validation_calibration_slope_in_0p25_to_2": calibration_valid,
    }
    return bool(all(audit.values())), audit


def select_targets(train, valid, predictions, low, high, names):
    """Use all validation R² values, even for targets failing performance gates."""
    tr, va = named(train, names), named(valid, names)
    checks = {}
    for i, name in enumerate(names):
        pred = predictions[:, i:i + 1]
        _, audit = prediction_selection_gate(
            tr[name], va[name], pred, low[i:i + 1], high[i:i + 1])
        if len(names) > 1:
            audit["prediction_in_training_derived_range"] = bool(
                np.isfinite(pred).all() and np.all(pred >= low[i]) and np.all(pred <= high[i]))
        checks[name] = audit
    scores = [va[name]["r2_conventional"] for name in names]
    finite_range = all(c["prediction_in_training_derived_range"] for c in checks.values())
    gate = bool(finite_range and np.isfinite(scores).all() and
                any(all(check.values()) for check in checks.values()))
    return gate, checks, float(np.mean(scores))


def epoch_rows(epoch, names, train, valid, checks):
    tr, va = named(train, names), named(valid, names)
    return [
        {"epoch": epoch, "target": name, "target_gate_pass": all(checks[name].values()),
         **{f"train_{k}": v for k, v in tr[name].items()},
         **{f"validation_{k}": v for k, v in va[name].items()},
         **{f"gate_{k}": v for k, v in checks[name].items()}}
        for name in names
    ]


def safe_corr(a, b) -> float:
    if any(np.ndim(x) > 1 and np.shape(x)[1] != 1 for x in (a, b)):
        raise ValueError("Compute correlations one target at a time")
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def prediction_metrics(y, pred, names=None) -> dict:
    return per_target(_single_metrics, y, pred, names)


def _single_metrics(y, pred) -> dict:
    y = np.asarray(y, dtype=np.float64).ravel()
    pred = np.asarray(pred, dtype=np.float64).ravel()
    keep = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[keep], pred[keep]
    if not len(y):
        return {key: (0 if key == "n" else float("nan")) for key in (
            "n", "r", "r2_conventional", "mae", "rmse", "target_mean", "target_sd",
            "prediction_mean", "prediction_sd", "prediction_sd_ratio", "prediction_min",
            "prediction_max", "calibration_slope_y_on_prediction",
            "calibration_intercept_y_on_prediction")}
    residual = y - pred
    sse = float(np.dot(residual, residual))
    centered = y - np.mean(y)
    sst = float(np.dot(centered, centered))
    pred_sd = float(np.std(pred, ddof=0))
    target_sd = float(np.std(y, ddof=0))
    if pred_sd > 0:
        slope, intercept = np.polyfit(pred, y, 1)
    else:
        slope, intercept = float("nan"), float("nan")
    return {
        "n": int(y.size),
        "r": safe_corr(y, pred),
        "r2_conventional": float(1.0 - sse / sst) if sst > 0 else float("nan"),
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "target_mean": float(np.mean(y)),
        "target_sd": target_sd,
        "prediction_mean": float(np.mean(pred)),
        "prediction_sd": pred_sd,
        "prediction_sd_ratio": float(pred_sd / target_sd) if target_sd > 0 else float("nan"),
        "prediction_min": float(np.min(pred)),
        "prediction_max": float(np.max(pred)),
        "calibration_slope_y_on_prediction": float(slope),
        "calibration_intercept_y_on_prediction": float(intercept),
    }
