"""Orchestrate the corrected, leakage-free NeuroSense experiment suite.

Stages (each can be run independently or via --stage all):
  ablations : controlled normalization / amplitude-shortcut & imbalance experiments
  decide    : freeze protocol/imbalance on selection-pool validation only
  cv        : 2-fold condition-grouped CV within the 27-recording selection pool, 3 seeds, all six architectures
  selection : derive selection-pool validation summary from CV fold 0 (same train/val split)
  choose    : freeze the final architecture using selection-pool CV only
  holdout   : single final evaluation of the frozen model on the untouched 13-recording holdout
  assemble  : aggregate OOF/ablation/holdout metrics into active results & app artifacts

Every training unit runs in a fresh subprocess via scripts/experiment_worker.py
and its result file is verified before continuing (no silent skipped failures).
"""

import argparse
import gc
import json
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from config.params import (
    AUGMENTATION_CONFIG,
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    COMPARISONS_DIR,
    EVALUATION_CONFIG,
    FIGURES_DIR,
    FINAL_MODELS_DIR,
    GAIN_AUGMENTATION_RANGE,
    METRICS_DIR,
    MODEL_NAMES,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    SELECTION_CV_N_SPLITS,
    SPLITS_DIR,
    TRAINING_CONFIG,
    WINDOW_SIZE,
)
from src.data.splitting import (
    create_condition_group_folds,
    create_condition_group_holdout_split,
    create_leave_one_load_out_folds,
    save_condition_split_assignments,
)
from src.evaluation import (
    aggregate_recording_predictions,
    bootstrap_recording_confidence_interval,
    compute_classification_metrics,
    compute_detection_metrics,
    compute_fault_only_metrics,
    plot_confusion_matrix,
    save_evaluation_artifacts,
)
from src.utils.io import save_json
from src.windowing import create_windows_for_split

CORRECTED_DIR = Path("results/corrected")
ABLATIONS_DIR = CORRECTED_DIR / "ablations"
CV_DIR = CORRECTED_DIR / "cv"
SELECTION_DIR = CORRECTED_DIR / "selection"
HOLDOUT_DIR = CORRECTED_DIR / "holdout"
UNIT_CKPT_DIR = CORRECTED_DIR / "checkpoints"
CONFIG_DIR = CORRECTED_DIR / "unit_configs"

# Default corrected protocol and imbalance are finalized from ablation results
# in ``results/corrected/protocol_decision.json`` (validation data only).
DECISION_PATH = CORRECTED_DIR / "protocol_decision.json"
ABLATION_MAX_EPOCHS = 15  # epoch cap used in validation-only ablations and frozen for CV/selection/holdout
DEFAULT_DECISION = {
    "protocol": "per_window_zscore",
    "imbalance_strategy": "recording_balanced_sampler",
    "exclude_mean": True,
    "gain_augmentation": True,
    "max_epochs": ABLATION_MAX_EPOCHS,
    "batch_size": 64,
    "lr": float(TRAINING_CONFIG["learning_rate"]),
    "seeds": list(TRAINING_CONFIG["seeds"]),
    "use_augmentation": bool(AUGMENTATION_CONFIG["enabled"]),
    "decided_on": "selection-pool validation only; untouched 0.021 holdout never used",
}


def load_bundle() -> dict[str, Any]:
    with open(PROCESSED_DATA_DIR / "preprocessing_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    bundle["resampled_signals"] = {
        int(k): np.asarray(v, dtype=np.float64) for k, v in bundle["resampled_signals"].items()
    }
    return bundle


def ids_of(df: pd.DataFrame) -> list[int]:
    return sorted(int(x) for x in df["recording_id"])


def holdout_ids() -> list[int]:
    """Return the 13 untouched holdout recording IDs from the corrected split."""
    _, _, test_df = create_condition_group_holdout_split(load_bundle()["metadata"])
    return ids_of(test_df)


def write_corrected_splits() -> None:
    """Persist the exact selection-pool CV and untouched-holdout split assignments."""
    metadata = load_bundle()["metadata"]
    train_df, val_df, test_df = create_condition_group_holdout_split(metadata)
    pool = pd.concat([train_df, val_df], ignore_index=True)
    pool_folds = create_condition_group_folds(pool, n_splits=SELECTION_CV_N_SPLITS, seed=RANDOM_SEED)
    load_folds = create_leave_one_load_out_folds(metadata)
    save_condition_split_assignments(
        train_df, val_df, test_df,
        cv_folds_df=pool_folds,
        load_folds_df=load_folds,
        output_dir=SPLITS_DIR,
    )
    # Complementary 3-fold all-40 grouping for diagnostic load/diameter coverage only.
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    create_condition_group_folds(metadata, n_splits=3, seed=RANDOM_SEED).to_csv(
        SPLITS_DIR / "condition_group_cv_folds_all40_complementary.csv", index=False
    )


def assert_holdout_isolated(
    train_ids: list[int],
    eval_ids: list[int] | None = None,
    stage: str = "selection",
    allow_holdout_eval: bool = False,
) -> None:
    """Hard assertion that the 13 holdout recordings are never used for selection/training."""
    ho = set(holdout_ids())
    tr = set(int(x) for x in train_ids)
    ev = set(int(x) for x in eval_ids) if eval_ids is not None else set()
    if tr & ho:
        raise AssertionError(
            f"HOLDOUT LEAKAGE in {stage}: holdout IDs {sorted(tr & ho)} appear in training/selection data."
        )
    if not allow_holdout_eval and (ev & ho):
        raise AssertionError(
            f"HOLDOUT LEAKAGE in {stage}: holdout IDs {sorted(ev & ho)} appear in evaluation/selection data."
        )
    if allow_holdout_eval and ev != ho:
        raise AssertionError(
            f"FINAL HOLDOUT MISMATCH in {stage}: expected exactly {sorted(ho)}, got {sorted(ev)}."
        )


def get_decision() -> dict[str, Any]:
    if DECISION_PATH.exists():
        with open(DECISION_PATH, "r", encoding="utf-8") as f:
            return json_load(f)
    return dict(DEFAULT_DECISION)


def json_load(f):
    import json
    return json.load(f)


def run_unit(cfg: dict[str, Any], out_json: Path, force: bool = False, require_predictions: bool = True) -> dict[str, Any]:
    """Run one isolated training unit and verify its result artifact."""
    import json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    is_final_holdout = bool(cfg.get("allow_holdout_eval", False))
    assert_holdout_isolated(
        cfg["train_recordings"], cfg["eval_recordings"],
        stage=f"unit:{cfg['tag']}", allow_holdout_eval=is_final_holdout,
    )
    npz = out_json.with_suffix(".npz")
    if not force and out_json.exists() and (npz.exists() or not require_predictions):
        existing = json_load(open(out_json, "r", encoding="utf-8"))
        if existing.get("status") == "ok":
            return existing

    cfg_path = CONFIG_DIR / f"{cfg['tag']}.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    cmd = [
        sys.executable, "-m", "scripts.experiment_worker",
        "--config", str(cfg_path), "--out", str(out_json),
    ]
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    artifacts_ok = out_json.exists() and (npz.exists() or not require_predictions)
    result = json_load(open(out_json, "r", encoding="utf-8")) if out_json.exists() else {}
    if proc.returncode != 0:
        # On Windows, PyTorch CUDA driver teardown can abort the interpreter
        # *after* the unit has written verified artifacts. Accept this only when
        # status == "ok" and all required artifacts exist; never skip real failures.
        if artifacts_ok and result.get("status") == "ok":
            print(
                f"[TEARDOWN] {cfg['tag']} exited {proc.returncode} after verified completion "
                f"(Windows CUDA teardown); using saved artifacts.",
                flush=True,
            )
        else:
            raise RuntimeError(
                f"Training unit {cfg['tag']} failed (exit {proc.returncode}, {elapsed:.1f}s):\n"
                f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
            )
    if not artifacts_ok:
        raise RuntimeError(f"Training unit {cfg['tag']} produced no verified output artifacts.")
    if result.get("status") != "ok":
        raise RuntimeError(f"Training unit {cfg['tag']} reported status={result.get('status')}")
    if cfg.get("mode") == "budget":
        print(f"[BUDGET] {cfg['tag']:58s} | {elapsed:5.1f}s | epochs={result['epoch_budget']}", flush=True)
        return result
    print(
        f"[UNIT] {cfg['tag']:62s} | {elapsed:5.1f}s | "
        f"rec_F1={result['eval_result']['recording_level']['macro_f1']:.4f} | "
        f"rec_bAcc={result['eval_result']['recording_level']['balanced_accuracy']:.4f}",
        flush=True,
    )
    return result


def make_unit_cfg(
    tag: str,
    model_name: str,
    train_ids: list[int],
    eval_ids: list[int],
    seed: int = RANDOM_SEED,
    protocol: str = "global_zscore",
    imbalance_strategy: str = "recording_balanced_sampler",
    exclude_mean: bool = False,
    gain_augmentation: bool = False,
    max_epochs: int = int(TRAINING_CONFIG["epochs"]),
    batch_size: int = 64,
    lr: float = float(TRAINING_CONFIG["learning_rate"]),
    use_augmentation: bool = True,
    apply_filtering: bool = False,
) -> dict[str, Any]:
    return {
        "tag": tag,
        "model_name": model_name,
        "train_recordings": train_ids,
        "eval_recordings": eval_ids,
        "seed": int(seed),
        "protocol": protocol,
        "imbalance_strategy": imbalance_strategy,
        "exclude_mean": bool(exclude_mean),
        "gain_augmentation": bool(gain_augmentation),
        "max_epochs": int(max_epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "use_augmentation": bool(use_augmentation),
        "apply_filtering": bool(apply_filtering),
        "window_size": WINDOW_SIZE,
        "train_overlap": 0.5,
        "evaluation_overlap": float(EVALUATION_CONFIG.get("evaluation_overlap", 0.0)),
        "checkpoint_dir": str(UNIT_CKPT_DIR / tag),
    }


def _run_pool_2fold_variant(
    base_cfg: dict[str, Any],
    pool_folds: pd.DataFrame,
    pool_ids: list[int],
    out_dir: Path = ABLATIONS_DIR,
    save_oof: bool = False,
) -> dict[str, Any]:
    """Run a 2-fold condition-grouped CV of the 27-recording selection pool.

    Each outer fold's training partition has only one physical fault condition
    per fault class (and 1-2 Normal recordings), so a strict inner 2-fold
    condition-grouped split of an outer-training partition is mathematically
    infeasible. Instead, the epoch budget is determined on a condition-grouped
    inner split of the full 27-recording selection pool BEFORE any outer fold.
    Both outer folds then train with that fixed budget and are evaluated once;
    no outer evaluation partition is used for early stopping or checkpoint
    selection. The untouched 13-recording holdout is never read.
    """
    assert_holdout_isolated(pool_ids, pool_ids, stage=f"budget:{base_cfg['tag']}")
    budget_cfg = dict(base_cfg)
    budget_cfg["tag"] = f"{base_cfg['tag']}_budget"
    budget_cfg["mode"] = "budget"
    budget_cfg["budget_recordings"] = pool_ids
    budget_cfg["train_recordings"] = pool_ids
    budget_cfg["eval_recordings"] = pool_ids
    budget_res = run_unit(
        budget_cfg, out_dir / f"{budget_cfg['tag']}.json", require_predictions=False
    )
    epoch = int(budget_res["epoch_budget"])

    probs_list, labels_list, ids_list = [], [], []
    fold_rows: list[dict[str, Any]] = []
    for fold_idx in sorted(pool_folds["fold"].unique().tolist()):
        tr = pool_folds[pool_folds["fold"] != fold_idx]
        va = pool_folds[pool_folds["fold"] == fold_idx]
        cfg = dict(base_cfg)
        cfg["tag"] = f"{base_cfg['tag']}_f{fold_idx}"
        cfg["train_recordings"] = ids_of(tr)
        cfg["eval_recordings"] = ids_of(va)
        cfg["fixed_epoch_budget"] = epoch
        cfg["checkpoint_dir"] = str(UNIT_CKPT_DIR / cfg["tag"])
        res = run_unit(cfg, out_dir / f"{cfg['tag']}.json")
        npz = np.load(res["prediction_file"])
        probs_list.append(npz["probs"])
        labels_list.append(npz["labels"])
        ids_list.append(npz["recording_ids"])
        del npz
        gc.collect()
        ev = res["eval_result"]
        fold_rows.append({
            "fold": int(fold_idx),
            "epoch_budget": epoch,
            "train_recordings": ids_of(tr),
            "eval_recordings": ids_of(va),
            "win_macro_f1": ev["window_level"]["macro_f1"],
            "win_balanced_accuracy": ev["window_level"]["balanced_accuracy"],
            "rec_macro_f1": ev["recording_level"]["macro_f1"],
            "rec_balanced_accuracy": ev["recording_level"]["balanced_accuracy"],
            "rec_detection_balanced_accuracy": ev["recording_level_detection"]["balanced_accuracy"],
        })

    probs = np.concatenate(probs_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    rec_ids = np.concatenate(ids_list, axis=0)
    rec = summarize_oof(probs, labels, rec_ids)
    win = compute_classification_metrics(labels, np.argmax(probs, axis=1))
    if save_oof:
        np.savez_compressed(
            out_dir / f"{base_cfg['tag']}_oof.npz",
            probs=probs.astype(np.float32), labels=labels.astype(np.int64),
            recording_ids=rec_ids.astype(np.int64),
        )
    return {"rec": rec, "win": win, "epoch": epoch, "folds": fold_rows}


def run_ablations(max_epochs: int = 15, seed: int = RANDOM_SEED, batch_size: int = 64) -> dict[str, Any]:
    """Controlled amplitude-shortcut & imbalance ablations (selection pool only)."""
    bundle = load_bundle()
    metadata = bundle["metadata"]
    tr, va, te = create_condition_group_holdout_split(metadata)
    pool = pd.concat([tr, va], ignore_index=True)
    pool_ids = ids_of(pool)
    pool_folds = create_condition_group_folds(pool, n_splits=2, seed=RANDOM_SEED)

    def _variant_row(ablation: str, variant: str, cfg: dict[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        out = _run_pool_2fold_variant(cfg, pool_folds, pool_ids)
        rec, win = out["rec"], out["win"]
        row = {
            "ablation": ablation,
            "variant": variant,
            "model": cfg["model_name"],
            "protocol": cfg["protocol"],
            "imbalance_strategy": cfg["imbalance_strategy"],
            "exclude_mean": cfg["exclude_mean"],
            "gain_augmentation": cfg["gain_augmentation"],
            "window_size": cfg["window_size"],
            "val_win_macro_f1": round(win["macro_f1"], 4),
            "val_rec_macro_f1": round(rec["macro_f1"], 4),
            "val_rec_macro_f1_ci_low": round(rec["bootstrap"]["macro_f1"]["ci_lower"], 4),
            "val_rec_macro_f1_ci_high": round(rec["bootstrap"]["macro_f1"]["ci_upper"], 4),
            "val_rec_balanced_accuracy": round(rec["balanced_accuracy"], 4),
            "val_detection_balanced_accuracy": round(rec["detection"]["balanced_accuracy"], 4),
            "val_normal_false_alarms": rec["detection"]["normal_false_alarms"],
            "val_missed_faults": rec["detection"]["missed_faults"],
            "epoch_budget": out["epoch"],
        }
        if extra:
            row.update(extra)
        print(
            f"[ABL {ablation[:4]}] {variant:30s} {cfg['model_name']:8s} | "
            f"rec_F1={row['val_rec_macro_f1']:.4f} | rec_bAcc={row['val_rec_balanced_accuracy']:.4f} | "
            f"det_bAcc={row['val_detection_balanced_accuracy']:.4f}",
            flush=True,
        )
        return row

    rows: list[dict[str, Any]] = []
    protocols = [
        ("A_global_zscore", "global_zscore", False, False),
        ("B_centered_global_zscore", "centered_global_zscore", False, False),
        ("C_per_recording_zscore", "per_recording_zscore", False, False),
        ("D_per_window_zscore", "per_window_zscore", False, False),
        ("E_global_zscore_gain_aug", "global_zscore", False, True),
        ("A2_global_zscore_no_dc_ann", "global_zscore", True, False),
    ]
    for label, protocol, exclude_mean, gain_aug in protocols:
        models = ("ann",) if label.startswith("A2") else ("cnn1d", "ann")
        for model_name in models:
            tag = f"abl_amplitude_{label}_{model_name}"
            cfg = make_unit_cfg(
                tag, model_name, pool_ids, pool_ids, seed=seed,
                protocol=protocol, imbalance_strategy="recording_balanced_sampler",
                exclude_mean=exclude_mean, gain_augmentation=gain_aug,
                max_epochs=max_epochs, batch_size=batch_size,
            )
            rows.append(_variant_row("amplitude_shortcut", label, cfg))

    strategies = (
        "none", "class_weighted_loss", "recording_balanced_sampler", "recording_balanced_loss"
    )
    for strategy in strategies:
        for model_name in ("cnn1d", "rnn"):
            tag = f"abl_imbalance_{strategy}_{model_name}"
            cfg = make_unit_cfg(
                tag, model_name, pool_ids, pool_ids, seed=seed,
                protocol="per_window_zscore", imbalance_strategy=strategy,
                exclude_mean=True, gain_augmentation=True,
                max_epochs=max_epochs, batch_size=batch_size,
            )
            rows.append(_variant_row("imbalance", strategy, cfg))

    for win_size in (1024, 2048):
        tag = f"abl_window_{win_size}_cnn1d"
        cfg = make_unit_cfg(
            tag, "cnn1d", pool_ids, pool_ids, seed=seed,
            protocol="per_window_zscore", imbalance_strategy="recording_balanced_sampler",
            exclude_mean=True, gain_augmentation=True,
            max_epochs=max_epochs, batch_size=batch_size,
        )
        cfg["window_size"] = win_size
        rows.append(_variant_row("window_size", f"{win_size}_samples", cfg))

    df = pd.DataFrame(rows)
    df.to_csv(ABLATIONS_DIR / "ablations_summary.csv", index=False)
    save_json(rows, ABLATIONS_DIR / "ablations_summary.json")

    amplitude_diag = compute_amplitude_shortcut_diagnostics(bundle, tr, va, te)
    save_json(amplitude_diag, ABLATIONS_DIR / "amplitude_diagnostics.json")
    return {"rows": rows, "amplitude_diagnostics": amplitude_diag}


def compute_amplitude_shortcut_diagnostics(
    bundle: dict[str, Any],
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
) -> dict[str, Any]:
    """Quantify amplitude/DC separability of Normal vs fault under each protocol."""
    from src.normalization import normalize_signal
    from sklearn.metrics import roc_auc_score

    resampled = bundle["resampled_signals"]
    train_ids = ids_of(tr)
    train_raw = {rid: resampled[rid] for rid in train_ids}
    mean = float(np.mean(np.concatenate([train_raw[r] for r in train_ids])))
    std = float(np.std(np.concatenate([train_raw[r] for r in train_ids])))

    protocols = (
        "global_zscore", "centered_global_zscore", "per_recording_zscore", "per_window_zscore"
    )
    out: dict[str, Any] = {"normalization_mean": mean, "normalization_std": std, "protocols": {}}
    for protocol in protocols:
        all_meta = pd.concat([tr, va, te], ignore_index=True)
        win_rows = []
        for row in all_meta.itertuples(index=False):
            rid = int(row.recording_id)
            sig = normalize_signal(resampled[rid], protocol=protocol, mean=mean, std=std)
            windows = create_windows_for_split(
                {rid: sig}, pd.DataFrame([row._asdict()]), "Diag",
                window_size=WINDOW_SIZE, stride=WINDOW_SIZE,
                window_normalization=(protocol == "per_window_zscore"),
            )[0]
            rms = np.sqrt(np.mean(windows ** 2, axis=1))
            dc = np.mean(windows, axis=1)
            for w_rms, w_dc in zip(rms, dc):
                win_rows.append({
                    "recording_id": rid,
                    "split": "train" if rid in set(train_ids) else ("val" if rid in set(ids_of(va)) else "test"),
                    "is_fault": int(row.class_label != "Normal"),
                    "window_rms": float(w_rms),
                    "window_dc": float(w_dc),
                })
        wdf = pd.DataFrame(win_rows)
        val_df = wdf[wdf["split"] == "val"]
        tr_df = wdf[wdf["split"] == "train"]
        # Fit a 1D amplitude threshold on train only; evaluate AUC on validation.
        thr = float((tr_df[tr_df["is_fault"] == 0]["window_rms"].max()
                     + tr_df[tr_df["is_fault"] == 1]["window_rms"].min()) / 2.0)
        auc = float(roc_auc_score(val_df["is_fault"], val_df["window_rms"]))
        acc = float(np.mean((val_df["window_rms"] > thr).astype(int) == val_df["is_fault"]))
        out["protocols"][protocol] = {
            "train_normal_rms_max": float(tr_df[tr_df["is_fault"] == 0]["window_rms"].max()),
            "train_fault_rms_min": float(tr_df[tr_df["is_fault"] == 1]["window_rms"].min()),
            "val_amplitude_threshold": thr,
            "val_rms_only_auc": round(auc, 4),
            "val_rms_only_accuracy": round(acc, 4),
            "val_normal_rms_range": [
                float(val_df[val_df["is_fault"] == 0]["window_rms"].min()),
                float(val_df[val_df["is_fault"] == 0]["window_rms"].max()),
            ],
            "val_fault_rms_range": [
                float(val_df[val_df["is_fault"] == 1]["window_rms"].min()),
                float(val_df[val_df["is_fault"] == 1]["window_rms"].max()),
            ],
        }
    return out


def decide_protocol(ablations: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    """Freeze the final protocol/imbalance using validation results only."""
    rows = ablations["rows"] if isinstance(ablations, dict) else ablations
    amp = pd.DataFrame([r for r in rows if r["ablation"] == "amplitude_shortcut"])
    imb = pd.DataFrame([r for r in rows if r["ablation"] == "imbalance"])

    # Prefer amplitude/DC-invariant protocols that attain within 0.05 of the best
    # validation recording balanced accuracy (scientific priority: remove shortcut
    # without sacrificing generalization). Evaluate CNN1D as the representative raw-wave model.
    cnn = amp[amp["model"] == "cnn1d"].copy()
    best_bacc = float(cnn["val_rec_balanced_accuracy"].max())
    invariant = cnn[cnn["variant"].isin([
        "C_per_recording_zscore", "D_per_window_zscore", "E_global_zscore_gain_aug"
    ])]
    eligible = invariant[invariant["val_rec_balanced_accuracy"] >= best_bacc - 0.05]
    chosen_row = (
        eligible.sort_values(["val_rec_balanced_accuracy", "val_rec_macro_f1"], ascending=False)
        if not eligible.empty else cnn.sort_values(["val_rec_balanced_accuracy", "val_rec_macro_f1"], ascending=False)
    ).iloc[0]
    protocol = str(chosen_row["protocol"])
    gain_aug = bool(chosen_row["gain_augmentation"])
    # Per-window z-score is exactly invariant to positive sensor gain, so enabling
    # gain augmentation is a no-op on the signal while keeping the final protocol
    # identical to the conditions used in the imbalance ablations.
    if protocol == "per_window_zscore":
        gain_aug = True

    # Choose imbalance strategy by recording balanced accuracy averaged over CNN1D/RNN.
    imb_score = imb.groupby("variant")[["val_rec_balanced_accuracy", "val_rec_macro_f1"]].mean()
    strategy = str(imb_score.sort_values(
        ["val_rec_balanced_accuracy", "val_rec_macro_f1"], ascending=False
    ).index[0])

    decision = {
        "protocol": protocol,
        "imbalance_strategy": strategy,
        "exclude_mean": True,  # hides the Normal DC-offset shortcut in ANN features
        "gain_augmentation": gain_aug,
        "max_epochs": ABLATION_MAX_EPOCHS,
        "batch_size": 64,
        "lr": float(TRAINING_CONFIG["learning_rate"]),
        "seeds": list(TRAINING_CONFIG["seeds"]),
        "use_augmentation": bool(AUGMENTATION_CONFIG["enabled"]),
        "decision_basis": {
            "validation_best_cnn1d_rec_balanced_accuracy": best_bacc,
            "chosen_amplitude_variant": str(chosen_row["variant"]),
            "chosen_amplitude_val_rec_balanced_accuracy": float(chosen_row["val_rec_balanced_accuracy"]),
            "imbalance_scores_cnn1d_rnn_mean": imb_score.to_dict(orient="index"),
            "chosen_imbalance": strategy,
            "data_used": "condition-grouped selection-pool train/val only; untouched test never used",
        },
        "decided_on": "selection-pool validation only; untouched 0.021 holdout never used",
    }
    save_json(decision, DECISION_PATH)
    return decision


def run_cv(
    max_epochs: int | None = None,
    seeds: list[int] | None = None,
    batch_size: int | None = None,
    models: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, Any]:
    """2-fold condition-grouped nested CV strictly inside the 27-recording selection pool.

    Tests unseen physical *fault condition* generalization (unseen diameter per fault
    class). The 13-recording 0.021" + Normal 100 holdout is excluded from every
    budget, training, and evaluation partition by explicit assertions.
    """
    decision = get_decision()
    max_epochs = max_epochs or decision["max_epochs"]
    seeds = seeds or decision["seeds"]
    batch_size = batch_size or decision["batch_size"]
    bundle = load_bundle()
    train_df, val_df, test_df = create_condition_group_holdout_split(bundle["metadata"])
    pool = pd.concat([train_df, val_df], ignore_index=True)
    pool_ids = ids_of(pool)
    ho_ids = ids_of(test_df)
    assert_holdout_isolated(pool_ids, pool_ids, stage="cv:selection_pool")
    assert not (set(pool_ids) & set(ho_ids)), "Selection pool overlaps holdout."
    pool_folds = create_condition_group_folds(
        pool, n_splits=SELECTION_CV_N_SPLITS, seed=RANDOM_SEED
    )

    units: dict[str, Any] = {}
    for model_name in models:
        for seed in seeds:
            tag = f"cv_{model_name}_s{seed}"
            cfg = make_unit_cfg(
                tag=tag, model_name=model_name,
                train_ids=pool_ids, eval_ids=pool_ids, seed=seed,
                protocol=decision["protocol"],
                imbalance_strategy=decision["imbalance_strategy"],
                exclude_mean=decision["exclude_mean"],
                gain_augmentation=decision["gain_augmentation"],
                max_epochs=max_epochs, batch_size=batch_size, lr=decision["lr"],
                use_augmentation=decision["use_augmentation"],
            )
            out = _run_pool_2fold_variant(cfg, pool_folds, pool_ids, out_dir=CV_DIR, save_oof=True)
            oof_path = CV_DIR / f"{tag}_oof.npz"
            arr = np.load(oof_path)
            probs, labels, rec_ids = arr["probs"], arr["labels"], arr["recording_ids"]
            del arr
            oof_rec, oof_win = out["rec"], out["win"]
            np.savez_compressed(
                CV_DIR / f"oof_{model_name}_s{seed}.npz",
                probs=probs.astype(np.float32), labels=labels.astype(np.int64),
                recording_ids=rec_ids.astype(np.int64),
            )
            fdf = pd.DataFrame(out["folds"])
            units[f"{model_name}_s{seed}"] = {
                "model": model_name, "seed": seed, "folds": out["folds"],
                "epoch_budget": out["epoch"],
                "fold_rec_macro_f1_mean": float(fdf["rec_macro_f1"].mean()),
                "fold_rec_macro_f1_std": float(fdf["rec_macro_f1"].std(ddof=1)),
                "oof_window": oof_win, "oof_recording": oof_rec,
            }
            print(
                f"[CV OOF] {model_name:8s} seed={seed} | "
                f"rec_F1={oof_rec['macro_f1']:.4f} | rec_bAcc={oof_rec['balanced_accuracy']:.4f} | "
                f"CI=[{oof_rec['bootstrap']['macro_f1']['ci_lower']:.3f}, {oof_rec['bootstrap']['macro_f1']['ci_upper']:.3f}]",
                flush=True,
            )

    summary_rows = []
    detailed: dict[str, Any] = {
        "protocol": decision, "seeds": seeds,
        "n_outer_folds": SELECTION_CV_N_SPLITS,
        "scope": "27-recording selection pool only; 13-recording holdout excluded",
        "epoch_budget_source": "condition-grouped inner split of selection pool, fixed for both outer folds",
        "models": {},
    }
    for model_name in models:
        arrays = [np.load(CV_DIR / f"oof_{model_name}_s{seed}.npz") for seed in seeds]
        ref_ids = arrays[0]["recording_ids"]
        ref_labels = arrays[0]["labels"]
        for arr in arrays[1:]:
            if not np.array_equal(arr["recording_ids"], ref_ids) or not np.array_equal(arr["labels"], ref_labels):
                raise RuntimeError(f"OOF alignment mismatch for {model_name}.")
        if set(int(x) for x in np.unique(ref_ids)) & set(ho_ids):
            raise AssertionError(f"Holdout IDs leaked into {model_name} CV OOF.")
        ens_probs = np.mean([a["probs"] for a in arrays], axis=0)
        ens_rec = summarize_oof(ens_probs, ref_labels, ref_ids)
        ens_win = compute_classification_metrics(ref_labels, np.argmax(ens_probs, axis=1))
        np.savez_compressed(
            CV_DIR / f"oof_{model_name}_ensemble.npz",
            probs=ens_probs.astype(np.float32), labels=ref_labels, recording_ids=ref_ids,
        )
        seed_f1s = [units[f"{model_name}_s{seed}"]["oof_recording"]["macro_f1"] for seed in seeds]
        summary_rows.append({
            "model": model_name,
            "cv_rec_macro_f1_mean": round(float(np.mean(seed_f1s)), 4),
            "cv_rec_macro_f1_std": round(float(np.std(seed_f1s, ddof=1)) if len(seed_f1s) > 1 else 0.0, 4),
            "cv_rec_ensemble_macro_f1": round(ens_rec["macro_f1"], 4),
            "cv_rec_ensemble_ci_low": round(ens_rec["bootstrap"]["macro_f1"]["ci_lower"], 4),
            "cv_rec_ensemble_ci_high": round(ens_rec["bootstrap"]["macro_f1"]["ci_upper"], 4),
            "cv_rec_ensemble_balanced_accuracy": round(ens_rec["balanced_accuracy"], 4),
            "cv_detection_balanced_accuracy": round(ens_rec["detection"]["balanced_accuracy"], 4),
            "cv_normal_false_alarms": ens_rec["detection"]["normal_false_alarms"],
            "cv_missed_faults": ens_rec["detection"]["missed_faults"],
            "cv_win_macro_f1": round(ens_win["macro_f1"], 4),
            "cv_win_balanced_accuracy": round(ens_win["balanced_accuracy"], 4),
            "cv_normal_recall": round(ens_rec["per_class"]["Normal"]["recall"], 4),
            "cv_normal_precision": round(ens_rec["per_class"]["Normal"]["precision"], 4),
            "cv_num_recordings": int(ens_rec["num_recordings"]),
        })
        detailed["models"][model_name] = {
            "per_seed": {str(s): units[f"{model_name}_s{s}"] for s in seeds},
            "ensemble_oof_recording": ens_rec,
            "ensemble_oof_window": ens_win,
        }
        del arrays

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(METRICS_DIR / "cv_condition_group_summary.csv", index=False)
    save_json(detailed, METRICS_DIR / "cv_condition_group_detailed.json")
    for model_name in models:
        plot_confusion_matrix(
            detailed["models"][model_name]["ensemble_oof_recording"]["confusion_matrix"],
            title=f"{model_name.upper()} — Selection-Pool Condition-Grouped OOF (Recording Level)",
            save_path=FIGURES_DIR / f"{model_name}_cv_condition_cm_recording.png",
        )
    return {"summary": summary_df, "detailed": detailed}


def summarize_oof(probs: np.ndarray, labels: np.ndarray, recording_ids: np.ndarray) -> dict[str, Any]:
    rec = aggregate_recording_predictions(probs, labels, recording_ids)
    rec_true = np.array([CLASS_NAMES.index(r["true_class"]) for r in rec["per_recording"]], dtype=np.int64)
    rec_pred = np.array([CLASS_NAMES.index(r["predicted_class"]) for r in rec["per_recording"]], dtype=np.int64)
    rec["num_recordings"] = int(len(rec_true))
    rec["num_windows"] = int(len(labels))
    rec["detection"] = compute_detection_metrics(rec_true, rec_pred)
    rec["fault_only_supplementary"] = compute_fault_only_metrics(rec_true, rec_pred)
    rec["bootstrap"] = {
        "macro_f1": bootstrap_recording_confidence_interval(rec_true, rec_pred, "macro_f1"),
        "balanced_accuracy": bootstrap_recording_confidence_interval(rec_true, rec_pred, "balanced_accuracy"),
        "accuracy": bootstrap_recording_confidence_interval(rec_true, rec_pred, "accuracy"),
    }
    return rec


def run_selection(
    max_epochs: int | None = None,
    seeds: list[int] | None = None,
    batch_size: int | None = None,
    models: tuple[str, ...] = MODEL_NAMES,
) -> dict[str, Any]:
    """Derive selection-pool train -> condition-disjoint validation summary from CV fold 0.

    CV fold 0 uses exactly the 13-recording train partition and 14-recording
    validation partition produced by ``create_condition_group_holdout_split``,
    so the same units serve both nested CV and selection validation without
    duplicating GPU work or introducing a competing evaluation protocol.
    """
    seeds = seeds or get_decision()["seeds"]
    rows = []
    for model_name in models:
        for seed in seeds:
            tag = f"cv_{model_name}_s{seed}_f0"
            res_path = CV_DIR / f"{tag}.json"
            if not res_path.exists():
                raise FileNotFoundError(
                    f"Missing CV fold-0 unit {res_path}; run the cv stage before selection."
                )
            res = json.loads(res_path.read_text(encoding="utf-8"))
            ev = res["eval_result"]
            assert_holdout_isolated(
                res["config"]["train_recordings"], res["config"]["eval_recordings"],
                stage=f"selection:{tag}",
            )
            rows.append({
                "model": model_name, "seed": seed,
                "source_unit": tag,
                "epoch_budget": res["config"].get("fixed_epoch_budget"),
                "train_recordings": res["config"]["train_recordings"],
                "val_recordings": res["config"]["eval_recordings"],
                "val_win_macro_f1": ev["window_level"]["macro_f1"],
                "val_rec_macro_f1": ev["recording_level"]["macro_f1"],
                "val_rec_balanced_accuracy": ev["recording_level"]["balanced_accuracy"],
                "val_detection_balanced_accuracy": ev["recording_level_detection"]["balanced_accuracy"],
                "val_normal_false_alarms": ev["recording_level_detection"]["normal_false_alarms"],
                "val_missed_faults": ev["recording_level_detection"]["missed_faults"],
            })
    df = pd.DataFrame(rows)
    df.to_csv(SELECTION_DIR / "selection_val_summary.csv", index=False)
    save_json(rows, SELECTION_DIR / "selection_val_summary.json")
    return {"rows": rows}


def select_final_model(tie_tolerance: float = 0.02) -> dict[str, Any]:
    """Freeze the final architecture using selection-pool CV results only.

    Primary criterion: mean 3-seed condition-grouped selection-pool OOF
    recording-level Macro-F1. Models within ``tie_tolerance`` of the top score
    are treated as statistically indistinguishable (27 independent recordings,
    wide bootstrap CIs), so the transparent tie-break is lower model complexity
    (fewest trainable parameters), then lower cross-seed standard deviation.
    The holdout is never read here.
    """
    cv_path = METRICS_DIR / "cv_condition_group_summary.csv"
    if not cv_path.exists():
        raise FileNotFoundError(f"Run cv stage before choosing the final model: {cv_path}")
    decision = get_decision()
    cv = pd.read_csv(cv_path)
    assert len(cv) == len(MODEL_NAMES), "CV comparison must contain all six architectures."

    param_counts: dict[str, int] = {}
    for name in MODEL_NAMES:
        first_seed = int(decision["seeds"][0])
        p = UNIT_CKPT_DIR / f"cv_{name}_s{first_seed}_f0" / f"cv_{name}_s{first_seed}_f0_train_summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing train summary for parameter count: {p}")
        param_counts[name] = int(json.loads(p.read_text(encoding="utf-8"))["trainable_params"])

    cv = cv.copy()
    cv["parameters"] = cv["model"].map(param_counts)
    best_score = float(cv["cv_rec_macro_f1_mean"].max())
    eligible = cv[cv["cv_rec_macro_f1_mean"] >= best_score - tie_tolerance].copy()
    chosen = eligible.sort_values(
        ["parameters", "cv_rec_macro_f1_std", "cv_rec_macro_f1_mean"],
        ascending=[True, True, False],
    ).iloc[0]
    best_name = str(chosen["model"])
    ho_ids = holdout_ids()

    selection_info = {
        "selected_model": best_name,
        "best_model": best_name,
        "selection_criterion": (
            "Primary: mean 3-seed OOF recording-level Macro-F1 from 2-fold condition-grouped "
            "CV strictly within the 27-recording selection pool. Models within 0.02 of the top "
            "score are statistically indistinguishable at n=27 recordings, so lower model "
            "complexity (fewest trainable parameters), then lower cross-seed std, breaks ties. "
            "Protocol/imbalance were frozen on selection-pool validation only; the 13-recording "
            "holdout was NEVER used for any selection decision and is evaluated exactly once afterwards."
        ),
        "tie_tolerance": tie_tolerance,
        "candidate_metrics": cv.to_dict(orient="records"),
        "protocol_decision": decision,
        "frozen_config": {
            "model_name": best_name,
            "protocol": decision["protocol"],
            "imbalance_strategy": decision["imbalance_strategy"],
            "exclude_mean": decision["exclude_mean"],
            "gain_augmentation": decision["gain_augmentation"],
            "max_epochs": decision["max_epochs"],
            "batch_size": decision["batch_size"],
            "lr": decision["lr"],
            "seeds": decision["seeds"],
            "use_augmentation": decision["use_augmentation"],
            "window_size": WINDOW_SIZE,
            "train_overlap": 0.5,
            "evaluation_overlap": float(EVALUATION_CONFIG.get("evaluation_overlap", 0.0)),
        },
        "holdout_ids": ho_ids,
        "selected_on": "27-recording selection pool only",
        "metrics": chosen.to_dict(),
    }
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    save_json(selection_info, FINAL_MODELS_DIR / "best_model_info.json")
    print(
        f"[SELECT] Final frozen architecture: {best_name.upper()} | "
        f"CV rec_F1={chosen['cv_rec_macro_f1_mean']:.4f} | params={param_counts[best_name]}",
        flush=True,
    )
    return selection_info


def run_holdout(
    max_epochs: int | None = None,
    seeds: list[int] | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Single final evaluation of the frozen model on the untouched 13-recording holdout."""
    info_path = FINAL_MODELS_DIR / "best_model_info.json"
    if not info_path.exists():
        raise FileNotFoundError("Run the choose stage before final holdout evaluation.")
    selection_info = json.loads(info_path.read_text(encoding="utf-8"))
    model_name = str(selection_info["selected_model"])
    decision = get_decision()
    if decision != selection_info["protocol_decision"]:
        raise AssertionError("Frozen protocol decision changed after architecture selection.")

    max_epochs = max_epochs or decision["max_epochs"]
    seeds = seeds or decision["seeds"]
    batch_size = batch_size or decision["batch_size"]
    bundle = load_bundle()
    train_df, val_df, test_df = create_condition_group_holdout_split(bundle["metadata"])
    pool = pd.concat([train_df, val_df], ignore_index=True)
    train_ids, test_ids = ids_of(pool), ids_of(test_df)
    assert_holdout_isolated(train_ids, test_ids, stage="holdout:final", allow_holdout_eval=True)

    seed_probs = []
    seed_rows = []
    primary_ckpt = None
    for seed in seeds:
        budget_cfg = make_unit_cfg(
            tag=f"final_budget_s{seed}", model_name=model_name,
            train_ids=train_ids, eval_ids=train_ids, seed=seed,
            protocol=decision["protocol"], imbalance_strategy=decision["imbalance_strategy"],
            exclude_mean=decision["exclude_mean"], gain_augmentation=decision["gain_augmentation"],
            max_epochs=max_epochs, batch_size=batch_size, lr=decision["lr"],
            use_augmentation=decision["use_augmentation"],
        )
        budget_cfg["mode"] = "budget"
        budget_cfg["budget_recordings"] = train_ids
        budget_res = run_unit(budget_cfg, HOLDOUT_DIR / f"{budget_cfg['tag']}.json", require_predictions=False)
        epoch = int(budget_res["epoch_budget"])

        tag = f"final_{model_name}_s{seed}"
        cfg = make_unit_cfg(
            tag=tag, model_name=model_name,
            train_ids=train_ids, eval_ids=test_ids, seed=seed,
            protocol=decision["protocol"], imbalance_strategy=decision["imbalance_strategy"],
            exclude_mean=decision["exclude_mean"], gain_augmentation=decision["gain_augmentation"],
            max_epochs=max_epochs, batch_size=batch_size, lr=decision["lr"],
            use_augmentation=decision["use_augmentation"],
        )
        cfg["fixed_epoch_budget"] = epoch
        cfg["allow_holdout_eval"] = True
        res = run_unit(cfg, HOLDOUT_DIR / f"{tag}.json")
        npz = np.load(res["prediction_file"])
        seed_probs.append(npz["probs"])
        labels, rec_ids = npz["labels"], npz["recording_ids"]
        del npz
        ev = res["eval_result"]
        seed_rows.append({
            "model": model_name, "seed": seed, "kind": "per_seed",
            "epoch_budget": epoch,
            "checkpoint": str(UNIT_CKPT_DIR / tag / f"{tag}_best.pt"),
            "test_win_macro_f1": ev["window_level"]["macro_f1"],
            "test_rec_macro_f1": ev["recording_level"]["macro_f1"],
            "test_rec_balanced_accuracy": ev["recording_level"]["balanced_accuracy"],
            "test_detection_balanced_accuracy": ev["recording_level_detection"]["balanced_accuracy"],
            "test_normal_false_alarms": ev["recording_level_detection"]["normal_false_alarms"],
            "test_missed_faults": ev["recording_level_detection"]["missed_faults"],
        })
        if seed == seeds[0]:
            primary_ckpt = UNIT_CKPT_DIR / tag / f"{tag}_best.pt"

    # The frozen final model is the 3-seed ensemble of this single architecture.
    # Its holdout predictions are computed exactly once here.
    probs = np.mean(seed_probs, axis=0)
    np.savez_compressed(
        HOLDOUT_DIR / "holdout_final_ensemble.npz",
        probs=probs.astype(np.float32), labels=labels, recording_ids=rec_ids,
    )
    ens = summarize_oof(probs, labels, rec_ids)
    ens_win = compute_classification_metrics(labels, np.argmax(probs, axis=1))
    if sorted(int(x) for x in np.unique(rec_ids)) != test_ids:
        raise AssertionError("Final holdout evaluation recording IDs do not match the 13 holdout IDs.")
    if ens["num_recordings"] != 13:
        raise AssertionError(f"Expected 13 holdout recordings, got {ens['num_recordings']}.")

    plot_confusion_matrix(
        ens["confusion_matrix"],
        title=f"{model_name.upper()} — Untouched Holdout (Recording Level, 3-Seed Ensemble)",
        save_path=FIGURES_DIR / f"final_holdout_cm_recording.png",
    )
    plot_confusion_matrix(
        ens_win["confusion_matrix"],
        title=f"{model_name.upper()} — Untouched Holdout (Window Level, 3-Seed Ensemble)",
        save_path=FIGURES_DIR / f"final_holdout_cm_window.png",
    )
    pd.DataFrame(ens["per_recording"]).to_csv(
        HOLDOUT_DIR / "final_holdout_recording_predictions.csv", index=False
    )
    ens_row = {
        "model": model_name, "seed": "ensemble", "kind": "final_holdout_once",
        "test_win_macro_f1": ens_win["macro_f1"],
        "test_win_balanced_accuracy": ens_win["balanced_accuracy"],
        "test_rec_macro_f1": ens["macro_f1"],
        "test_rec_macro_f1_ci_low": ens["bootstrap"]["macro_f1"]["ci_lower"],
        "test_rec_macro_f1_ci_high": ens["bootstrap"]["macro_f1"]["ci_upper"],
        "test_rec_balanced_accuracy": ens["balanced_accuracy"],
        "test_detection_balanced_accuracy": ens["detection"]["balanced_accuracy"],
        "test_normal_false_alarms": ens["detection"]["normal_false_alarms"],
        "test_missed_faults": ens["detection"]["missed_faults"],
        "test_num_recordings": ens["num_recordings"],
        "test_num_windows": ens["num_windows"],
    }
    payload = {
        "model_name": model_name,
        "evaluation": "single final evaluation on untouched 13-recording holdout",
        "frozen_config": selection_info["frozen_config"],
        "selection_info": str((FINAL_MODELS_DIR / "best_model_info.json").relative_to(PROJECT_ROOT)),
        "window_level": ens_win,
        "recording_level": ens,
        "recording_level_detection": ens["detection"],
        "recording_level_fault_only_supplementary": ens["fault_only_supplementary"],
        "per_seed": seed_rows,
        "ensemble_summary": ens_row,
        "checkpoint": str(primary_ckpt),
    }
    save_json(payload, HOLDOUT_DIR / "final_holdout_metrics.json")
    save_json(seed_rows + [ens_row], HOLDOUT_DIR / "holdout_summary.json")
    pd.DataFrame(seed_rows + [ens_row]).to_csv(HOLDOUT_DIR / "holdout_summary.csv", index=False)

    import shutil
    if primary_ckpt is None or not primary_ckpt.exists():
        raise FileNotFoundError(f"Final checkpoint missing: {primary_ckpt}")
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(primary_ckpt, FINAL_MODELS_DIR / "best_model.pt")
    shutil.copy2(primary_ckpt, CHECKPOINTS_DIR / "final_best.pt")
    selection_info["final_checkpoint"] = str((FINAL_MODELS_DIR / "best_model.pt").relative_to(PROJECT_ROOT))
    save_json(selection_info, FINAL_MODELS_DIR / "best_model_info.json")
    print(
        f"[HOLDOUT] {model_name.upper()} single final evaluation | "
        f"rec_F1={ens['macro_f1']:.4f} | bAcc={ens['balanced_accuracy']:.4f} | "
        f"det_bAcc={ens['detection']['balanced_accuracy']:.4f}",
        flush=True,
    )
    return {"payload": payload, "selection_info": selection_info}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", default="all",
        choices=["all", "ablations", "decide", "cv", "selection", "choose", "holdout", "assemble"],
    )
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    for d in (CORRECTED_DIR, ABLATIONS_DIR, CV_DIR, SELECTION_DIR, HOLDOUT_DIR, CONFIG_DIR, UNIT_CKPT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    print("=== STAGE: corrected split assignments ===", flush=True)
    write_corrected_splits()

    if args.stage in ("all", "ablations"):
        print("=== STAGE: controlled ablations ===", flush=True)
        run_ablations(max_epochs=args.max_epochs or ABLATION_MAX_EPOCHS, batch_size=args.batch_size or 64)
    if args.stage in ("all", "decide"):
        with open(ABLATIONS_DIR / "ablations_summary.json", "r", encoding="utf-8") as f:
            abl = json_load(f)
        decision = decide_protocol(abl)
        print("=== FROZEN PROTOCOL DECISION (validation only) ===", flush=True)
        print(json.dumps(decision, indent=2), flush=True)
    if args.stage in ("all", "cv"):
        print("=== STAGE: 2-fold condition-grouped CV (27-recording selection pool only) ===", flush=True)
        run_cv(max_epochs=args.max_epochs, seeds=args.seeds, batch_size=args.batch_size)
    if args.stage in ("all", "selection"):
        print("=== STAGE: selection-pool validation summary (from CV fold 0) ===", flush=True)
        run_selection(seeds=args.seeds)
    if args.stage in ("all", "choose"):
        print("=== STAGE: freeze final architecture on selection-pool CV only ===", flush=True)
        select_final_model()
    if args.stage in ("all", "holdout"):
        print("=== STAGE: untouched holdout (single final evaluation of frozen model) ===", flush=True)
        run_holdout(max_epochs=args.max_epochs, seeds=args.seeds, batch_size=args.batch_size)
    if args.stage in ("all", "assemble"):
        from scripts.assemble_corrected_results import assemble
        assemble()
    print("=== COMPLETED STAGE:", args.stage, "===", flush=True)


if __name__ == "__main__":
    main()
