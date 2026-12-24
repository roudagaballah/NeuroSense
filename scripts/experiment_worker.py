"""Single-training-unit worker for corrected NeuroSense experiments.

Each invocation trains exactly one (model, partition, seed) unit in a fresh
process and writes a JSON result plus an NPZ prediction file. Isolating units
avoids a Windows CUDA driver teardown fault observed when multiple PyTorch
models are trained sequentially in one interpreter.
"""

import argparse
import gc
import json
from pathlib import Path
import pickle
import sys
import traceback

import numpy as np
import torch

from config.params import PROCESSED_DATA_DIR
from src.cv import train_on_partition_with_inner_epoch_budget
from src.utils.io import save_json


def _cleanup_cuda() -> None:
    """Release CUDA resources explicitly before interpreter teardown on Windows."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        gc.collect()


def _run_budget_unit(cfg: dict, resampled: dict[int, np.ndarray], metadata) -> tuple[int, dict]:
    """Isolate inner-split model/data locals so CUDA objects are freed on return."""
    from src.cv import inner_validation_best_epoch
    from src.utils.device import get_device

    budget_ids = set(int(x) for x in cfg["budget_recordings"])
    budget_meta = metadata[metadata["recording_id"].isin(budget_ids)].copy()
    return inner_validation_best_epoch(
        model_name=cfg["model_name"],
        resampled_signals=resampled,
        outer_train_meta=budget_meta,
        protocol=cfg.get("protocol", "global_zscore"),
        window_size=int(cfg.get("window_size", 1024)),
        train_overlap=float(cfg.get("train_overlap", 0.5)),
        evaluation_overlap=float(cfg.get("evaluation_overlap", 0.0)),
        imbalance_strategy=cfg.get("imbalance_strategy", "recording_balanced_sampler"),
        exclude_mean=bool(cfg.get("exclude_mean", False)),
        apply_filtering=bool(cfg.get("apply_filtering", False)),
        epochs=int(cfg.get("max_epochs", 25)),
        batch_size=int(cfg.get("batch_size", 64)),
        lr=float(cfg.get("lr", 1e-3)),
        seed=int(cfg["seed"]),
        device=get_device(),
        use_augmentation=bool(cfg.get("use_augmentation", True)),
        gain_augmentation=bool(cfg.get("gain_augmentation", False)),
        patience=int(10 ** 6),
        checkpoint_dir=cfg["checkpoint_dir"],
        tag=cfg["tag"],
    )


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to a JSON unit config.")
    parser.add_argument("--out", required=True, help="Path for JSON result output.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with open(PROCESSED_DATA_DIR / "preprocessing_bundle.pkl", "rb") as f:
            bundle = pickle.load(f)
        metadata = bundle["metadata"]
        resampled = {int(k): np.asarray(v, dtype=np.float64) for k, v in bundle["resampled_signals"].items()}

        train_ids = set(int(x) for x in cfg["train_recordings"])
        eval_ids = set(int(x) for x in cfg["eval_recordings"])
        train_meta = metadata[metadata["recording_id"].isin(train_ids)].copy()
        eval_meta = metadata[metadata["recording_id"].isin(eval_ids)].copy()
        if len(train_meta) != len(train_ids) or len(eval_meta) != len(eval_ids):
            raise ValueError("Requested recording IDs are missing from metadata.")

        if cfg.get("mode") == "budget":
            epoch, info = _run_budget_unit(cfg, resampled, metadata)
            payload = {"status": "ok", "config": cfg, "unit_tag": cfg["tag"],
                       "epoch_budget": epoch, "inner_info": _json_safe(info)}
            save_json(payload, out_path)
            print(f"[WORKER BUDGET OK] {cfg['tag']} -> epoch {epoch}", flush=True)
            _cleanup_cuda()
            sys.stdout.flush()
            sys.stderr.flush()
            return

        result = train_on_partition_with_inner_epoch_budget(
            model_name=cfg["model_name"],
            resampled_signals=resampled,
            train_meta=train_meta,
            eval_meta=eval_meta,
            epoch_budget=cfg.get("fixed_epoch_budget"),
            protocol=cfg.get("protocol", "global_zscore"),
            window_size=int(cfg.get("window_size", 1024)),
            train_overlap=float(cfg.get("train_overlap", 0.5)),
            evaluation_overlap=float(cfg.get("evaluation_overlap", 0.0)),
            imbalance_strategy=cfg.get("imbalance_strategy", "recording_balanced_sampler"),
            exclude_mean=bool(cfg.get("exclude_mean", False)),
            apply_filtering=bool(cfg.get("apply_filtering", False)),
            max_epochs=int(cfg.get("max_epochs", 25)),
            batch_size=int(cfg.get("batch_size", 64)),
            lr=float(cfg.get("lr", 1e-3)),
            seed=int(cfg["seed"]),
            use_augmentation=bool(cfg.get("use_augmentation", True)),
            gain_augmentation=bool(cfg.get("gain_augmentation", False)),
            checkpoint_dir=cfg["checkpoint_dir"],
            tag=cfg["tag"],
            verbose=False,
        )
        ev = result["eval_result"]
        npz_path = out_path.with_suffix(".npz")
        np.savez_compressed(
            npz_path,
            probs=ev["probs"].astype(np.float32),
            preds=ev["preds"].astype(np.int64),
            labels=ev["labels"].astype(np.int64),
            recording_ids=result["eval_data"].meta_eval["recording_id"].to_numpy(dtype=np.int64),
            start_samples=result["eval_data"].meta_eval["start_sample"].to_numpy(dtype=np.int64),
        )

        payload = {
            "status": "ok",
            "config": cfg,
            "unit_tag": cfg["tag"],
            "inner_info": _json_safe(result["inner_info"]),
            "summary": _json_safe(result["summary"]),
            "recording_counts": _json_safe(result["recording_counts"]),
            "window_counts": _json_safe(result["window_counts"]),
            "class_weights_used": _json_safe(result["class_weights_used"]),
            "eval_result": {
                k: _json_safe(v) for k, v in ev.items()
                if k not in ("probs", "preds", "labels")
            },
            "prediction_file": str(npz_path),
        }
        save_json(payload, out_path)
        print(f"[WORKER OK] {cfg['tag']} -> {out_path}", flush=True)
    except Exception:
        traceback.print_exc()
        save_json({"status": "error", "config": cfg, "traceback": traceback.format_exc()}, out_path)
        sys.stdout.flush()
        sys.stderr.flush()
        raise

    del result
    _cleanup_cuda()
    sys.stdout.flush()
    sys.stderr.flush()


if __name__ == "__main__":
    main()
