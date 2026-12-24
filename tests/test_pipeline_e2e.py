"""Unit tests for Datasets, DataLoaders, training loop, evaluation, and inference."""

import numpy as np
import pandas as pd
import torch

from config.params import CLASS_NAMES, FEATURE_NAMES, WINDOW_SIZE
from src.comparison import build_comparison_table
from src.dataloader import compute_class_weights, create_dataloaders
from src.dataset import BearingWindowDataset, FeatureDataset
from src.evaluation import (
    aggregate_recording_predictions,
    compute_classification_metrics,
    compute_fault_only_metrics,
    evaluate_model_full,
)
from src.inference import predict_signal
from src.models import build_model
from src.training import load_checkpoint, save_checkpoint, train_model


def test_datasets_and_dataloaders():
    X = np.random.randn(20, WINDOW_SIZE).astype(np.float32)
    y = np.tile(np.arange(4), 5).astype(np.int64)
    ds = BearingWindowDataset(X, y)
    assert len(ds) == 20
    sig, lbl = ds[0]
    assert sig.shape == (1, WINDOW_SIZE)
    assert lbl.dtype == torch.long

    cw = compute_class_weights(y)
    assert cw.shape == (4,)

    loaders = create_dataloaders(ds, ds, ds, batch_size=8, use_weighted_sampler=True, train_labels=y)
    xb, yb = next(iter(loaders["train"]))
    assert xb.shape == (8, 1, WINDOW_SIZE)
    assert yb.shape == (8,)


def test_training_checkpoint_evaluation_and_inference_roundtrip(tmp_path):
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(32, WINDOW_SIZE)).astype(np.float32)
    y_tr = np.tile(np.arange(4), 8).astype(np.int64)
    X_va = rng.normal(size=(16, WINDOW_SIZE)).astype(np.float32)
    y_va = np.repeat(np.arange(4), 4).astype(np.int64)
    meta_va = pd.DataFrame({
        "recording_id": np.repeat([97, 105, 118, 130], 4),
        "class_label": [CLASS_NAMES[i] for i in y_va],
    })

    loaders = create_dataloaders(
        BearingWindowDataset(X_tr, y_tr),
        BearingWindowDataset(X_va, y_va),
        batch_size=8,
    )
    model = build_model("cnn1d")
    trained, hist, summary = train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        model_name="cnn1d",
        epochs=2,
        checkpoint_dir=tmp_path,
        extra_metadata={
            "normalization_protocol": "global_zscore",
            "normalization_mean": 0.0,
            "normalization_std": 1.0,
            "evaluation_stride": 1024,
        },
        device=torch.device("cpu"),
        verbose=False,
    )
    assert len(hist["train_loss"]) == 2
    ckpt_path = tmp_path / "cnn1d_best.pt"
    assert ckpt_path.exists()

    # Load checkpoint into fresh model
    fresh = build_model("cnn1d")
    ckpt, loaded = load_checkpoint(ckpt_path, model=fresh)
    assert ckpt["model_name"] == "cnn1d"
    assert loaded is not None

    # Full evaluation (window + recording)
    ev = evaluate_model_full(trained, loaders["val"], meta_va, device=torch.device("cpu"))
    assert 0.0 <= ev["window_level"]["macro_f1"] <= 1.0
    assert 0.0 <= ev["recording_level"]["macro_f1"] <= 1.0
    assert len(ev["recording_level"]["per_recording"]) == 4

    # Inference on synthetic signal
    raw_sig = rng.normal(size=4096).astype(np.float64)
    res = predict_signal(
        raw_signal=raw_sig,
        original_sampling_rate=12000,
        checkpoint_path=ckpt_path,
        preprocessing_stats={"normalization_mean": 0.0, "normalization_std": 1.0, "target_sampling_rate": 12000},
    )
    assert res["predicted_class"] in CLASS_NAMES
    assert np.isclose(sum(res["class_probabilities"].values()), 1.0, atol=1e-4)
    assert res["num_windows"] >= 1


def test_recording_aggregation_logic():
    probs = np.array([
        [0.9, 0.05, 0.03, 0.02],
        [0.8, 0.10, 0.05, 0.05],
        [0.1, 0.70, 0.10, 0.10],
        [0.1, 0.80, 0.05, 0.05],
        [0.05, 0.10, 0.80, 0.05],
        [0.05, 0.05, 0.10, 0.80],
    ])
    labels = np.array([0, 0, 1, 1, 2, 3])
    rec_ids = np.array([97, 97, 105, 105, 118, 130])
    rec = aggregate_recording_predictions(probs, labels, rec_ids)
    assert rec["accuracy"] == 1.0
    assert rec["macro_f1"] == 1.0
    assert len(rec["per_recording"]) == 4


def test_fault_only_metrics_excludes_normal_ground_truth():
    # Ground truth: 2 Normal (one misclassified as Inner_Race!), 3 Fault samples all correct
    y_true = np.array([0, 0, 1, 2, 3])
    y_pred = np.array([1, 0, 1, 2, 3])
    fault_res = compute_fault_only_metrics(y_true, y_pred)
    assert fault_res["num_fault_samples"] == 3
    assert fault_res["accuracy"] == 1.0
    assert fault_res["macro_f1"] == 1.0
    assert fault_res["fault_misclassified_as_normal"] == 0

    # Fault sample misclassified as Normal is counted as a fault-only error
    y_true2 = np.array([0, 1, 2, 3])
    y_pred2 = np.array([0, 0, 2, 3])
    fault_res2 = compute_fault_only_metrics(y_true2, y_pred2)
    assert fault_res2["fault_misclassified_as_normal"] == 1
    assert np.isclose(fault_res2["accuracy"], 2.0 / 3.0)


def test_final_best_model_checkpoint_matches_info():
    from config import params
    from src.utils.io import load_json

    best_info_path = params.FINAL_MODELS_DIR / "best_model_info.json"
    best_ckpt_path = params.FINAL_MODELS_DIR / "best_model.pt"
    if not best_info_path.exists() or not best_ckpt_path.exists():
        return
    from src.inference import validate_checkpoint_metadata

    info = load_json(best_info_path)
    selected = info.get("selected_model", info.get("best_model"))
    ckpt, _ = load_checkpoint(best_ckpt_path, device=torch.device("cpu"))
    meta = validate_checkpoint_metadata(ckpt)
    assert ckpt["model_name"] == selected
    kwargs = dict(meta["model_config"])
    kwargs["num_classes"] = len(CLASS_NAMES)
    if selected == "ann":
        kwargs["input_dim"] = len(meta["feature_names"])
    model = build_model(selected, **kwargs)
    _, loaded = load_checkpoint(best_ckpt_path, model=model, device=torch.device("cpu"))
    out = loaded(torch.randn(2, 1, WINDOW_SIZE)) if selected != "ann" else loaded(torch.randn(2, len(meta["feature_names"])))
    assert out.shape == (2, len(CLASS_NAMES))
