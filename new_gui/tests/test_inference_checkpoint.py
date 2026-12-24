"""Checkpoint-driven inference, preprocessing consistency, and input validation tests."""

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.io import savemat

from config.params import CLASS_NAMES, WINDOW_SIZE
from src.cv import prepare_partition
from src.features_extraction import get_active_feature_names
from src.inference import parse_uploaded_signal, predict_signal, validate_checkpoint_metadata
from src.models.registry import build_model
from src.training import save_checkpoint
from src.utils.io import save_json


def _base_metadata():
    return {
        "normalization_protocol": "per_window_zscore",
        "normalization_mean": 0.0,
        "normalization_std": 1.0,
        "window_size": 1024,
        "window_stride": 512,
        "evaluation_stride": 1024,
        "target_sampling_rate": 12000,
        "apply_filtering": False,
        "anti_alias_cutoff_hz": None,
        "signal_channel": "DE",
    }


def _save_ckpt(tmp_path, model_name="cnn1d", extra=None):
    meta = _base_metadata()
    if model_name == "ann":
        n_feat = len(get_active_feature_names(exclude_mean=True))
        model = build_model(model_name, input_dim=n_feat)
        meta.update({
            "exclude_mean": True,
            "feature_names": list(get_active_feature_names(exclude_mean=True)),
            "feature_scaler_mean": [0.0] * n_feat,
            "feature_scaler_scale": [1.0] * n_feat,
        })
    else:
        model = build_model(model_name)
    if extra:
        meta.update(extra)
    return save_checkpoint(model, tmp_path / f"{model_name}_best.pt", model_name=model_name, metadata=meta)


def test_checkpoint_metadata_strictness(tmp_path):
    ckpt_path = _save_ckpt(tmp_path)
    ckpt, _ = torch.load(ckpt_path, map_location="cpu", weights_only=False), None
    meta = validate_checkpoint_metadata(ckpt)
    assert meta["evaluation_stride"] == 1024
    assert meta["class_names"] == CLASS_NAMES

    del ckpt["evaluation_stride"]
    with pytest.raises(ValueError, match="Incomplete checkpoint metadata"):
        validate_checkpoint_metadata(ckpt)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt["normalization_protocol"] = "global_zscore"
    del ckpt["normalization_mean"]
    with pytest.raises(ValueError, match="requires normalization_mean"):
        validate_checkpoint_metadata(ckpt)


def test_per_window_inference_matches_partition_preprocessing(tmp_path):
    rng = np.random.default_rng(3)
    signals = {
        97: rng.normal(0.0, 0.2, 8192),
        105: rng.normal(0.0, 0.8, 8192),
        118: rng.normal(0.0, 0.7, 8192),
        130: rng.normal(0.0, 0.9, 8192),
    }
    meta = pd.DataFrame([
        {"recording_id": 97, "class_label": "Normal", "fault_diameter": np.nan, "load_hp": 0},
        {"recording_id": 105, "class_label": "Inner_Race", "fault_diameter": 0.007, "load_hp": 1},
        {"recording_id": 118, "class_label": "Ball", "fault_diameter": 0.007, "load_hp": 1},
        {"recording_id": 130, "class_label": "Outer_Race", "fault_diameter": 0.007, "load_hp": 1},
    ])
    data = prepare_partition(
        signals, meta.iloc[:1], meta.iloc[1:], protocol="per_window_zscore",
        window_size=WINDOW_SIZE, train_overlap=0.5, evaluation_overlap=0.0,
    )
    ckpt_path = _save_ckpt(tmp_path)
    res = predict_signal(
        raw_signal=signals[105], original_sampling_rate=12000,
        checkpoint_path=ckpt_path, device=torch.device("cpu"),
    )
    assert res["num_windows"] == len(data.X_eval) // 3  # one eval recording (105)
    assert res["normalization_protocol"] == "per_window_zscore"
    assert res["stride"] == 1024
    assert np.isclose(np.sum(np.mean(res["window_probabilities"], axis=0)), 1.0, atol=1e-6)
    assert np.isclose(res["prediction_score"], max(res["class_probabilities"].values()), atol=1e-6)
    assert "confidence" not in res  # never label uncalibrated softmax as confidence


def test_ann_checkpoint_scaler_and_feature_consistency(tmp_path):
    ckpt_path = _save_ckpt(tmp_path, model_name="ann")
    raw = np.random.default_rng(5).normal(size=4096)
    res = predict_signal(raw, 12000, ckpt_path, device=torch.device("cpu"))
    assert res["exclude_mean"] is True
    assert res["num_windows"] == 4
    assert res["model_name"] == "ann"

    # Mismatched feature configuration must fail loudly.
    bad = _save_ckpt(
        tmp_path, model_name="ann",
        extra={"exclude_mean": False, "feature_names": list(get_active_feature_names(exclude_mean=True))},
    )
    with pytest.raises(ValueError, match="feature names"):
        predict_signal(raw, 12000, bad, device=torch.device("cpu"))

    incomplete = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    del incomplete["feature_scaler_scale"]
    bad_path = tmp_path / "incomplete_ann.pt"
    torch.save(incomplete, bad_path)
    with pytest.raises(ValueError, match="ANN checkpoint missing"):
        validate_checkpoint_metadata(incomplete)


def test_parse_uploaded_signal_sampling_rate_validation():
    rng = np.random.default_rng(9)
    sig = rng.normal(size=4096)
    buf = __import__("io").BytesIO()
    savemat(buf, {"X105_DE_time": sig})
    _, info = parse_uploaded_signal(buf.getvalue(), "X105_DE_time.mat", channel="DE")
    assert info["sampling_rate"] == 12000
    assert info["requires_sampling_rate"] is False

    buf = __import__("io").BytesIO()
    savemat(buf, {"X098_DE_time": sig})
    _, info = parse_uploaded_signal(buf.getvalue(), "X098_DE_time.mat", channel="DE")
    assert info["sampling_rate"] == 48000

    npy = __import__("io").BytesIO()
    np.save(npy, sig)
    _, info = parse_uploaded_signal(npy.getvalue(), "signal.npy")
    assert info["requires_sampling_rate"] is True
    assert info["sampling_rate"] is None
    _, info = parse_uploaded_signal(npy.getvalue(), "signal.npy", sampling_rate=12000)
    assert info["sampling_rate"] == 12000

    csv_bytes = pd.DataFrame({"DE": sig}).to_csv(index=False).encode("utf-8")
    _, info = parse_uploaded_signal(csv_bytes, "signal.csv", sampling_rate=12000)
    assert info["sampling_rate"] == 12000
    assert info["csv_column"] == "DE"

    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_uploaded_signal(b"abc", "signal.txt")
    short = __import__("io").BytesIO()
    np.save(short, sig[:100])
    with pytest.raises(ValueError, match="too short"):
        parse_uploaded_signal(short.getvalue(), "short.npy")


def test_invalid_sampling_rate_and_incompatible_stride(tmp_path):
    ckpt_path = _save_ckpt(tmp_path)
    raw = np.random.default_rng(1).normal(size=4096)
    with pytest.raises(ValueError, match="positive original_sampling_rate"):
        predict_signal(raw, 0, ckpt_path, device=torch.device("cpu"))
    with pytest.raises(ValueError, match="incompatible with checkpoint"):
        predict_signal(raw, 12000, ckpt_path, stride=512, device=torch.device("cpu"))
