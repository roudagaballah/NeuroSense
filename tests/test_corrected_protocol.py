"""Tests for corrected normalization, recording-balanced weighting, and checkpoint-driven inference."""

import numpy as np
import pandas as pd
import pytest
import torch

from config.params import CLASS_NAMES, NORMALIZATION_PROTOCOLS
from src.cv import prepare_partition
from src.dataloader import compute_recording_balanced_weights, make_recording_balanced_sampler
from src.evaluation import bootstrap_recording_confidence_interval
from src.normalization import fit_global_zscore, normalize_signal, normalize_windows
from src.training import save_checkpoint
from src.inference import predict_signal
from src.models.registry import build_model


def _synthetic_bundle():
    rng = np.random.default_rng(7)
    # Four recordings: 2 Normal (low amplitude) and 2 fault (higher amplitude).
    signals = {
        97: rng.normal(0.05, 0.10, 4096),
        98: rng.normal(0.06, 0.11, 4096),
        105: rng.normal(0.02, 0.35, 4096),
        209: rng.normal(-0.01, 0.40, 4096),
    }
    meta = pd.DataFrame([
        {"recording_id": 97, "class_label": "Normal", "fault_diameter": np.nan, "load_hp": 0},
        {"recording_id": 98, "class_label": "Normal", "fault_diameter": np.nan, "load_hp": 1},
        {"recording_id": 105, "class_label": "Inner_Race", "fault_diameter": 0.007, "load_hp": 1},
        {"recording_id": 209, "class_label": "Ball", "fault_diameter": 0.021, "load_hp": 1},
        {"recording_id": 118, "class_label": "Outer_Race", "fault_diameter": 0.014, "load_hp": 2},
    ])
    signals[118] = rng.normal(0.03, 0.30, 4096)
    return signals, meta


def test_all_normalization_protocols_are_finite_and_per_window_removes_amplitude():
    signals, meta = _synthetic_bundle()
    mean, std = fit_global_zscore({97: signals[97], 98: signals[98]})
    assert set(NORMALIZATION_PROTOCOLS) == {
        "global_zscore", "centered_global_zscore", "per_recording_zscore",
        "per_window_zscore", "global_zscore_gain_aug",
    }
    for protocol in NORMALIZATION_PROTOCOLS:
        s = normalize_signal(signals[105], protocol=protocol, mean=mean, std=std)
        assert np.all(np.isfinite(s))
    raw_rms = np.sqrt(np.mean(signals[97] ** 2)), np.sqrt(np.mean(signals[105] ** 2))
    assert raw_rms[0] < raw_rms[1]
    win_norm = normalize_windows(np.stack([signals[97][:1024], signals[105][:1024]]))
    rms = np.sqrt(np.mean(win_norm ** 2, axis=1))
    assert np.allclose(rms, 1.0, atol=1e-4)
    assert np.allclose(np.mean(win_norm, axis=1), 0.0, atol=1e-5)


def test_recording_balanced_weights_equalize_recording_mass():
    y = np.repeat(np.arange(4), 8).astype(np.int64)
    rec_ids = np.array([97] * 4 + [98] * 4 + [105] * 8 + [118] * 8 + [209] * 8)
    w = compute_recording_balanced_weights(rec_ids, y)
    masses = {rid: float(w[rec_ids == rid].sum()) for rid in np.unique(rec_ids)}
    class_masses = {c: float(w[y == c].sum()) for c in np.unique(y)}
    assert len(set(round(v, 6) for v in class_masses.values())) == 1
    assert np.isclose(masses[97], masses[98])  # recordings within class 0 contribute equally
    sampler = make_recording_balanced_sampler(rec_ids, y)
    assert len(sampler) == len(y)


def test_prepare_partition_eval_windows_non_overlapping_and_no_combined_imbalance():
    signals, meta = _synthetic_bundle()
    train_meta = meta[meta["recording_id"].isin([97, 105, 118])]
    eval_meta = meta[meta["recording_id"].isin([98, 209])]
    data = prepare_partition(
        signals, train_meta, eval_meta,
        protocol="per_window_zscore", window_size=1024,
        train_overlap=0.5, evaluation_overlap=0.0,
        imbalance_strategy="recording_balanced_sampler", exclude_mean=True,
    )
    assert data.X_train.shape[1] == 1024
    assert data.X_eval.shape[1] == 1024
    starts = data.meta_eval["start_sample"].to_numpy()
    assert np.all(np.diff(starts[data.meta_eval["recording_id"].to_numpy() == 98]) == 1024)
    assert data.use_recording_balanced_sampler is True
    assert data.class_weights is None  # weighted loss + weighted sampler must never combine

    with pytest.raises(ValueError, match="overlap"):
        prepare_partition(signals, train_meta, train_meta, protocol="global_zscore")


def test_bootstrap_confidence_interval_recomputes_exact_point_estimate():
    y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    y_pred = np.array([0, 1, 1, 1, 2, 3, 3, 3])
    res = bootstrap_recording_confidence_interval(y_true, y_pred, "macro_f1", n_iterations=200)
    assert 0.0 <= res["ci_lower"] <= res["point_estimate"] <= res["ci_upper"] <= 1.0
    assert res["ci_lower"] < res["point_estimate"]


def test_checkpoint_driven_inference_reads_protocol_and_window_settings(tmp_path):
    model = build_model("cnn1d", num_classes=len(CLASS_NAMES))
    ckpt_path = save_checkpoint(
        model=model, save_path=tmp_path / "cnn1d_best.pt", model_name="cnn1d",
        metadata={
            "normalization_protocol": "global_zscore",
            "normalization_mean": 0.0,
            "normalization_std": 1.0,
            "window_size": 1024,
            "evaluation_stride": 1024,
            "apply_filtering": False,
            "anti_alias_cutoff_hz": None,
            "target_sampling_rate": 12000,
            "signal_channel": "DE",
        },
    )
    raw = np.random.default_rng(0).normal(size=4096)
    res = predict_signal(
        raw_signal=raw,
        original_sampling_rate=12000,
        checkpoint_path=ckpt_path,
        preprocessing_stats={"normalization_mean": 99.0, "normalization_std": 99.0, "target_sampling_rate": 12000},
        device=torch.device("cpu"),
    )
    assert res["normalization_protocol"] == "global_zscore"
    assert res["normalization_mean"] == 0.0
    assert res["window_size"] == 1024
    assert res["stride"] == 1024
    assert res["num_windows"] == 4  # non-overlapping checkpoint stride
