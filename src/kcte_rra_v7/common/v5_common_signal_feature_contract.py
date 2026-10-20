#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v5_common_signal_feature_contract_v2.py

V5 common signal / sensor / window / feature contract utilities.

This file is intended to be the single shared source for formal V5 signal
feature extraction after the MCC5/Aalto inconsistency incidents.

Design target
-------------
1. Dataset-specific parts remain in DatasetContract:
   - sensor names and raw sources
   - raw record unit
   - window size and step size
   - label / condition / concept columns

2. Shared locked parts are implemented once:
   - per-window signal cleaning and standardization
   - canonical F75 time-WPT extraction
   - derived C75 / C63 / C54 / C39 policies
   - sensor-selection audit feature extraction
   - split/test guards and basic feature validation

3. Alignment priority:
   This version follows the V5_00M / V5_08C style pipeline:
       raw signal -> canonical F75 = 3 sensors * (11 time + 14 WPT)
       F75 -> C63_no_constant_time by policy

   The Aalto external main line is already locked around the V5_08C style
   extraction; therefore this common file intentionally aligns to that route.

Important naming rule
---------------------
- `support usability` is NOT handled in this file.
- This file only defines signal / sensor / feature contracts.
- BSM and feature-space support audit must use the separate BSM utility file.

Dependencies
------------
Required: numpy, pandas, PyWavelets.
Optional: scipy for Paderborn .mat loading and scipy.stats skew/kurtosis style.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

try:
    import pywt
except Exception as exc:  # pragma: no cover
    pywt = None
    PYWT_IMPORT_ERROR = repr(exc)
else:
    PYWT_IMPORT_ERROR = ""

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None


# =============================================================================
# 0. Formal guards
# =============================================================================

FORBIDDEN_FORMAL_INPUT_TOKENS: Tuple[str, ...] = (
    "data/v3",
    "data\\v3",
    "data/kcte_rra_v3",
    "data\\kcte_rra_v3",
    "outputs/kcte_rra_v3",
    "outputs\\kcte_rra_v3",
    "src/kcte_rra_v3",
    "src\\kcte_rra_v3",
    "archive_before_rebuild",
    "archive_v3_contaminated",
    "old_data",
    "old_outputs",
    "old_src",
    "cache",
    "caches",
    "kcte_rra_v4_rawlocked",
    "raw_derived_c63_like",
    "dataset_native_compact_time_wpt",
    "sensor_selection_trainval_only",  # sensor audit features are not formal classifier features
)


def norm_path(path: Union[str, Path]) -> str:
    """Return a stable display path using the current OS separator."""
    return str(Path(path)).replace("/", os.sep)


def _norm_for_guard(path: Union[str, Path]) -> str:
    return str(path).replace("\\", "/").lower()


def sha256_file(path: Union[str, Path], max_size: int = 512 * 1024 * 1024) -> str:
    """SHA256 for small/medium files; skip extremely large files by default."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    if p.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_formal_input_path_allowed(
    path: Union[str, Path],
    *,
    allow_sensor_selection_artifacts: bool = False,
    context: str = "formal_feature_extraction",
) -> None:
    """Reject obvious old/archive/cache/sensor-audit inputs for formal feature extraction.

    This is a lightweight guard, not a full data-governance replacement.
    Formal scripts should still write manifest / input hashes / feature contracts.
    """
    s = _norm_for_guard(path)
    forbidden = list(FORBIDDEN_FORMAL_INPUT_TOKENS)
    if allow_sensor_selection_artifacts:
        forbidden = [x for x in forbidden if x != "sensor_selection_trainval_only"]
    hits = [tok for tok in forbidden if tok.replace("\\", "/").lower() in s]
    if hits:
        raise ValueError(f"Forbidden formal input path during {context}: {path}; hits={hits}")


def assert_no_test_rows(
    df: pd.DataFrame,
    split_col: str = "fixed_split",
    allowed_splits: Sequence[str] = ("train_pool", "val"),
    context: str = "selection_or_tuning",
) -> None:
    """Fail if selection/tuning dataframe contains a disallowed split such as test."""
    if split_col not in df.columns:
        raise KeyError(f"Missing split column: {split_col}")
    found = set(df[split_col].dropna().astype(str).unique())
    bad = sorted(found - set(map(str, allowed_splits)))
    if bad:
        raise ValueError(
            f"Disallowed split rows during {context}: {bad}; "
            f"allowed={list(allowed_splits)}"
        )


# =============================================================================
# 1. Dataset contracts
# =============================================================================

@dataclass(frozen=True)
class SensorSpec:
    name: str
    source: str
    role: str = "main_signal"
    notes: str = ""


@dataclass(frozen=True)
class WindowSpec:
    window_size: int
    step_size: int
    drop_last: bool = True
    overlap_ratio: Optional[float] = None
    notes: str = ""


@dataclass(frozen=True)
class FeatureSpec:
    """Locked V5 time-WPT feature settings.

    F75 is the canonical parent feature set:
      per sensor = 11 time + 14 WPT = 25
      3 sensors = 75

    C63_no_constant_time is derived from F75:
      per sensor = 7 shape/impulsive time + 14 WPT = 21
      3 sensors = 63
    """

    canonical_parent: str = "F75_clean_time_wpt"
    main_feature_set: str = "C63_no_constant_time"
    wavelet: str = "db4"
    wpt_level: int = 3
    wpt_mode: str = "symmetric"
    wpt_order: str = "freq"
    standardize_each_window: bool = True
    parent_features_per_channel: int = 25
    c63_features_per_channel: int = 21
    notes: str = "V5_00M / V5_08C aligned F75-derived time-WPT contract."


@dataclass(frozen=True)
class DatasetContract:
    dataset: str
    record_unit: str
    label_col: str
    condition_cols: Tuple[str, ...]
    concept_col: str
    sensors: Tuple[SensorSpec, ...]
    window: WindowSpec
    feature: FeatureSpec = field(default_factory=FeatureSpec)
    split_col: str = "fixed_split"
    split_unit: str = "file"
    notes: str = ""

    def sensor_names(self) -> List[str]:
        return [s.name for s in self.sensors]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def sha256(self) -> str:
        text = json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_dataset_contract(dataset: str) -> DatasetContract:
    """Return the current V5 dataset-specific signal/feature contract."""
    key = dataset.strip().lower()

    if key == "mcc5":
        return DatasetContract(
            dataset="MCC5",
            record_unit="raw_csv_file",
            label_col="label_8class",
            condition_cols=("speed_condition", "load_condition"),
            concept_col="label_speed_load",
            sensors=(
                SensorSpec("gearbox_vibration_x", "csv_column:gearbox_vibration_x", "main_gearbox_vibration"),
                SensorSpec("gearbox_vibration_y", "csv_column:gearbox_vibration_y", "main_gearbox_vibration"),
                SensorSpec("gearbox_vibration_z", "csv_column:gearbox_vibration_z", "main_gearbox_vibration"),
            ),
            window=WindowSpec(8192, 16384, True, None, "MCC5 V5 window contract."),
            split_col="fixed_split",
            split_unit="file_key",
            notes=(
                "MCC5 formal main sensors are gearbox_xyz. "
                "Speed/torque/condition fields are metadata, not classifier input features. "
                "Main MCC5 tables still need formal rerun."
            ),
        )

    if key == "aalto":
        return DatasetContract(
            dataset="Aalto",
            record_unit="raw_csv_file",
            label_col="label_detail",
            condition_cols=("speed_condition", "load_condition"),
            concept_col="label_speed_load",
            sensors=(
                SensorSpec("acc3", "csv_column:acc3", "main_accelerometer"),
                SensorSpec("acc4", "csv_column:acc4", "main_accelerometer"),
                SensorSpec("acc1", "csv_column:acc1", "main_accelerometer"),
            ),
            window=WindowSpec(4096, 2048, True, 0.5, "Aalto formal 3012 Hz train/val-only top-3 contract."),
            split_col="fixed_split",
            split_unit="file_key",
            notes=(
                "Aalto main external feature route is V5_08C-style, derived from V5_00M. "
                "C63 is selected by MCC5 policy alignment, not Aalto validation accuracy."
            ),
        )

    if key == "paderborn":
        return DatasetContract(
            dataset="Paderborn",
            record_unit="mat_measurement_record_SIGNAL_OK",
            label_col="label_family4",
            condition_cols=("condition_id",),
            concept_col="concept_main_condition",
            sensors=(
                SensorSpec("phase_current_1", "mat_path:Y[1].Data", "main_current"),
                SensorSpec("phase_current_2", "mat_path:Y[2].Data", "main_current"),
                SensorSpec("vibration_1", "mat_path:Y[6].Data", "main_vibration"),
            ),
            window=WindowSpec(8192, 8192, True, 0.0, "Paderborn SIGNAL_OK non-overlap contract."),
            split_col="fixed_split",
            split_unit="bearing_code",
            notes=(
                "Use SIGNAL_OK only. Split must be bearing-code-disjoint. "
                "Use normalized signal paths Y[1]/Y[2]/Y[6]."
            ),
        )

    raise ValueError(f"Unsupported dataset={dataset!r}; expected MCC5, Aalto, or Paderborn.")


# =============================================================================
# 2. Windowing
# =============================================================================

@dataclass(frozen=True)
class WindowSlice:
    window_index: int
    start: int
    end: int


def make_window_slices(
    n_samples: int,
    window_size: int,
    step_size: int,
    drop_last: bool = True,
) -> List[WindowSlice]:
    """Build deterministic window slices, aligned with V5 scripts."""
    if n_samples <= 0:
        return []
    if window_size <= 0 or step_size <= 0:
        raise ValueError("window_size and step_size must be positive.")

    rows: List[WindowSlice] = []
    idx = 0
    start = 0
    while start < n_samples:
        end = start + window_size
        if end > n_samples:
            if drop_last:
                break
            start = max(0, n_samples - window_size)
            end = n_samples
            if rows and start <= rows[-1].start:
                break
        rows.append(WindowSlice(idx, int(start), int(end)))
        idx += 1
        start += step_size
    return rows


# =============================================================================
# 3. Canonical F75 and derived feature policies
# =============================================================================

TIME_FEATURE_NAMES: Tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "variance",
    "skewness",
    "kurtosis",
    "peak_to_peak",
    "crest_factor",
    "impulse_factor",
    "clearance_factor",
    "waveform_factor",
)

WPT_FEATURE_NAMES: Tuple[str, ...] = (
    "wpt_band_0_energy_ratio",
    "wpt_band_1_energy_ratio",
    "wpt_band_2_energy_ratio",
    "wpt_band_3_energy_ratio",
    "wpt_band_4_energy_ratio",
    "wpt_band_5_energy_ratio",
    "wpt_band_6_energy_ratio",
    "wpt_band_7_energy_ratio",
    "wpt_low_band_energy_ratio",
    "wpt_mid_band_energy_ratio",
    "wpt_high_band_energy_ratio",
    "wpt_energy_entropy",
    "wpt_max_band_energy_ratio",
    "wpt_max_band_index",
)

TIME_KEEP_SHAPE_IMPULSIVE: Tuple[str, ...] = (
    "skewness",
    "kurtosis",
    "peak_to_peak",
    "crest_factor",
    "impulse_factor",
    "clearance_factor",
    "waveform_factor",
)

WPT_BAND_RATIO_FEATURES: Tuple[str, ...] = tuple(f"wpt_band_{i}_energy_ratio" for i in range(8))
WPT_DERIVED_LOW_MID_HIGH: Tuple[str, ...] = (
    "wpt_low_band_energy_ratio",
    "wpt_mid_band_energy_ratio",
    "wpt_high_band_energy_ratio",
)
WPT_SUMMARY_FEATURES: Tuple[str, ...] = (
    "wpt_energy_entropy",
    "wpt_max_band_energy_ratio",
    "wpt_max_band_index",
)
WPT_NONREDUNDANT_KEEP: Tuple[str, ...] = WPT_BAND_RATIO_FEATURES + WPT_SUMMARY_FEATURES
WPT_PHYSICAL_SUMMARY_KEEP: Tuple[str, ...] = WPT_DERIVED_LOW_MID_HIGH + WPT_SUMMARY_FEATURES

FEATURE_POLICIES: Tuple[str, ...] = (
    "C75_full",
    "C63_no_constant_time",
    "C54_nonredundant_wpt",
    "C39_physical_summary",
)


def clean_signal(x: Union[np.ndarray, Sequence[float]]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def standardize_clean(x: Union[np.ndarray, Sequence[float]], eps: float = 1e-12) -> np.ndarray:
    """V5_00M/V5_08C-style window-level clean -> zero-mean -> unit-std."""
    arr = clean_signal(x)
    arr = arr - float(np.mean(arr))
    sd = float(np.std(arr))
    if np.isfinite(sd) and sd > eps:
        arr = arr / sd
    return arr


def safe_divide(a: float, b: float, eps: float = 1e-12) -> float:
    return float(a / (b + eps))


def extract_time_features_11(x: Union[np.ndarray, Sequence[float]]) -> Dict[str, float]:
    """Extract the V5_00M/V5_08C 11 time features from one standardized channel window."""
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("Empty window.")

    abs_arr = np.abs(arr)
    mean_val = float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr ** 2)))
    std = float(np.std(arr))
    var = float(np.var(arr))

    if scipy_stats is not None:
        sk = float(np.nan_to_num(scipy_stats.skew(arr), nan=0.0, posinf=0.0, neginf=0.0))
        ku = float(np.nan_to_num(scipy_stats.kurtosis(arr, fisher=False), nan=0.0, posinf=0.0, neginf=0.0))
    else:
        if std > 1e-12:
            z = (arr - mean_val) / std
            sk = float(np.mean(z ** 3))
            ku = float(np.mean(z ** 4))
        else:
            sk = 0.0
            ku = 0.0

    peak_to_peak = float(np.ptp(arr))
    peak = float(np.max(abs_arr))
    mean_abs = float(np.mean(abs_arr))
    sqrt_abs_mean = float(np.mean(np.sqrt(abs_arr)))

    return {
        "mean": mean_val,
        "std": std,
        "rms": rms,
        "variance": var,
        "skewness": sk,
        "kurtosis": ku,
        "peak_to_peak": peak_to_peak,
        "crest_factor": safe_divide(peak, rms),
        "impulse_factor": safe_divide(peak, mean_abs),
        "clearance_factor": safe_divide(peak, sqrt_abs_mean ** 2),
        "waveform_factor": safe_divide(rms, mean_abs),
    }


def extract_wpt_features_14(
    x: Union[np.ndarray, Sequence[float]],
    *,
    wavelet: str = "db4",
    level: int = 3,
    mode: str = "symmetric",
    order: str = "freq",
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Extract the V5_00M/V5_08C 14 WPT features from one standardized channel window.

    Entropy is intentionally unnormalized to match the V5_00M/V5_08C style.
    """
    if pywt is None:
        raise ImportError(f"PyWavelets is required. import_error={PYWT_IMPORT_ERROR}")

    arr = clean_signal(x)
    wp = pywt.WaveletPacket(data=arr, wavelet=wavelet, mode=mode, maxlevel=level)
    try:
        nodes = wp.get_level(level, order=order)
    except Exception:
        nodes = wp.get_level(level, order="natural")

    energies = np.asarray([np.sum(np.asarray(node.data, dtype=np.float64) ** 2) for node in nodes], dtype=np.float64)
    if energies.size != 2 ** level:
        raise RuntimeError(f"Expected {2 ** level} WPT nodes at level={level}; got {energies.size}")

    total_energy = float(np.sum(energies)) + eps
    ratios = energies / total_energy
    ratio_safe = np.clip(ratios, eps, 1.0)
    entropy = float(-np.sum(ratio_safe * np.log(ratio_safe)))

    out: Dict[str, float] = {}
    for i, r in enumerate(ratios):
        out[f"wpt_band_{i}_energy_ratio"] = float(r)

    out["wpt_low_band_energy_ratio"] = float(np.sum(ratios[0:2]))
    out["wpt_mid_band_energy_ratio"] = float(np.sum(ratios[2:6]))
    out["wpt_high_band_energy_ratio"] = float(np.sum(ratios[6:8]))
    out["wpt_energy_entropy"] = entropy
    out["wpt_max_band_energy_ratio"] = float(np.max(ratios))
    out["wpt_max_band_index"] = float(np.argmax(ratios))

    return {k: float(np.nan_to_num(out[k], nan=0.0, posinf=0.0, neginf=0.0)) for k in WPT_FEATURE_NAMES}


def parse_feature_name(col: str) -> Tuple[str, str, str]:
    if "__time__" in col:
        sensor, stat = col.split("__time__", 1)
        return sensor, "time", stat
    if "__wpt__" in col:
        sensor, stat = col.split("__wpt__", 1)
        return sensor, "wpt", stat
    return "", "", ""


def feature_names_for_sensors(sensors: Sequence[str], policy: str = "C75_full") -> List[str]:
    """Return feature names in locked order for a policy."""
    selected: List[str] = []
    for sensor in sensors:
        if policy == "C75_full":
            selected += [f"{sensor}__time__{f}" for f in TIME_FEATURE_NAMES]
            selected += [f"{sensor}__wpt__{f}" for f in WPT_FEATURE_NAMES]
        elif policy == "C63_no_constant_time":
            selected += [f"{sensor}__time__{f}" for f in TIME_KEEP_SHAPE_IMPULSIVE]
            selected += [f"{sensor}__wpt__{f}" for f in WPT_FEATURE_NAMES]
        elif policy == "C54_nonredundant_wpt":
            selected += [f"{sensor}__time__{f}" for f in TIME_KEEP_SHAPE_IMPULSIVE]
            selected += [f"{sensor}__wpt__{f}" for f in WPT_NONREDUNDANT_KEEP]
        elif policy == "C39_physical_summary":
            selected += [f"{sensor}__time__{f}" for f in TIME_KEEP_SHAPE_IMPULSIVE]
            selected += [f"{sensor}__wpt__{f}" for f in WPT_PHYSICAL_SUMMARY_KEEP]
        else:
            raise ValueError(f"Unsupported feature policy={policy!r}; expected one of {FEATURE_POLICIES}")
    return selected


def expected_count_for_policy(policy: str, n_sensors: int) -> int:
    if policy == "C75_full":
        return int(n_sensors) * 25
    if policy == "C63_no_constant_time":
        return int(n_sensors) * (7 + 14)
    if policy == "C54_nonredundant_wpt":
        return int(n_sensors) * (7 + 11)
    if policy == "C39_physical_summary":
        return int(n_sensors) * (7 + 6)
    raise ValueError(f"Unsupported feature policy={policy!r}")


def extract_f75_features_from_window(
    window_matrix: np.ndarray,
    sensor_names: Sequence[str],
    feature_spec: Optional[FeatureSpec] = None,
) -> Dict[str, float]:
    """Extract canonical F75 parent features from one multi-channel window.

    Input can be samples x channels or channels x samples.
    """
    spec = feature_spec or FeatureSpec()
    sensors = list(sensor_names)
    arr = np.asarray(window_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"window_matrix must be 2D; got shape={arr.shape}")
    if arr.shape[0] == len(sensors) and arr.shape[1] != len(sensors):
        arr = arr.T
    if arr.shape[1] != len(sensors):
        raise ValueError(f"Channel mismatch: matrix_shape={arr.shape}, sensors={sensors}")

    out: Dict[str, float] = {}
    for j, sensor in enumerate(sensors):
        x = arr[:, j]
        if spec.standardize_each_window:
            x = standardize_clean(x)
        else:
            x = clean_signal(x)

        time_feats = extract_time_features_11(x)
        wpt_feats = extract_wpt_features_14(
            x,
            wavelet=spec.wavelet,
            level=spec.wpt_level,
            mode=spec.wpt_mode,
            order=spec.wpt_order,
        )

        for name in TIME_FEATURE_NAMES:
            out[f"{sensor}__time__{name}"] = float(time_feats[name])
        for name in WPT_FEATURE_NAMES:
            out[f"{sensor}__wpt__{name}"] = float(wpt_feats[name])

    expected = expected_count_for_policy("C75_full", len(sensors))
    if len(out) != expected:
        raise RuntimeError(f"Expected {expected} F75 features; got {len(out)}")
    return out


def select_feature_policy_from_f75_frame(
    f75_df: pd.DataFrame,
    sensors: Sequence[str],
    policy: str = "C63_no_constant_time",
    metadata_cols: Sequence[str] = (),
) -> pd.DataFrame:
    """Derive C75/C63/C54/C39 table from a canonical F75 dataframe."""
    cols = feature_names_for_sensors(sensors, policy)
    missing = [c for c in cols if c not in f75_df.columns]
    if missing:
        raise ValueError(f"Missing feature columns for {policy}: first10={missing[:10]}, n={len(missing)}")
    meta = [c for c in metadata_cols if c in f75_df.columns]
    return f75_df[meta + cols].copy()


def extract_f75_from_signal_matrix(
    signal_matrix: np.ndarray,
    contract: DatasetContract,
    *,
    record_id: str = "",
    extra_metadata: Optional[Mapping[str, object]] = None,
) -> pd.DataFrame:
    """Extract canonical F75 features for all windows in one record."""
    sensors = contract.sensor_names()
    arr = np.asarray(signal_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"signal_matrix must be 2D; got shape={arr.shape}")
    if arr.shape[0] == len(sensors) and arr.shape[1] != len(sensors):
        arr = arr.T
    if arr.shape[1] != len(sensors):
        raise ValueError(f"Signal channel mismatch: matrix_shape={arr.shape}, sensors={sensors}")

    slices = make_window_slices(
        n_samples=arr.shape[0],
        window_size=contract.window.window_size,
        step_size=contract.window.step_size,
        drop_last=contract.window.drop_last,
    )

    meta = dict(extra_metadata or {})
    rows: List[Dict[str, object]] = []
    for ws in slices:
        feats = extract_f75_features_from_window(arr[ws.start:ws.end, :], sensors, contract.feature)
        rows.append({
            "dataset": contract.dataset,
            "record_id": record_id,
            "window_index_in_record": int(ws.window_index),
            "window_start": int(ws.start),
            "window_end": int(ws.end),
            "window_size": int(contract.window.window_size),
            "step_size": int(contract.window.step_size),
            "sensor_group_name": f"{contract.dataset}_main_sensors",
            "sensor_list": ",".join(sensors),
            "n_sensors": int(len(sensors)),
            "feature_family": "F75_clean_time_wpt_v5_00M_aligned",
            **meta,
            **feats,
        })
    return pd.DataFrame(rows)


def extract_feature_sets_from_signal_matrix(
    signal_matrix: np.ndarray,
    contract: DatasetContract,
    *,
    record_id: str = "",
    extra_metadata: Optional[Mapping[str, object]] = None,
    metadata_cols: Optional[Sequence[str]] = None,
    policies: Sequence[str] = FEATURE_POLICIES,
) -> Dict[str, pd.DataFrame]:
    """Extract canonical F75 and policy-derived feature sets from one record."""
    f75 = extract_f75_from_signal_matrix(signal_matrix, contract, record_id=record_id, extra_metadata=extra_metadata)
    default_meta = [
        "dataset", "record_id", "window_index_in_record", "window_start", "window_end",
        "window_size", "step_size", "sensor_group_name", "sensor_list", "n_sensors", "feature_family",
    ]
    if metadata_cols is not None:
        default_meta = list(metadata_cols)
    result: Dict[str, pd.DataFrame] = {"F75_clean_time_wpt": f75}
    for policy in policies:
        result[policy] = select_feature_policy_from_f75_frame(
            f75,
            sensors=contract.sensor_names(),
            policy=policy,
            metadata_cols=default_meta,
        )
    return result


# =============================================================================
# 4. Sensor selection audit features
# =============================================================================

SENSOR_AUDIT_TIME_STATS: Tuple[str, ...] = (
    "mean",
    "std",
    "rms",
    "abs_mean",
    "max_abs",
    "peak_to_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
    "impulse_factor",
    "waveform_factor",
    "clearance_factor",
)


def extract_sensor_audit_features_20(
    x: Union[np.ndarray, Sequence[float]],
    *,
    n_fft_bands: int = 8,
) -> Dict[str, float]:
    """Train/val-only sensor-selection audit features aligned to V5-00F / V5-08A3R.

    This is NOT the formal classifier feature set. It intentionally follows the
    one_sensor_features() pattern in the older selection scripts:
      - nan_to_num
      - 12 lightweight time features
      - 8 FFT band energy ratios after mean removal

    Do not use these columns as paper model input.
    """
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        raise ValueError("Empty signal for sensor audit features.")

    abs_arr = np.abs(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    rms = float(np.sqrt(np.mean(arr * arr)))
    abs_mean = float(np.mean(abs_arr))
    max_abs = float(np.max(abs_arr))
    ptp = float(np.ptp(arr))

    if std > 1e-12:
        z = (arr - mean) / std
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        skew = 0.0
        kurt = 0.0

    out: Dict[str, float] = {
        "mean": mean,
        "std": std,
        "rms": rms,
        "abs_mean": abs_mean,
        "max_abs": max_abs,
        "peak_to_peak": ptp,
        "skewness": skew,
        "kurtosis": kurt,
        "crest_factor": safe_divide(max_abs, rms),
        "impulse_factor": safe_divide(max_abs, abs_mean),
        "waveform_factor": safe_divide(rms, abs_mean),
        "clearance_factor": safe_divide(max_abs, (np.mean(np.sqrt(abs_arr)) + 1e-12) ** 2),
    }

    xx = arr - mean
    spec = np.fft.rfft(xx)
    energy = np.abs(spec) ** 2
    if energy.size > 1:
        energy[0] = 0.0
    total = float(np.sum(energy)) + 1e-12
    for i, part in enumerate(np.array_split(energy, int(n_fft_bands))):
        out[f"fft_band_{i:02d}_ratio"] = float(np.sum(part) / total)
    return out


def compute_sensor_score(
    discriminability: float,
    model_contribution: float,
    stability: float,
    *,
    alpha_discriminability: float = 0.35,
    beta_model_contribution: float = 0.35,
    gamma_stability: float = 0.30,
) -> float:
    """Locked sensor score composition used for train/val-only sensor audit."""
    return float(
        alpha_discriminability * float(discriminability)
        + beta_model_contribution * float(model_contribution)
        + gamma_stability * float(stability)
    )


# =============================================================================
# 5. Raw loaders / adapters
# =============================================================================


def detect_delimiter(path: Union[str, Path]) -> str:
    p = Path(path)
    try:
        text = p.read_bytes()[:8192].decode("utf-8", errors="ignore")
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        return dialect.delimiter
    except Exception:
        return ","


def load_csv_signal_matrix(
    csv_path: Union[str, Path],
    sensor_columns: Sequence[str],
    *,
    delimiter: Optional[str] = None,
    encodings: Sequence[str] = ("utf-8-sig", "utf-8", "latin1"),
    check_path: bool = True,
) -> np.ndarray:
    """Load selected sensor columns from MCC5/Aalto style CSV.

    The loader is tolerant to common delimiter/encoding differences.
    """
    if check_path:
        assert_formal_input_path_allowed(csv_path)
    p = Path(csv_path)
    sep = delimiter or detect_delimiter(p)
    last_error = ""
    for enc in encodings:
        try:
            df = pd.read_csv(p, sep=sep, encoding=enc, usecols=list(sensor_columns))
            missing = [c for c in sensor_columns if c not in df.columns]
            if missing:
                raise KeyError(f"CSV missing sensor columns: {missing}; path={csv_path}")
            return df[list(sensor_columns)].to_numpy(dtype=np.float64)
        except Exception as exc:
            last_error = repr(exc)
    raise RuntimeError(f"Cannot read CSV signal matrix: {csv_path}; last_error={last_error}")


_MAT_PATH_RE = re.compile(r"^(?P<field>[A-Za-z_]\w*)(?:\[(?P<idx>\d+)\])?$")


def _mat_struct_field(obj, field: str):
    if isinstance(obj, dict):
        return obj[field]
    if hasattr(obj, field):
        return getattr(obj, field)
    if isinstance(obj, np.ndarray):
        if obj.size == 1:
            return _mat_struct_field(obj.item(), field)
        raise KeyError(f"Cannot get field={field} from ndarray shape={obj.shape}")
    raise KeyError(f"Cannot access field={field} from type={type(obj)}")


def get_paderborn_normalized_mat_path(mat_dict: Mapping[str, object], path: str) -> np.ndarray:
    """Resolve normalized Paderborn paths such as Y[1].Data.

    MATLAB path index is 1-based. The top-level variable name is file-specific,
    so it is intentionally discovered by searching a struct containing field Y.
    """
    record = None
    for k, v in mat_dict.items():
        if str(k).startswith("__"):
            continue
        try:
            _mat_struct_field(v, "Y")
            record = v
            break
        except Exception:
            continue
    if record is None:
        raise KeyError("No top-level MATLAB struct containing field Y was found.")

    obj = record
    for token in path.split("."):
        m = _MAT_PATH_RE.match(token)
        if not m:
            raise ValueError(f"Unsupported Paderborn path token: {token}")
        obj = _mat_struct_field(obj, m.group("field"))
        if m.group("idx") is not None:
            idx = int(m.group("idx")) - 1
            obj = np.asarray(obj).squeeze()[idx]
    return np.asarray(obj).squeeze().astype(np.float64).reshape(-1)


def load_paderborn_signal_matrix(
    mat_path: Union[str, Path],
    signal_paths: Sequence[str] = ("Y[1].Data", "Y[2].Data", "Y[6].Data"),
    *,
    check_path: bool = True,
) -> np.ndarray:
    """Load Paderborn main SIGNAL_OK record matrix: samples x 3 channels."""
    if check_path:
        assert_formal_input_path_allowed(mat_path)
    try:
        from scipy.io import loadmat
    except Exception as exc:  # pragma: no cover
        raise ImportError("scipy is required for Paderborn .mat files.") from exc

    md = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    cols = [get_paderborn_normalized_mat_path(md, p) for p in signal_paths]
    min_len = min(len(c) for c in cols)
    if min_len <= 0:
        raise ValueError(f"Empty Paderborn signal: {mat_path}")
    return np.stack([c[:min_len] for c in cols], axis=1)


# =============================================================================
# 6. Validation / manifest helpers
# =============================================================================


def feature_columns_from_df(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if ("__time__" in c or "__wpt__" in c)]


def validate_feature_frame(
    df: pd.DataFrame,
    contract: DatasetContract,
    *,
    policy: str = "C63_no_constant_time",
    require_metadata_cols: Sequence[str] = (),
    exact_order: bool = True,
) -> Dict[str, object]:
    """Validate a formal feature frame against the dataset contract and policy."""
    sensors = contract.sensor_names()
    expected = feature_names_for_sensors(sensors, policy)
    actual = feature_columns_from_df(df)

    issues: List[str] = []
    fatal: List[str] = []

    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in actual if c not in expected]
    if missing:
        fatal.append(f"missing_features_{len(missing)}")
    if extra:
        fatal.append(f"extra_features_{len(extra)}")
    if exact_order and actual != expected:
        fatal.append("feature_column_order_mismatch")

    missing_meta = [c for c in require_metadata_cols if c not in df.columns]
    if missing_meta:
        fatal.append(f"missing_metadata_{missing_meta}")

    if expected and all(c in df.columns for c in expected):
        x = df[expected].replace([np.inf, -np.inf], np.nan)
        n_nan = int(x.isna().sum().sum())
        n_inf = int(np.isinf(x.to_numpy(dtype=float)).sum())
    else:
        n_nan = -1
        n_inf = -1

    if n_nan > 0:
        fatal.append(f"nan_{n_nan}")
    if n_inf > 0:
        fatal.append(f"inf_{n_inf}")

    sensors_in_features: List[str] = []
    for col in actual:
        sensor, _, _ = parse_feature_name(col)
        if sensor and sensor not in sensors_in_features:
            sensors_in_features.append(sensor)
    if sensors_in_features != sensors:
        fatal.append(f"sensor_order_or_identity_mismatch_{sensors_in_features}_vs_{sensors}")

    return {
        "status": "PASS" if not fatal else "FAIL",
        "dataset": contract.dataset,
        "policy": policy,
        "n_rows": int(len(df)),
        "n_features": int(len(actual)),
        "expected_n_features": int(expected_count_for_policy(policy, len(sensors))),
        "sensors": sensors,
        "sensors_in_features": sensors_in_features,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "missing_features_first10": missing[:10],
        "extra_features_first10": extra[:10],
        "issues": issues,
        "fatal_issues": fatal,
    }


def build_feature_contract_manifest(
    contract: DatasetContract,
    *,
    policy: str = "C63_no_constant_time",
    source: str = "RAW + V5 contract",
    created_by: str = "v5_common_signal_feature_contract_v2.py",
) -> Dict[str, object]:
    sensors = contract.sensor_names()
    names = feature_names_for_sensors(sensors, policy)
    obj = {
        "dataset": contract.dataset,
        "policy": policy,
        "source": source,
        "created_by": created_by,
        "record_unit": contract.record_unit,
        "split_unit": contract.split_unit,
        "label_col": contract.label_col,
        "condition_cols": list(contract.condition_cols),
        "concept_col": contract.concept_col,
        "main_sensors": sensors,
        "window": asdict(contract.window),
        "feature_spec": asdict(contract.feature),
        "n_features": len(names),
        "feature_names": names,
        "notes": contract.notes,
        "contract_sha256": contract.sha256(),
    }
    text = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    obj["feature_definition_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return obj


def write_json(path: Union[str, Path], obj: Mapping[str, object]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def output_hash_rows(files: Sequence[Union[str, Path]]) -> List[Dict[str, object]]:
    rows = []
    for p0 in files:
        p = Path(p0)
        rows.append({
            "path": norm_path(p),
            "exists": bool(p.exists()),
            "size_bytes": int(p.stat().st_size) if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


# =============================================================================
# 7. Command-line sanity checks
# =============================================================================


def _synthetic_self_test(dataset: str) -> Dict[str, object]:
    contract = build_dataset_contract(dataset)
    n = contract.window.window_size + contract.window.step_size * 2
    sensors = contract.sensor_names()
    rng = np.random.RandomState(20260512)
    signal = rng.randn(n, len(sensors)).astype(np.float64)
    f75 = extract_f75_from_signal_matrix(signal, contract, record_id="synthetic")
    c63 = select_feature_policy_from_f75_frame(
        f75,
        sensors=sensors,
        policy="C63_no_constant_time",
        metadata_cols=["dataset", "record_id", "window_index_in_record"],
    )
    audit = validate_feature_frame(c63, contract, policy="C63_no_constant_time", exact_order=True)
    return {
        "dataset": dataset,
        "n_f75_rows": int(len(f75)),
        "n_f75_features": int(len(feature_columns_from_df(f75))),
        "n_c63_rows": int(len(c63)),
        "n_c63_features": int(len(feature_columns_from_df(c63))),
        "validation": audit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 common signal feature contract utility")
    parser.add_argument("--dataset", default="all", choices=["all", "MCC5", "Aalto", "Paderborn"])
    parser.add_argument("--print_contract", action="store_true")
    parser.add_argument("--print_feature_names", action="store_true")
    parser.add_argument("--policy", default="C63_no_constant_time", choices=list(FEATURE_POLICIES))
    parser.add_argument("--self_test", action="store_true")
    parser.add_argument("--out_json", default="", help="Optional path to write contract/feature manifest JSON.")
    args = parser.parse_args()

    datasets = ["MCC5", "Aalto", "Paderborn"] if args.dataset == "all" else [args.dataset]
    all_output: Dict[str, object] = {}

    for ds in datasets:
        contract = build_dataset_contract(ds)
        manifest = build_feature_contract_manifest(contract, policy=args.policy)
        all_output[ds] = manifest

        print(f"dataset = {ds}")
        print(f"contract_sha256 = {contract.sha256()}")
        print(f"sensors = {contract.sensor_names()}")
        print(f"window_size = {contract.window.window_size}")
        print(f"step_size = {contract.window.step_size}")
        print(f"policy = {args.policy}")
        print(f"n_feature_names = {len(manifest['feature_names'])}")

        if args.print_contract:
            print(json.dumps(contract.to_dict(), ensure_ascii=False, indent=2))
        if args.print_feature_names:
            for name in manifest["feature_names"]:
                print(name)
        if args.self_test:
            res = _synthetic_self_test(ds)
            all_output[f"{ds}_self_test"] = res
            print(f"self_test_status = {res['validation']['status']}")
            print(f"self_test_n_c63_features = {res['n_c63_features']}")
        print("-" * 80)

    if args.out_json:
        write_json(args.out_json, all_output)
        print(f"out_json = {norm_path(args.out_json)}")


if __name__ == "__main__":
    main()
