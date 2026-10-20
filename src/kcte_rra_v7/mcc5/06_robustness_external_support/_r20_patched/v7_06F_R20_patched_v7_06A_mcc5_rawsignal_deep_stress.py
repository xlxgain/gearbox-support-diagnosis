#!/usr/bin/env python
# -*- coding: utf-8 -*-
# AUTO-GENERATED R20 PATCHED COPY from v7_06A_mcc5_rawsignal_deep_stress.py
# Generated at 2026-05-20 21:52:56
# Original scripts are not edited.

# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score


DEFAULT_PROTOCOLS = "random_budget,label_uniform_random,cbi_lucf_v1"
DEFAULT_ARCHS = "tiny_cnn,tiny_resnet"
ALPHAS = [0.25, 0.5, 0.75, 1.0, 1.5]


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        if np.isnan(float(x)):
            return None
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=jdefault), encoding="utf-8")


def sha256_file(path: Path, max_size: int = 2 * 1024 * 1024 * 1024) -> str:
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_hashes(out_dir: Path) -> Path:
    rows = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "output_hashes.csv":
            rows.append({"path": str(p), "size_bytes": int(p.stat().st_size), "sha256": sha256_file(p)})
    hpath = out_dir / "output_hashes.csv"
    pd.DataFrame(rows).to_csv(hpath, index=False, encoding="utf-8-sig")
    return hpath


def add_project_root(root: Path) -> None:
    s = str(root.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


def try_import(module_names: Sequence[str], fromlist: Sequence[str], root: Path) -> Tuple[Any, str, List[str]]:
    add_project_root(root)
    errors: List[str] = []
    for mod in module_names:
        try:
            m = __import__(mod, fromlist=list(fromlist))
            return m, mod, errors
        except Exception as exc:
            errors.append(f"{mod}: {type(exc).__name__}: {exc}")
    raise RuntimeError("Cannot import required common module. " + " | ".join(errors))


def import_common_selectors(root: Path):
    mods = [
        "src.kcte_rra_v7.common.v5_common_cbi_selectors",
        "src.kcte_rra_v7.common.cbi_selectors",
        "src.kcte_rra_v5.common.v5_common_cbi_selectors",
    ]
    m, source, errors = try_import(mods, ["CBIConfig", "run_all_formal_selectors"], root)
    if "kcte_rra_v6" in source:
        raise RuntimeError(f"Forbidden V6 selector import detected: {source}")
    return m.CBIConfig, m.run_all_formal_selectors, source, errors


def import_common_bsm(root: Path, allow_missing: bool = False):
    mods = [
        "src.kcte_rra_v7.common.bsm_metrics",
        "src.kcte_rra_v5.common.bsm_metrics",
    ]
    try:
        m, source, errors = try_import(mods, ["BSMConfig", "compute_bsm_audit_from_reference"], root)
        if "kcte_rra_v6" in source:
            raise RuntimeError(f"Forbidden V6 BSM import detected: {source}")
        return m.BSMConfig, m.compute_bsm_audit_from_reference, source, errors
    except Exception as exc:
        if allow_missing:
            return None, None, "INTERNAL_FALLBACK_NOT_FORMAL", [f"{type(exc).__name__}: {exc}"]
        raise


def pick_col(df: pd.DataFrame, candidates: Sequence[str], required: bool = True) -> Optional[str]:
    lowered = {str(c).lower(): c for c in df.columns}
    for c in candidates:
        if c in df.columns:
            return c
        if c.lower() in lowered:
            return lowered[c.lower()]
    if required:
        raise RuntimeError(f"Missing column candidates={list(candidates)}; columns={list(df.columns)}")
    return None


def find_tensor_bank(root: Path, explicit_dir: str = "") -> Tuple[Path, Path, Path, Optional[Path]]:
    if explicit_dir:
        d = Path(explicit_dir)
        if not d.is_absolute():
            d = root / d
    else:
        d = root / "data" / "kcte_rra_v5" / "MCC5" / "07_deep_tensors" / "V5_06B_deep_raw_window_tensor_bank"
    x_path = d / "X_raw_windows_float32.npy"
    meta_path = d / "tensor_bank_index.csv"
    label_map = d / "label_map.json"
    if not x_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing raw-window tensor bank:\n{x_path}\n{meta_path}")
    return d, x_path, meta_path, label_map if label_map.exists() else None


def normalize_tensor_meta(raw_meta: pd.DataFrame) -> pd.DataFrame:
    out = raw_meta.copy()
    file_col = pick_col(out, ["file_key", "file_name", "__file_key", "relative_path", "source_absolute_path"], True)
    split_col = pick_col(out, ["effective_split", "fixed_split", "fixed_split_role", "role", "split"], True)
    label_col = pick_col(out, ["label_8class", "label", "fault_label", "class", "true_label"], True)
    tensor_col = pick_col(out, ["tensor_row", "row", "window_row", "index"], False)
    speed_col = pick_col(out, ["speed_condition", "speed", "rpm_condition"], True)
    load_col = pick_col(out, ["load_condition", "load", "torque_condition"], True)

    out["file_key"] = out[file_col].astype(str)
    out["effective_split"] = out[split_col].astype(str).replace({"train": "train_pool", "validation": "val"})
    out["label_8class"] = out[label_col].astype(str)
    out["speed_condition"] = out[speed_col].astype(str)
    out["load_condition"] = out[load_col].astype(str)
    if tensor_col is not None:
        out["tensor_row"] = pd.to_numeric(out[tensor_col], errors="raise").astype(int)
    else:
        out["tensor_row"] = np.arange(len(out), dtype=int)
    if "window_id" not in out.columns:
        win_col = pick_col(out, ["window_id_global", "window_index", "window_index_in_file"], False)
        if win_col is not None:
            out["window_id"] = out[win_col]
        else:
            out["window_id"] = out.groupby("file_key", sort=False).cumcount().astype(int)
    return out.reset_index(drop=True)


def validate_tensor_and_meta(X: np.ndarray, meta: pd.DataFrame) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    def add(name: str, status: str, detail: str, value: Any = None):
        checks.append({"check": name, "status": status, "detail": detail, "value": value})
    add("x_ndim", "PASS" if len(X.shape) == 3 else "FAIL", "X must be (n_windows,n_channels,window_length)", tuple(X.shape))
    add("x_meta_row_count", "PASS" if int(X.shape[0]) == len(meta) else "FAIL", "X windows must match metadata rows", {"x_windows": int(X.shape[0]), "meta_rows": len(meta)})
    add("x_channels", "PASS" if len(X.shape) == 3 and int(X.shape[1]) == 3 else "REVIEW", "MCC5 expected 3 gearbox channels", int(X.shape[1]) if len(X.shape) == 3 else None)
    rows_ok = meta["tensor_row"].between(0, int(X.shape[0]) - 1).all() and meta["tensor_row"].is_unique
    add("tensor_row_valid_unique", "PASS" if rows_ok else "FAIL", "tensor_row must be valid and unique", None)
    required = ["file_key", "effective_split", "label_8class", "speed_condition", "load_condition", "tensor_row"]
    missing = [c for c in required if c not in meta.columns]
    add("required_columns", "PASS" if not missing else "FAIL", "required metadata columns", ",".join(missing))
    return checks


def limit_windows_per_file(meta: pd.DataFrame, max_windows_per_file: int) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if int(max_windows_per_file) <= 0:
        return meta.copy().reset_index(drop=True), {
            "limited": False, "max_windows_per_file": None,
            "n_windows_before": int(len(meta)), "n_windows_after": int(len(meta)),
        }
    keep = (
        meta.assign(_ord=np.arange(len(meta)))
        .groupby(["effective_split", "file_key"], sort=False)
        .head(int(max_windows_per_file))["_ord"]
        .to_numpy(dtype=int)
    )
    keep = np.sort(keep)
    out = meta.iloc[keep].copy().reset_index(drop=True)
    return out, {
        "limited": True, "max_windows_per_file": int(max_windows_per_file),
        "n_windows_before": int(len(meta)), "n_windows_after": int(len(out)),
    }


def build_file_meta(meta: pd.DataFrame) -> pd.DataFrame:
    cols = ["file_key", "effective_split", "label_8class", "speed_condition", "load_condition"]
    nun = meta.groupby("file_key")[cols[1:]].nunique(dropna=False)
    bad = nun[(nun > 1).any(axis=1)]
    if len(bad):
        raise RuntimeError(f"File-level metadata inconsistent for {len(bad)} file_key rows. examples={list(bad.index[:10])}")
    fm = meta[cols].drop_duplicates("file_key").reset_index(drop=True)
    fm["label_speed_load"] = fm["label_8class"].astype(str) + "|" + fm["speed_condition"].astype(str) + "|" + fm["load_condition"].astype(str)
    return fm


def split_integrity(file_meta: pd.DataFrame) -> pd.DataFrame:
    rows = []
    by_file = file_meta.groupby("file_key")["effective_split"].nunique(dropna=False)
    rows.append({"check": "file_one_split", "status": "PASS" if int((by_file > 1).sum()) == 0 else "FAIL", "value": int((by_file > 1).sum()), "detail": "number of files assigned to multiple splits"})
    splits = sorted(file_meta["effective_split"].astype(str).unique())
    for a in splits:
        for b in splits:
            if a >= b:
                continue
            sa = set(file_meta.loc[file_meta["effective_split"].astype(str) == a, "file_key"].astype(str))
            sb = set(file_meta.loc[file_meta["effective_split"].astype(str) == b, "file_key"].astype(str))
            inter = sa & sb
            rows.append({"check": f"split_disjoint_{a}_vs_{b}", "status": "PASS" if not inter else "FAIL", "value": int(len(inter)), "detail": ",".join(sorted(list(inter))[:5])})
    return pd.DataFrame(rows)


def make_label_maps(meta: pd.DataFrame, label_map_path: Optional[Path]) -> Tuple[Dict[str, int], Dict[int, str]]:
    if label_map_path and label_map_path.exists():
        try:
            raw = json.loads(label_map_path.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                label_to_id = {str(k): int(v) for k, v in raw.items()}
                id_to_label = {int(v): str(k) for k, v in label_to_id.items()}
                if set(meta["label_8class"].astype(str).unique()).issubset(set(label_to_id.keys())):
                    return label_to_id, id_to_label
        except Exception:
            pass
    labels = sorted(meta["label_8class"].astype(str).unique())
    label_to_id = {lab: i for i, lab in enumerate(labels)}
    id_to_label = {i: lab for lab, i in label_to_id.items()}
    return label_to_id, id_to_label


def infer_device(device: str) -> str:
    import torch
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def seed_all(seed: int) -> None:
    import torch
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def set_torch_threads(n: int) -> None:
    import torch
    if int(n) > 0:
        torch.set_num_threads(int(n))
        try:
            torch.set_num_interop_threads(max(1, min(4, int(n))))
        except RuntimeError:
            pass
        print(f"[INIT] torch_threads={torch.get_num_threads()} interop={torch.get_num_interop_threads()}", flush=True)


def import_torch_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    return torch, nn, F, Dataset, DataLoader


def build_dataset_class(X, label_to_id: Dict[str, int]):
    torch, nn, F, Dataset, DataLoader = import_torch_modules()

    class WindowDataset(Dataset):
        def __init__(self, df: pd.DataFrame):
            self.df = df.reset_index(drop=True)
            self.rows = self.df["tensor_row"].to_numpy(dtype=np.int64)
            self.labels = self.df["label_8class"].astype(str).map(label_to_id).to_numpy(dtype=np.int64)
            if np.any(pd.isna(self.labels)):
                raise RuntimeError("Label mapping produced NaN labels.")

        def __len__(self):
            return int(len(self.df))

        def __getitem__(self, idx: int):
            r = int(self.rows[idx])
            x = np.asarray(X[r], dtype=np.float32).copy()
            y = int(self.labels[idx])
            return torch.from_numpy(x), torch.tensor(y, dtype=torch.long), int(r)

    return WindowDataset


def build_model(architecture: str, n_channels: int, n_classes: int, base_channels: int, dropout: float):
    torch, nn, F, Dataset, DataLoader = import_torch_modules()

    class TinyRawCNN(nn.Module):
        def __init__(self):
            super().__init__()
            c = int(base_channels)
            self.net = nn.Sequential(
                nn.Conv1d(n_channels, c, kernel_size=15, stride=2, padding=7),
                nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(c, c * 2, kernel_size=9, stride=2, padding=4),
                nn.BatchNorm1d(c * 2), nn.ReLU(), nn.MaxPool1d(4),
                nn.Conv1d(c * 2, c * 4, kernel_size=7, stride=2, padding=3),
                nn.BatchNorm1d(c * 4), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
            )
            self.drop = nn.Dropout(float(dropout))
            self.fc = nn.Linear(c * 4, n_classes)
        def forward(self, x):
            return self.fc(self.drop(self.net(x).squeeze(-1)))

    class ResBlock(nn.Module):
        def __init__(self, cin, cout, stride=1):
            super().__init__()
            self.conv1 = nn.Conv1d(cin, cout, kernel_size=7, stride=stride, padding=3, bias=False)
            self.bn1 = nn.BatchNorm1d(cout)
            self.conv2 = nn.Conv1d(cout, cout, kernel_size=5, padding=2, bias=False)
            self.bn2 = nn.BatchNorm1d(cout)
            self.proj = None if (cin == cout and stride == 1) else nn.Sequential(nn.Conv1d(cin, cout, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(cout))
        def forward(self, x):
            y = F.relu(self.bn1(self.conv1(x)))
            y = self.bn2(self.conv2(y))
            if self.proj is not None:
                x = self.proj(x)
            return F.relu(x + y)

    class TinyResNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = int(base_channels)
            self.stem = nn.Sequential(nn.Conv1d(n_channels, c, kernel_size=15, stride=2, padding=7, bias=False), nn.BatchNorm1d(c), nn.ReLU(), nn.MaxPool1d(4))
            self.block1 = ResBlock(c, c, 1)
            self.block2 = ResBlock(c, c * 2, 2)
            self.block3 = ResBlock(c * 2, c * 4, 2)
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.drop = nn.Dropout(float(dropout))
            self.fc = nn.Linear(c * 4, n_classes)
        def forward(self, x):
            x = self.stem(x)
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            return self.fc(self.drop(self.pool(x).squeeze(-1)))

    if architecture in {"tiny_cnn", "tiny_rawcnn"}:
        return TinyRawCNN()
    if architecture in {"tiny_resnet", "lightweight_resnet"}:
        return TinyResNet()
    raise RuntimeError(f"Unknown architecture={architecture}")


def class_weights_from_selected_files(train_file_meta: pd.DataFrame, label_to_id: Dict[str, int]):
    torch, nn, F, Dataset, DataLoader = import_torch_modules()
    y = train_file_meta["label_8class"].astype(str).map(label_to_id).to_numpy(dtype=int)
    counts = np.bincount(y, minlength=len(label_to_id)).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    if np.any(counts > 0):
        weights = weights / np.mean(weights[counts > 0])
    return torch.tensor(weights, dtype=torch.float32), counts


def file_predictions_from_prob_rows(val_df: pd.DataFrame, tensor_rows: np.ndarray, probs: np.ndarray, label_to_id: Dict[str, int], id_to_label: Dict[int, str]) -> pd.DataFrame:
    tensor_rows = np.asarray(tensor_rows, dtype=np.int64)
    probs = np.asarray(probs, dtype=float)
    pcols = [f"p__{c}" for c in range(probs.shape[1])]
    prob_df = pd.DataFrame(probs, columns=pcols)
    prob_df["tensor_row"] = tensor_rows
    base = val_df[["tensor_row", "file_key", "label_8class", "speed_condition", "load_condition"]].copy()
    merged = base.merge(prob_df, on="tensor_row", how="inner", validate="one_to_one")
    file_prob = merged.groupby("file_key", sort=True)[pcols].mean().reset_index()
    true_meta = merged[["file_key", "label_8class", "speed_condition", "load_condition"]].drop_duplicates("file_key")
    file_prob = file_prob.merge(true_meta, on="file_key", how="left", validate="one_to_one")
    pred_ids = np.argmax(file_prob[pcols].to_numpy(dtype=float), axis=1)
    true_ids = file_prob["label_8class"].astype(str).map(label_to_id).to_numpy(dtype=int)
    out = pd.DataFrame({
        "file_key": file_prob["file_key"].astype(str),
        "true_label": file_prob["label_8class"].astype(str),
        "true_label_id": true_ids,
        "pred_label_id": pred_ids.astype(int),
        "pred_label": [id_to_label[int(i)] for i in pred_ids],
        "is_correct": (true_ids == pred_ids).astype(int),
        "speed_condition": file_prob["speed_condition"].astype(str),
        "load_condition": file_prob["load_condition"].astype(str),
    })
    out["n_windows"] = out["file_key"].map(merged.groupby("file_key").size().to_dict()).astype(int)
    return out


def gmean_from_labels(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int]) -> float:
    rec = recall_score(y_true, y_pred, labels=list(labels), average=None, zero_division=0)
    rec = np.asarray(rec, dtype=float)
    if len(rec) == 0 or np.any(rec <= 0):
        return 0.0
    return float(np.exp(np.mean(np.log(rec))))


def file_metrics(file_pred: pd.DataFrame, n_classes: int) -> Dict[str, Any]:
    y_true = file_pred["true_label_id"].to_numpy(dtype=int)
    y_pred = file_pred["pred_label_id"].to_numpy(dtype=int)
    labels = list(range(n_classes))
    recalls = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "file_acc": float(accuracy_score(y_true, y_pred)),
        "file_macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "file_balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "file_gmean": float(gmean_from_labels(y_true, y_pred, labels)),
        "file_min_recall": float(np.min(recalls)) if len(recalls) else 0.0,
        "n_wrong_files": int((y_true != y_pred).sum()),
        "n_eval_files": int(len(file_pred)),
    }


def evaluate_model(model, X, val_df: pd.DataFrame, label_to_id: Dict[str, int], id_to_label: Dict[int, str], batch_size: int, loader_workers: int, device: str) -> pd.DataFrame:
    torch, nn, F, Dataset, DataLoader = import_torch_modules()
    WindowDataset = build_dataset_class(X, label_to_id)
    loader = DataLoader(WindowDataset(val_df), batch_size=int(batch_size), shuffle=False, num_workers=int(loader_workers), pin_memory=device.startswith("cuda"))
    model.eval()
    rows_prob: List[np.ndarray] = []
    rows_id: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb, tensor_rows in loader:
            xb = xb.to(device, non_blocking=True)
            prob = F.softmax(model(xb), dim=1).detach().cpu().numpy()
            rows_prob.append(prob)
            rows_id.append(tensor_rows.detach().cpu().numpy())
    probs = np.concatenate(rows_prob, axis=0) if rows_prob else np.zeros((0, len(label_to_id)), dtype=float)
    tensor_rows = np.concatenate(rows_id) if rows_id else np.asarray([], dtype=np.int64)
    return file_predictions_from_prob_rows(val_df, tensor_rows, probs, label_to_id, id_to_label)


def train_one(X, meta: pd.DataFrame, file_meta: pd.DataFrame, selected_files: Sequence[str], label_to_id: Dict[str, int], id_to_label: Dict[int, str], architecture: str, seed: int, epochs: int, patience: int, early_metric: str, batch_size: int, val_batch_multiplier: int, loader_workers: int, lr: float, weight_decay: float, base_channels: int, dropout: float, device: str, log_every_batches: int) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    torch, nn, F, Dataset, DataLoader = import_torch_modules()
    seed_all(seed)
    selected = set(map(str, selected_files))
    train_df = meta[(meta["effective_split"].astype(str) == "train_pool") & (meta["file_key"].astype(str).isin(selected))].copy()
    val_df = meta[meta["effective_split"].astype(str) == "val"].copy()
    train_file_meta = file_meta[(file_meta["effective_split"].astype(str) == "train_pool") & (file_meta["file_key"].astype(str).isin(selected))].copy()
    if train_df.empty or val_df.empty:
        raise RuntimeError(f"Empty train or val windows. train={len(train_df)} val={len(val_df)}")
    train_files_actual = set(train_df["file_key"].astype(str).unique())
    train_file_audit = {
        "n_selected_files": int(len(selected)),
        "n_training_files_after_filter": int(len(train_files_actual)),
        "selected_minus_training": sorted(selected - train_files_actual),
        "training_minus_selected": sorted(train_files_actual - selected),
        "assert_training_files_equal_selected_files": "PASS" if train_files_actual == selected else "FAIL",
    }
    if train_files_actual != selected:
        raise RuntimeError(f"Training files != selected files: {train_file_audit}")

    WindowDataset = build_dataset_class(X, label_to_id)
    train_loader = DataLoader(WindowDataset(train_df), batch_size=int(batch_size), shuffle=True, num_workers=int(loader_workers), pin_memory=device.startswith("cuda"))
    val_loader = DataLoader(WindowDataset(val_df), batch_size=int(batch_size) * int(val_batch_multiplier), shuffle=False, num_workers=int(loader_workers), pin_memory=device.startswith("cuda"))
    model = build_model(architecture, int(X.shape[1]), len(label_to_id), int(base_channels), float(dropout)).to(device)
    weights, counts = class_weights_from_selected_files(train_file_meta, label_to_id)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    best_score = -1e18
    best_state = None
    best_snapshot: Dict[str, Any] = {}
    best_epoch = 0
    wait = 0
    hist_rows: List[Dict[str, Any]] = []

    for epoch in range(1, int(epochs) + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for bi, (xb, yb, _row) in enumerate(train_loader, start=1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * int(yb.numel())
            pred = torch.argmax(logits, dim=1)
            correct += int((pred == yb).sum().item())
            total += int(yb.numel())
            if int(log_every_batches) > 0 and (bi == 1 or bi % int(log_every_batches) == 0 or bi == len(train_loader)):
                print(f"[BATCH] train arch={architecture} epoch={epoch}/{epochs} batch={bi}/{len(train_loader)} loss={total_loss/max(total,1):.6f} acc={correct/max(total,1):.6f}", flush=True)
        train_loss = float(total_loss / max(total, 1))
        train_acc = float(correct / max(total, 1))

        model.eval()
        vloss = 0.0
        vtotal = 0
        vcorrect = 0
        val_prob_parts: List[np.ndarray] = []
        val_row_parts: List[np.ndarray] = []
        val_true_parts: List[np.ndarray] = []
        val_pred_parts: List[np.ndarray] = []
        with torch.no_grad():
            for xb, yb, row_ids in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                prob = F.softmax(logits, dim=1)
                pred = torch.argmax(prob, dim=1)
                vloss += float(loss.item()) * int(yb.numel())
                vcorrect += int((pred == yb).sum().item())
                vtotal += int(yb.numel())
                val_true_parts.append(yb.detach().cpu().numpy())
                val_pred_parts.append(pred.detach().cpu().numpy())
                val_prob_parts.append(prob.detach().cpu().numpy())
                val_row_parts.append(row_ids.detach().cpu().numpy())
        val_true = np.concatenate(val_true_parts) if val_true_parts else np.asarray([], dtype=int)
        val_pred = np.concatenate(val_pred_parts) if val_pred_parts else np.asarray([], dtype=int)
        val_probs = np.concatenate(val_prob_parts, axis=0) if val_prob_parts else np.zeros((0, len(label_to_id)), dtype=float)
        val_rows = np.concatenate(val_row_parts) if val_row_parts else np.asarray([], dtype=np.int64)
        epoch_file_pred = file_predictions_from_prob_rows(val_df, val_rows, val_probs, label_to_id, id_to_label)
        epoch_fm = file_metrics(epoch_file_pred, len(label_to_id))
        val_loss = float(vloss / max(vtotal, 1))
        val_window_acc = float(vcorrect / max(vtotal, 1))
        val_window_macro_f1 = float(f1_score(val_true, val_pred, labels=list(range(len(label_to_id))), average="macro", zero_division=0)) if len(val_true) else 0.0
        val_window_balanced_acc = float(balanced_accuracy_score(val_true, val_pred)) if len(val_true) else 0.0
        early_values = {
            "val_window_acc": val_window_acc,
            "val_window_macro_f1": val_window_macro_f1,
            "val_window_balanced_acc": val_window_balanced_acc,
            "val_file_acc": epoch_fm["file_acc"],
            "val_file_macro_f1": epoch_fm["file_macro_f1"],
            "val_file_balanced_acc": epoch_fm["file_balanced_acc"],
            "val_file_gmean": epoch_fm["file_gmean"],
            "val_file_min_recall": epoch_fm["file_min_recall"],
        }
        if early_metric not in early_values:
            raise RuntimeError(f"Unknown early_metric={early_metric}; allowed={list(early_values)}")
        row = {
            "epoch": int(epoch),
            "train_loss": train_loss,
            "train_window_acc": train_acc,
            "val_loss": val_loss,
            "val_window_acc": val_window_acc,
            "val_window_macro_f1": val_window_macro_f1,
            "val_window_balanced_acc": val_window_balanced_acc,
            **{k: float(v) for k, v in early_values.items() if k.startswith("val_file_")},
            "early_metric": str(early_metric),
            "early_metric_value": float(early_values[early_metric]),
            "train_n_windows": int(total),
            "val_n_windows": int(vtotal),
            "elapsed_sec": float(time.time() - t0),
        }
        hist_rows.append(row)
        print(f"[EPOCH-DONE] arch={architecture} epoch={epoch}/{epochs} train_loss={train_loss:.6f} train_acc={train_acc:.6f} val_file_macro_f1={early_values['val_file_macro_f1']:.6f} val_file_gmean={early_values['val_file_gmean']:.6f} early={early_metric}:{row['early_metric_value']:.6f}", flush=True)
        score = float(row["early_metric_value"])
        if score > best_score:
            best_score = score
            best_epoch = int(epoch)
            best_snapshot = dict(row)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if int(patience) > 0 and wait >= int(patience):
                print(f"[EARLY-STOP] arch={architecture} epoch={epoch} patience={patience}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_pred = evaluate_model(model, X, val_df, label_to_id, id_to_label, batch_size * val_batch_multiplier, loader_workers, device)
    metrics = file_metrics(final_pred, len(label_to_id))
    metrics.update({
        "best_epoch": int(best_epoch),
        "best_early_metric": str(early_metric),
        "best_early_metric_value": float(best_score),
        "best_val_window_acc": float(best_snapshot.get("val_window_acc", np.nan)),
        "best_val_window_macro_f1": float(best_snapshot.get("val_window_macro_f1", np.nan)),
        "best_val_window_balanced_acc": float(best_snapshot.get("val_window_balanced_acc", np.nan)),
        "best_val_file_acc": float(best_snapshot.get("val_file_acc", np.nan)),
        "best_val_file_macro_f1": float(best_snapshot.get("val_file_macro_f1", np.nan)),
        "best_val_file_balanced_acc": float(best_snapshot.get("val_file_balanced_acc", np.nan)),
        "best_val_file_gmean": float(best_snapshot.get("val_file_gmean", np.nan)),
        "best_val_file_min_recall": float(best_snapshot.get("val_file_min_recall", np.nan)),
        "epochs_ran": int(len(hist_rows)),
        "n_train_windows": int(len(train_df)),
        "n_val_windows": int(len(val_df)),
        "n_train_files": int(train_df["file_key"].nunique()),
        "n_val_files": int(final_pred["file_key"].nunique()),
        "class_counts_json": json.dumps({id_to_label[i]: int(counts[i]) for i in range(len(counts))}, ensure_ascii=False),
    })
    return metrics, final_pred, pd.DataFrame(hist_rows), train_file_audit


def manual_bsm_summary(reference_meta: pd.DataFrame, target_meta: pd.DataFrame, prefix: str = "") -> Dict[str, Any]:
    r = reference_meta.copy()
    t = target_meta.copy()
    for df in [r, t]:
        df["_concept"] = df["label_8class"].astype(str) + "|" + df["speed_condition"].astype(str) + "|" + df["load_condition"].astype(str)
    counts = r["_concept"].value_counts().to_dict()
    support = t["_concept"].map(counts).fillna(0).astype(int).to_numpy()
    out = {
        "bsm0_rate": float(np.mean(support == 0)),
        "support0_rate": float(np.mean(support == 0)),
        "support1_rate": float(np.mean(support == 1)),
        "support2_rate": float(np.mean(support == 2)),
        "support_ge3_rate": float(np.mean(support >= 3)),
        "lowcov_le1_rate": float(np.mean(support <= 1)),
        "lowcov_le2_rate": float(np.mean(support <= 2)),
        "same_concept_support_mean": float(np.mean(support)) if len(support) else np.nan,
        "same_concept_support_median": float(np.median(support)) if len(support) else np.nan,
    }
    for a in ALPHAS:
        out[f"density_bsm_alpha_{str(a).replace('.', 'p')}_mean"] = float(np.mean(np.exp(-float(a) * support))) if len(support) else np.nan
    return out


def extract_common_bsm_summary(result: Any) -> Dict[str, Any]:
    obj = asdict(result) if is_dataclass(result) else result
    if isinstance(obj, dict):
        candidates = [obj.get("support_summary"), obj.get("summary"), obj.get("global_summary"), obj]
    else:
        candidates = [getattr(result, "support_summary", None), getattr(result, "summary", None), result]
    for c in candidates:
        if c is None:
            continue
        if isinstance(c, pd.DataFrame) and not c.empty:
            row = c.iloc[0].to_dict()
            return {str(k): v for k, v in row.items() if isinstance(v, (int, float, np.integer, np.floating)) or str(k).endswith("rate")}
        if isinstance(c, dict):
            flat = {}
            for k, v in c.items():
                if isinstance(v, (int, float, np.integer, np.floating, str)):
                    flat[str(k)] = v
            if flat:
                return flat
    return {}


def compute_bsm_for_subset(reference_meta: pd.DataFrame, target_meta: pd.DataFrame, BSMConfig: Any, compute_bsm: Any, bsm_source: str, strict_common_bsm: bool) -> Tuple[Dict[str, Any], str, str]:
    if BSMConfig is None or compute_bsm is None:
        if strict_common_bsm:
            raise RuntimeError("Common BSM unavailable and --strict_common_bsm is set.")
        return manual_bsm_summary(reference_meta, target_meta), "INTERNAL_FALLBACK", "common_bsm_unavailable"
    try:
        cfg = BSMConfig(
            dataset="MCC5",
            file_col="file_key",
            split_col="effective_split",
            label_col="label_8class",
            concept_cols=["label_8class", "speed_condition", "load_condition"],
            concept_col="label_speed_load",
            concept_mode="exact_discrete",
            density_alphas=ALPHAS,
            metadata_support_target=3,
            grid_source="predefined MCC5 label-speed-load operating-condition metadata",
            allow_basename_file_col=False,
        )
        res = compute_bsm(
            reference_meta=reference_meta,
            target_meta=target_meta,
            config=cfg,
            dataset="MCC5",
            reference_name="selected_training_subset",
            target_name="val",
            support_reference_role="selected_training_subset",
        )
        summ = extract_common_bsm_summary(res)
        if not summ:
            if strict_common_bsm:
                raise RuntimeError("Common BSM returned no extractable support summary.")
            return manual_bsm_summary(reference_meta, target_meta), "INTERNAL_FALLBACK_AFTER_COMMON_EMPTY", "common_bsm_empty"
        return summ, bsm_source, "PASS"
    except TypeError:
        try:
            res = compute_bsm(reference_meta=reference_meta, target_meta=target_meta, config=cfg)
            summ = extract_common_bsm_summary(res)
            if summ:
                return summ, bsm_source, "PASS"
            raise RuntimeError("empty common BSM summary")
        except Exception as exc2:
            if strict_common_bsm:
                raise
            return manual_bsm_summary(reference_meta, target_meta), "INTERNAL_FALLBACK_AFTER_COMMON_ERROR", f"{type(exc2).__name__}: {exc2}"
    except Exception as exc:
        if strict_common_bsm:
            raise
        return manual_bsm_summary(reference_meta, target_meta), "INTERNAL_FALLBACK_AFTER_COMMON_ERROR", f"{type(exc).__name__}: {exc}"


def summarize_metrics(metrics: pd.DataFrame, bsm: pd.DataFrame) -> pd.DataFrame:
    ok = metrics[metrics["status"].astype(str) == "PASS"].copy()
    if ok.empty:
        return pd.DataFrame()
    gcols = ["architecture", "protocol", "fraction", "budget"]
    ms = ok.groupby(gcols, sort=True).agg(
        n_repeats=("repeat_id", "nunique"),
        file_acc_mean=("file_acc", "mean"), file_acc_std=("file_acc", "std"),
        file_macro_f1_mean=("file_macro_f1", "mean"), file_macro_f1_std=("file_macro_f1", "std"),
        file_balanced_acc_mean=("file_balanced_acc", "mean"),
        file_gmean_mean=("file_gmean", "mean"),
        file_min_recall_mean=("file_min_recall", "mean"),
        n_wrong_files_mean=("n_wrong_files", "mean"), n_wrong_files_std=("n_wrong_files", "std"),
        epochs_ran_mean=("epochs_ran", "mean"),
        n_train_files_mean=("n_train_files", "mean"), n_train_windows_mean=("n_train_windows", "mean"),
    ).reset_index()
    if not bsm.empty:
        numeric = [c for c in bsm.columns if c not in {"protocol", "repeat_id", "seed", "fraction", "budget", "bsm_source", "bsm_status"} and pd.api.types.is_numeric_dtype(bsm[c])]
        bg = bsm.groupby(["protocol", "fraction", "budget"], sort=True)[numeric].mean().reset_index()
        ms = ms.merge(bg, on=["protocol", "fraction", "budget"], how="left")
    return ms


def paired_deltas(metrics: pd.DataFrame, challenger: str = "cbi_lucf_v1") -> pd.DataFrame:
    ok = metrics[metrics["status"].astype(str) == "PASS"].copy()
    rows = []
    for arch in sorted(ok["architecture"].astype(str).unique()):
        ch = ok[(ok["architecture"].astype(str) == arch) & (ok["protocol"].astype(str) == challenger)]
        for base in sorted(set(ok.loc[ok["architecture"].astype(str) == arch, "protocol"].astype(str)) - {challenger}):
            b = ok[(ok["architecture"].astype(str) == arch) & (ok["protocol"].astype(str) == base)]
            m = ch.merge(b, on=["architecture", "repeat_id", "fraction", "budget"], suffixes=("_challenger", "_baseline"))
            for _, r in m.iterrows():
                rows.append({
                    "architecture": arch,
                    "challenger_method": challenger,
                    "baseline_method": base,
                    "repeat_id": int(r["repeat_id"]),
                    "fraction": float(r["fraction"]),
                    "budget": int(r["budget"]),
                    "delta_file_acc": float(r["file_acc_challenger"] - r["file_acc_baseline"]),
                    "delta_file_macro_f1": float(r["file_macro_f1_challenger"] - r["file_macro_f1_baseline"]),
                    "delta_file_balanced_acc": float(r["file_balanced_acc_challenger"] - r["file_balanced_acc_baseline"]),
                    "delta_file_gmean": float(r["file_gmean_challenger"] - r["file_gmean_baseline"]),
                    "delta_n_wrong_files": float(r["n_wrong_files_challenger"] - r["n_wrong_files_baseline"]),
                })
    return pd.DataFrame(rows)


def delta_summary(delta: pd.DataFrame) -> pd.DataFrame:
    if delta.empty:
        return pd.DataFrame()
    return delta.groupby(["architecture", "challenger_method", "baseline_method"], sort=True).agg(
        n_pairs=("repeat_id", "nunique"),
        delta_file_acc_mean=("delta_file_acc", "mean"),
        delta_file_acc_n_positive=("delta_file_acc", lambda x: int((x > 0).sum())),
        delta_file_acc_n_negative=("delta_file_acc", lambda x: int((x < 0).sum())),
        delta_file_macro_f1_mean=("delta_file_macro_f1", "mean"),
        delta_file_macro_f1_n_positive=("delta_file_macro_f1", lambda x: int((x > 0).sum())),
        delta_file_macro_f1_n_negative=("delta_file_macro_f1", lambda x: int((x < 0).sum())),
        delta_file_gmean_mean=("delta_file_gmean", "mean"),
        delta_n_wrong_files_mean=("delta_n_wrong_files", "mean"),
        delta_n_wrong_files_n_improved=("delta_n_wrong_files", lambda x: int((x < 0).sum())),
        delta_n_wrong_files_n_worse=("delta_n_wrong_files", lambda x: int((x > 0).sum())),
    ).reset_index()


def build_claim_gate(args: argparse.Namespace, checks_df: pd.DataFrame, split_df: pd.DataFrame, train_audit: pd.DataFrame, metrics: pd.DataFrame, bsm_df: pd.DataFrame, summary: pd.DataFrame, selector_source: str, bsm_source: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    def add(claim: str, status: str, detail: str, value: Any = None):
        rows.append({"claim": claim, "status": status, "detail": detail, "value": value})
    add("tensor_contract_clean", "PASS" if not (checks_df["status"] == "FAIL").any() else "FAIL", "tensor shape and metadata row contract")
    add("split_integrity_clean", "PASS" if not (split_df["status"] == "FAIL").any() else "FAIL", "file-level split disjoint")
    add("no_v6_imports", "PASS" if "kcte_rra_v6" not in selector_source and "kcte_rra_v6" not in bsm_source else "FAIL", f"selector={selector_source}; bsm={bsm_source}")
    if not train_audit.empty:
        bad = train_audit[train_audit["assert_training_files_equal_selected_files"].astype(str) != "PASS"]
        add("selected_files_equal_training_files", "PASS" if bad.empty else "FAIL", "CNN train_loader filtered exactly to selected_files", int(len(bad)))
    else:
        add("selected_files_equal_training_files", "REVIEW" if args.mode == "audit" else "FAIL", "no training audit rows")
    if not metrics.empty:
        nonpass = metrics[metrics["status"].astype(str) != "PASS"]
        nan_metrics = metrics[["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]].isna().any().any() if set(["file_acc", "file_macro_f1", "file_balanced_acc", "file_gmean", "n_wrong_files"]).issubset(metrics.columns) else True
        add("file_level_metrics_present", "PASS" if nonpass.empty and not nan_metrics else "FAIL", "formal file-level metrics must be non-empty and non-NaN", {"nonpass_rows": int(len(nonpass)), "nan_metrics": bool(nan_metrics)})
        add("no_test_rows_used", "PASS" if int(pd.to_numeric(metrics.get("n_test_rows_used", pd.Series([0])), errors="coerce").fillna(0).max()) == 0 else "FAIL", "test rows are not used in training/eval loop")
    else:
        add("file_level_metrics_present", "REVIEW" if args.mode == "audit" else "FAIL", "no metric rows")
    if not bsm_df.empty:
        bsm_common = "INTERNAL_FALLBACK" not in str(bsm_df.get("bsm_source", ""))
        add("bsm_computed_on_selected_subset", "PASS" if not bsm_df.empty else "FAIL", "BSM reference is current selected_files, not full train_pool")
        if "INTERNAL_FALLBACK" in ",".join(map(str, bsm_df.get("bsm_source", pd.Series(dtype=str)).unique())):
            add("common_bsm_used", "REVIEW", "manual BSM fallback occurred; formal paper run should use public BSM", ",".join(map(str, bsm_df.get("bsm_source", pd.Series(dtype=str)).unique())))
        else:
            add("common_bsm_used", "PASS", "public BSM function used", bsm_source)
    else:
        add("bsm_computed_on_selected_subset", "REVIEW" if args.mode == "audit" else "FAIL", "no BSM rows")
    if args.mode == "full" and not summary.empty:
        cbi = summary[summary["protocol"].astype(str) == "cbi_lucf_v1"]
        lu = summary[summary["protocol"].astype(str) == "label_uniform_random"]
        rnd = summary[summary["protocol"].astype(str) == "random_budget"]
        risk_cols = [c for c in ["bsm0_rate", "support0_rate", "lowcov_le1_rate", "density_bsm_alpha_1p0_mean"] if c in summary.columns]
        status = "REVIEW"
        detail = "cannot evaluate risk-pattern automatically"
        if not cbi.empty and (not lu.empty or not rnd.empty) and risk_cols:
            improvements = []
            for rc in risk_cols:
                cval = float(cbi[rc].mean())
                base_vals = []
                if not lu.empty: base_vals.append(float(lu[rc].mean()))
                if not rnd.empty: base_vals.append(float(rnd[rc].mean()))
                improvements.append(all(cval <= bv + 1e-12 for bv in base_vals))
            status = "PASS" if all(improvements) else "PARTIAL"
            detail = "CBI coverage-risk lower/equal than available baselines" if all(improvements) else "CBI risk not uniformly lower than available baselines"
        add("raw_signal_coverage_risk_pattern_visible", status, detail)
    else:
        add("raw_signal_coverage_risk_pattern_visible", "REVIEW", "smoke/audit run only; do not use as final claim")
    add("not_architecture_benchmark", "PASS", "script labels CNN/ResNet as raw-signal stress test, not SOTA/model contribution")
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--run_namespace", default="kcte_rra_v7")
    ap.add_argument("--mode", default="smoke", choices=["audit", "smoke", "full"])
    ap.add_argument("--tensor_bank_dir", default="")
    ap.add_argument("--fraction", type=float, default=0.4)
    ap.add_argument("--repeats", type=int, default=0, help="0 means mode default: audit=1, smoke=1, full=10")
    ap.add_argument("--seed_base", type=int, default=20260517)
    ap.add_argument("--protocols", default=DEFAULT_PROTOCOLS)
    ap.add_argument("--architectures", default=DEFAULT_ARCHS)
    ap.add_argument("--epochs", type=int, default=0, help="0 means mode default: audit=0, smoke=1, full=8")
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--early_metric", default="val_file_macro_f1", choices=["val_window_acc", "val_window_macro_f1", "val_window_balanced_acc", "val_file_acc", "val_file_macro_f1", "val_file_balanced_acc", "val_file_gmean", "val_file_min_recall"])
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--val_batch_multiplier", type=int, default=2)
    ap.add_argument("--loader_workers", type=int, default=0)
    ap.add_argument("--torch_threads", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max_windows_per_file", type=int, default=-1, help="-1 means mode default: audit/full=0, smoke=2")
    ap.add_argument("--log_every_batches", type=int, default=20)
    ap.add_argument("--allow_internal_bsm_fallback", action="store_true")
    ap.add_argument("--strict_common_bsm", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    if "kcte_rra_v6" in args.run_namespace:
        raise RuntimeError("run_namespace must not be kcte_rra_v6 for V7 deep support.")
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    architectures = [a.strip() for a in args.architectures.split(",") if a.strip()]
    repeats = int(args.repeats) if int(args.repeats) > 0 else ({"audit": 1, "smoke": 1, "full": 10}[args.mode])
    epochs = int(args.epochs) if int(args.epochs) > 0 else ({"audit": 0, "smoke": 1, "full": 8}[args.mode])
    max_windows = int(args.max_windows_per_file)
    if max_windows < 0:
        max_windows = 2 if args.mode == "smoke" else 0
    tag = args.tag.strip() or f"{args.mode}_F{int(round(args.fraction * 100)):02d}_R{repeats}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = root / "outputs" / args.run_namespace / "MCC5" / "06_robustness_external_support" / "main" / "results" / f"V7_06A_mcc5_rawsignal_cnn_stress_test_{tag}"
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output directory exists; pass --overwrite or --tag new_name: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        set_torch_threads(args.torch_threads)
        device = infer_device(args.device)
        print(f"[INIT] device={device}", flush=True)
    except Exception as exc:
        if args.mode != "audit":
            raise
        device = "not_used"
        print(f"[AUDIT] torch unavailable or not initialized: {type(exc).__name__}: {exc}", flush=True)

    CBIConfig, run_all_formal_selectors, selector_source, selector_import_errors = import_common_selectors(root)
    BSMConfig, compute_bsm, bsm_source, bsm_import_errors = import_common_bsm(root, allow_missing=args.allow_internal_bsm_fallback)

    tensor_dir, x_path, meta_path, label_map_path = find_tensor_bank(root, args.tensor_bank_dir)
    X = np.load(x_path, mmap_mode="r")
    raw_meta = pd.read_csv(meta_path, encoding="utf-8-sig")
    meta_all = normalize_tensor_meta(raw_meta)
    tensor_checks = pd.DataFrame(validate_tensor_and_meta(X, meta_all))
    meta, limit_info = limit_windows_per_file(meta_all, max_windows)
    file_meta = build_file_meta(meta)
    split_df = split_integrity(file_meta)
    train_files = file_meta[file_meta["effective_split"].astype(str) == "train_pool"].copy()
    val_files = file_meta[file_meta["effective_split"].astype(str) == "val"].copy()
    if train_files.empty or val_files.empty:
        raise RuntimeError("train_pool or val file set is empty.")
    budget = int(round(float(args.fraction) * len(train_files)))
    if budget <= 0 or budget > len(train_files):
        raise RuntimeError(f"Invalid budget={budget}; train_pool_files={len(train_files)}")

    label_to_id, id_to_label = make_label_maps(meta, label_map_path)
    print(f"[SETUP] mode={args.mode} out_dir={out_dir}", flush=True)
    print(f"[SETUP] X_shape={tuple(X.shape)} train_files={len(train_files)} val_files={len(val_files)} budget={budget} fraction={args.fraction}", flush=True)
    print(f"[SETUP] protocols={protocols} architectures={architectures} repeats={repeats} epochs={epochs} max_windows_per_file={max_windows}", flush=True)

    selector_config = CBIConfig(
        dataset="MCC5",
        file_col="file_key",
        split_col="effective_split",
        label_col="label_8class",
        concept_cols=("label_8class", "speed_condition", "load_condition"),
        speed_col="speed_condition",
        load_col="load_condition",
        allow_basename_file_col=False,
    )

    selected_rows: List[Dict[str, Any]] = []
    bsm_rows: List[Dict[str, Any]] = []
    metric_rows: List[Dict[str, Any]] = []
    fpred_frames: List[pd.DataFrame] = []
    hist_frames: List[pd.DataFrame] = []
    train_audit_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for repeat_id in range(repeats):
        seed = int(args.seed_base) + int(repeat_id)
        print(f"[SELECTOR-START] repeat={repeat_id:03d} seed={seed}", flush=True)
        selector_results = run_all_formal_selectors(candidate_pool=train_files, budget=budget, config=selector_config, seed=seed, u_source="train_pool", alpha=1.0)
        missing = [p for p in protocols if p not in selector_results]
        if missing:
            raise RuntimeError(f"Common selector missing protocols={missing}; available={list(selector_results.keys())}")
        for protocol in protocols:
            selected_df = selector_results[protocol].selected.copy()
            selected_files = sorted(set(selected_df["file_key"].astype(str).tolist()))
            if len(selected_files) != budget:
                raise RuntimeError(f"{protocol} repeat={repeat_id} selected {len(selected_files)} files, expected budget={budget}")
            selected_ref = train_files[train_files["file_key"].astype(str).isin(set(selected_files))].copy()
            if len(selected_ref) != budget:
                raise RuntimeError(f"selected_ref rows {len(selected_ref)} != budget {budget} for {protocol} repeat={repeat_id}")
            for f in selected_files:
                selected_rows.append({"protocol": protocol, "repeat_id": repeat_id, "seed": seed, "fraction": float(args.fraction), "budget": budget, "file_key": f, "selector_source": selector_source})
            bsm_summary, bsm_used_source, bsm_status = compute_bsm_for_subset(selected_ref, val_files, BSMConfig, compute_bsm, bsm_source, args.strict_common_bsm)
            bsm_row = {"protocol": protocol, "repeat_id": repeat_id, "seed": seed, "fraction": float(args.fraction), "budget": budget, "bsm_source": bsm_used_source, "bsm_status": bsm_status}
            bsm_row.update(bsm_summary)
            bsm_rows.append(bsm_row)

            if args.mode == "audit":
                continue
            for arch in architectures:
                try:
                    t0 = time.time()
                    print(f"[RUN-START] repeat={repeat_id:03d} protocol={protocol} arch={arch}", flush=True)
                    metrics, fpred, hist, train_audit = train_one(
                        X=X, meta=meta, file_meta=file_meta, selected_files=selected_files,
                        label_to_id=label_to_id, id_to_label=id_to_label,
                        architecture=arch, seed=seed, epochs=epochs, patience=int(args.patience), early_metric=str(args.early_metric),
                        batch_size=int(args.batch_size), val_batch_multiplier=int(args.val_batch_multiplier), loader_workers=int(args.loader_workers),
                        lr=float(args.lr), weight_decay=float(args.weight_decay), base_channels=int(args.base_channels), dropout=float(args.dropout),
                        device=device, log_every_batches=int(args.log_every_batches),
                    )
                    metrics.update({
                        "status": "PASS", "protocol": protocol, "architecture": arch, "repeat_id": repeat_id, "seed": seed,
                        "fraction": float(args.fraction), "budget": budget, "n_selected_files": len(selected_files), "n_test_rows_used": 0,
                        "epochs_requested": epochs, "patience": int(args.patience), "early_metric": str(args.early_metric),
                        "batch_size": int(args.batch_size), "max_windows_per_file": max_windows,
                        "selector_source": selector_source, "bsm_source": bsm_used_source, "elapsed_sec": float(time.time() - t0),
                    })
                    metric_rows.append(metrics)
                    fpred = fpred.copy()
                    fpred["protocol"] = protocol; fpred["architecture"] = arch; fpred["repeat_id"] = repeat_id; fpred["seed"] = seed; fpred["fraction"] = float(args.fraction); fpred["budget"] = budget
                    fpred_frames.append(fpred)
                    hist = hist.copy()
                    hist["protocol"] = protocol; hist["architecture"] = arch; hist["repeat_id"] = repeat_id; hist["seed"] = seed; hist["fraction"] = float(args.fraction); hist["budget"] = budget
                    hist_frames.append(hist)
                    train_audit.update({"protocol": protocol, "architecture": arch, "repeat_id": repeat_id, "seed": seed, "fraction": float(args.fraction), "budget": budget})
                    train_audit_rows.append(train_audit)
                    print(f"[PASS] repeat={repeat_id:03d} protocol={protocol} arch={arch} file_acc={metrics['file_acc']:.6f} macroF1={metrics['file_macro_f1']:.6f} gmean={metrics['file_gmean']:.6f} wrong={metrics['n_wrong_files']}", flush=True)
                except Exception as exc:
                    err = {"status": "FAIL", "protocol": protocol, "architecture": arch, "repeat_id": repeat_id, "seed": seed, "fraction": float(args.fraction), "budget": budget, "error": f"{type(exc).__name__}: {exc}", "n_test_rows_used": 0}
                    metric_rows.append(err)
                    errors.append(err)
                    print(f"[FAIL] repeat={repeat_id:03d} protocol={protocol} arch={arch} error={err['error']}", flush=True)

    tensor_checks.to_csv(out_dir / "01_tensor_contract_checks.csv", index=False, encoding="utf-8-sig")
    split_df.to_csv(out_dir / "02_split_integrity_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([limit_info]).to_csv(out_dir / "03_window_limit_info.csv", index=False, encoding="utf-8-sig")
    file_meta.to_csv(out_dir / "04_file_meta_used.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(selected_rows).to_csv(out_dir / "05_selected_files_by_protocol_seed.csv", index=False, encoding="utf-8-sig")
    bsm_df = pd.DataFrame(bsm_rows)
    bsm_df.to_csv(out_dir / "06_bsm_by_protocol_seed.csv", index=False, encoding="utf-8-sig")
    train_audit_df = pd.DataFrame(train_audit_rows)
    train_audit_df.to_csv(out_dir / "07_selected_files_training_audit.csv", index=False, encoding="utf-8-sig")

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(out_dir / "08_filelevel_metrics_by_run.csv", index=False, encoding="utf-8-sig")
    hist_df = pd.concat(hist_frames, ignore_index=True) if hist_frames else pd.DataFrame()
    hist_df.to_csv(out_dir / "09_training_history_by_run.csv", index=False, encoding="utf-8-sig")
    fpred_df = pd.concat(fpred_frames, ignore_index=True) if fpred_frames else pd.DataFrame()
    fpred_df.to_csv(out_dir / "10_file_predictions_by_run.csv", index=False, encoding="utf-8-sig")
    delta_df = paired_deltas(metrics_df) if not metrics_df.empty else pd.DataFrame()
    delta_df.to_csv(out_dir / "11_cbi_paired_deltas.csv", index=False, encoding="utf-8-sig")
    dsum_df = delta_summary(delta_df)
    dsum_df.to_csv(out_dir / "12_cbi_delta_summary.csv", index=False, encoding="utf-8-sig")
    summary_df = summarize_metrics(metrics_df, bsm_df)
    summary_df.to_csv(out_dir / "13_deep_bsm_reliability_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(errors).to_csv(out_dir / "14_error_rows.csv", index=False, encoding="utf-8-sig")

    manifest = {
        "status": "PASS" if not errors and not (tensor_checks["status"] == "FAIL").any() and not (split_df["status"] == "FAIL").any() else "REVIEW_OR_FAIL",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": Path(__file__).name,
        "run_namespace": args.run_namespace,
        "mode": args.mode,
        "dataset": "MCC5",
        "purpose": "V7 raw-signal CNN/TinyResNet stress test; not an architecture benchmark",
        "project_root": str(root),
        "out_dir": str(out_dir),
        "tensor_bank_dir": str(tensor_dir),
        "x_path": str(x_path),
        "meta_path": str(meta_path),
        "x_shape": tuple(int(v) for v in X.shape),
        "selector_source": selector_source,
        "selector_import_errors": selector_import_errors,
        "bsm_source": bsm_source,
        "bsm_import_errors": bsm_import_errors,
        "protocols": protocols,
        "architectures": architectures,
        "fraction": float(args.fraction),
        "budget": budget,
        "repeats": repeats,
        "epochs": epochs,
        "patience": int(args.patience),
        "early_metric": str(args.early_metric),
        "max_windows_per_file": max_windows,
        "n_train_pool_files": int(len(train_files)),
        "n_val_files": int(len(val_files)),
        "n_error_rows": int(len(errors)),
        "n_test_rows_used": 0,
        "old_outputs_used": False,
        "old_v6_import_used": False,
        "paper_final_data": args.mode == "full" and not errors,
        "interpretation": "Use as raw-signal stress-test evidence only. Do not claim CNN/ResNet innovation or SOTA.",
    }
    write_json(out_dir / "15_run_manifest.json", manifest)

    claim_df = build_claim_gate(args, tensor_checks, split_df, train_audit_df, metrics_df, bsm_df, summary_df, selector_source, bsm_source)
    claim_df.to_csv(out_dir / "16_deep_claim_gate.csv", index=False, encoding="utf-8-sig")

    readme = f"""# V7_06A MCC5 Raw-signal CNN Stress Test

```text
status={manifest['status']}
mode={args.mode}
run_namespace={args.run_namespace}
fraction={args.fraction}
budget={budget}
repeats={repeats}
epochs={epochs}
architectures={','.join(architectures)}
protocols={','.join(protocols)}
```

## Role

This folder is for raw-signal stress-test evidence only. It checks whether the coverage-risk pattern remains visible when raw windows are used directly. It is not a CNN/ResNet benchmark and not a SOTA claim.

## Key outputs

- `06_bsm_by_protocol_seed.csv`: selected-subset BSM / coverage-risk.
- `08_filelevel_metrics_by_run.csv`: formal file-level CNN metrics after window-to-file aggregation.
- `07_selected_files_training_audit.csv`: selected-files equals CNN train-loader files gate.
- `13_deep_bsm_reliability_summary.csv`: joined BSM + reliability summary.
- `16_deep_claim_gate.csv`: PASS/PARTIAL/REVIEW decision table.

## Metric directions

- BSM0 / support0 / lowcov / density-risk: lower is better.
- file_acc / macro-F1 / balanced_acc / G-mean / min_recall: higher is better.
- wrong files: lower is better.
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    write_hashes(out_dir)

    print("status=" + manifest["status"])
    print(f"out_dir={out_dir}")
    print(f"claim_gate={out_dir / '16_deep_claim_gate.csv'}")
    print(f"summary={out_dir / '13_deep_bsm_reliability_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
