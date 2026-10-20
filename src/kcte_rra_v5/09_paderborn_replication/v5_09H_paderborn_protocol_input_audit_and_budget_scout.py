#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
v5_09H_paderborn_protocol_input_audit_and_budget_scout.py

Paderborn second external dataset:
protocol input audit + small-sample budget scout.

This is the EIGHTH step for the second external dataset.

It DOES:
    - verify feature table + fixed split are ready for protocol experiments
    - define the external-replication protocol input contract
    - keep test as holdout and unused
    - compute no-training coverage-risk scout for candidate small-sample budgets
    - compare random / label_guarded_random / quota_uniform_complete_first at metadata level

It DOES NOT:
    - train
    - tune models
    - use test as evaluation target
    - create final small-sample selections for training

Protocol policy
---------------
For Paderborn external replication, the first formal evaluation target is VAL, not TEST:

    selection_pool = train_pool
    eval_target    = val
    test_holdout   = unused in 09H and later selector tuning

This mirrors the no-test rule used for Aalto during selector/debugging.
TEST remains a holdout for final sanity only.

Why budget scout?
-----------------
Paderborn has only 16 label_family4 × condition_id concepts.
If the budget is too large, random already covers almost all concepts and the
coverage-fracture effect disappears. Therefore 09H computes no-training BSM
curves for candidate budgets before any classifier training.
"""

import argparse
import hashlib
import json
import math
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Paderborn"
STEP = "V5_09H_Paderborn_protocol_input_audit_and_budget_scout"

FORBIDDEN_INPUT_TOKENS = [
    "data/v3", "data\\v3",
    "data/kcte_rra_v3", "data\\kcte_rra_v3",
    "outputs/kcte_rra_v3", "outputs\\kcte_rra_v3",
    "archive_before_rebuild",
    "archive_v3_contaminated",
    "old_data", "old_outputs", "old_src",
    "cache", "caches",
    "Aalto Gear Failure Dataset 3012Hz",
    "08_external_replication",
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def sha256_file(path):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_csv(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def check_input_path(path):
    p = str(path).replace("\\", "/").lower()
    for token in FORBIDDEN_INPUT_TOKENS:
        if token.replace("\\", "/").lower() in p:
            raise SystemExit(f"Forbidden input path detected: {path}")
    if "paderborn" not in p and "kcte_rra_v5" not in p:
        raise SystemExit(f"Input path is not a Paderborn/V5 path: {path}")


def read_csv(path, label):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing {label}: {norm(path)}")
    check_input_path(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def read_json(path, label):
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"Missing {label}: {norm(path)}")
    check_input_path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def output_hash_rows(paths):
    rows = []
    for p in paths:
        p = Path(p)
        rows.append({
            "path": norm(p),
            "exists": bool(p.exists()),
            "size_bytes": int(p.stat().st_size) if p.exists() else "",
            "sha256": sha256_file(p) if p.exists() and p.is_file() else "",
        })
    return pd.DataFrame(rows)


def parse_floats(s):
    vals = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        vals.append(float(x))
    return vals


def count_table(df, cols, name):
    if df.empty:
        return pd.DataFrame(columns=cols + [name])
    return df.groupby(cols, dropna=False).size().reset_index(name=name).sort_values(cols).reset_index(drop=True)


def entropy_norm(counts):
    counts = np.asarray(counts, dtype=float)
    counts = counts[counts > 0]
    if len(counts) <= 1:
        return 1.0 if len(counts) == 1 else 0.0
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum() / np.log(len(counts)))


def support_metrics(selected_concepts, eval_df, alpha=0.75):
    selected_counts = selected_concepts.value_counts().to_dict()
    supports = eval_df["concept_main_condition"].astype(str).map(lambda c: int(selected_counts.get(c, 0))).to_numpy(dtype=int)

    return {
        "bsm0_file_rate": float(np.mean(supports == 0)),
        "support_le1_file_rate": float(np.mean(supports <= 1)),
        "support_ge3_file_rate": float(np.mean(supports >= 3)),
        "support_mean": float(np.mean(supports)),
        "density_risk_alpha0p75": float(np.mean(np.exp(-float(alpha) * supports))),
    }


def selected_distribution_metrics(sel):
    label_counts = sel["label_main"].astype(str).value_counts()
    concept_counts = sel["concept_main_condition"].astype(str).value_counts()
    return {
        "selected_n_labels": int(label_counts.shape[0]),
        "selected_n_concepts": int(concept_counts.shape[0]),
        "selected_label_entropy_norm": entropy_norm(label_counts.to_numpy()),
        "selected_concept_entropy_norm": entropy_norm(concept_counts.to_numpy()),
        "selected_min_label_count": int(label_counts.min()) if len(label_counts) else 0,
        "selected_max_label_count": int(label_counts.max()) if len(label_counts) else 0,
    }


def sample_random(train_pool, budget, rng):
    n = min(int(budget), len(train_pool))
    idx = rng.choice(train_pool.index.to_numpy(), size=n, replace=False)
    return train_pool.loc[idx].copy()


def label_quota_counts(labels, budget, available_counts=None):
    labels = list(labels)
    n_labels = len(labels)
    base = int(budget) // n_labels
    rem = int(budget) % n_labels
    quotas = {lab: base + (1 if i < rem else 0) for i, lab in enumerate(sorted(labels))}

    if available_counts is not None:
        # Cap and redistribute leftover deterministically.
        quotas = {lab: min(int(quotas[lab]), int(available_counts.get(lab, 0))) for lab in labels}
        leftover = int(budget) - sum(quotas.values())
        while leftover > 0:
            progressed = False
            for lab in sorted(labels):
                cap = int(available_counts.get(lab, 0))
                if quotas[lab] < cap:
                    quotas[lab] += 1
                    leftover -= 1
                    progressed = True
                    if leftover <= 0:
                        break
            if not progressed:
                break
    return quotas


def sample_label_guarded_random(train_pool, budget, rng):
    labels = sorted(train_pool["label_main"].astype(str).unique().tolist())
    available = train_pool["label_main"].astype(str).value_counts().to_dict()
    quotas = label_quota_counts(labels, budget, available_counts=available)

    parts = []
    for lab in labels:
        pool = train_pool[train_pool["label_main"].astype(str) == lab]
        q = min(int(quotas[lab]), len(pool))
        if q <= 0:
            continue
        idx = rng.choice(pool.index.to_numpy(), size=q, replace=False)
        parts.append(pool.loc[idx])
    return pd.concat(parts, axis=0).copy() if parts else train_pool.iloc[[]].copy()


def select_quota_uniform_complete_first(train_pool, budget, seed=0):
    """
    Deterministic/semi-deterministic AF2-LUCF-style metadata selector:
      1. label-uniform quota
      2. within each label, complete concept coverage first
      3. remaining quota fills round-robin by least selected concept, then stable random order
    """
    rng = np.random.default_rng(int(seed))
    labels = sorted(train_pool["label_main"].astype(str).unique().tolist())
    available = train_pool["label_main"].astype(str).value_counts().to_dict()
    quotas = label_quota_counts(labels, budget, available_counts=available)

    selected_indices = []

    for lab in labels:
        pool = train_pool[train_pool["label_main"].astype(str) == lab].copy()
        if pool.empty:
            continue
        q = min(int(quotas[lab]), len(pool))
        if q <= 0:
            continue

        pool["_rand"] = rng.random(len(pool))
        pool = pool.sort_values(["concept_main_condition", "_rand", "file_key"]).copy()

        chosen = []

        # Complete coverage first: one record per concept under this label.
        for concept, cg in pool.groupby("concept_main_condition", sort=True):
            if len(chosen) >= q:
                break
            chosen.append(cg.index[0])

        # Density second: fill remaining quota by concepts with lowest current selected support.
        if len(chosen) < q:
            pool_remaining = pool[~pool.index.isin(chosen)].copy()
            support = pool.loc[chosen, "concept_main_condition"].value_counts().to_dict() if chosen else {}
            while len(chosen) < q and not pool_remaining.empty:
                pool_remaining["_support"] = pool_remaining["concept_main_condition"].map(lambda c: int(support.get(c, 0)))
                pool_remaining = pool_remaining.sort_values(["_support", "concept_main_condition", "_rand", "file_key"])
                row = pool_remaining.iloc[0]
                idx = row.name
                chosen.append(idx)
                c = str(row["concept_main_condition"])
                support[c] = support.get(c, 0) + 1
                pool_remaining = pool_remaining.drop(index=idx)

        selected_indices.extend(chosen)

    selected_indices = selected_indices[: min(int(budget), len(selected_indices))]
    return train_pool.loc[selected_indices].copy()


def evaluate_selected(sel, eval_df, budget, protocol, repeat_id, alpha=0.75):
    m1 = support_metrics(sel["concept_main_condition"].astype(str), eval_df, alpha=alpha)
    m2 = selected_distribution_metrics(sel)

    out = {
        "protocol": protocol,
        "repeat_id": int(repeat_id),
        "budget": int(budget),
        "n_selected_records": int(len(sel)),
    }
    out.update(m1)
    out.update(m2)
    return out


def budget_scout(train_pool, val_df, fractions, repeats, seed):
    rows = []
    n_train_pool = len(train_pool)

    for frac in fractions:
        budget = int(round(float(frac) * n_train_pool))
        budget = max(1, min(budget, n_train_pool))

        for rep in range(int(repeats)):
            rng = np.random.default_rng(int(seed) + rep + int(round(frac * 100000)))

            sel_random = sample_random(train_pool, budget, rng)
            rows.append(evaluate_selected(sel_random, val_df, budget, "random", rep))

            sel_lg = sample_label_guarded_random(train_pool, budget, rng)
            rows.append(evaluate_selected(sel_lg, val_df, budget, "label_guarded_random", rep))

            sel_lucf = select_quota_uniform_complete_first(train_pool, budget, seed=int(seed) + rep + 999)
            rows.append(evaluate_selected(sel_lucf, val_df, budget, "quota_uniform_complete_first", rep))

    detail = pd.DataFrame(rows)

    agg_cols = [
        "n_selected_records",
        "bsm0_file_rate",
        "support_le1_file_rate",
        "support_ge3_file_rate",
        "support_mean",
        "density_risk_alpha0p75",
        "selected_n_concepts",
        "selected_label_entropy_norm",
        "selected_concept_entropy_norm",
        "selected_min_label_count",
        "selected_max_label_count",
    ]

    summary = (
        detail
        .groupby(["budget", "protocol"], sort=True)[agg_cols]
        .agg(["mean", "std", "min", "max"])
    )
    summary.columns = ["_".join([c[0], c[1]]) for c in summary.columns]
    summary = summary.reset_index()

    # Add fraction for readability.
    summary["fraction_of_train_pool"] = summary["budget"] / n_train_pool
    detail["fraction_of_train_pool"] = detail["budget"] / n_train_pool

    return detail, summary


def recommend_budget(summary):
    """
    Conservative recommendation for first classifier run:
    choose a random budget where random BSM0 is neither zero nor overwhelming.
    Prefer moderate coverage fracture: 0.05 <= random bsm0 <= 0.30.
    """
    random_rows = summary[summary["protocol"] == "random"].copy()
    if random_rows.empty:
        return {"recommended_budget": None, "reason": "No random budget scout rows."}

    random_rows["target_ok"] = (
        (random_rows["bsm0_file_rate_mean"] >= 0.05)
        & (random_rows["bsm0_file_rate_mean"] <= 0.30)
    )

    candidates = random_rows[random_rows["target_ok"]].copy()
    if not candidates.empty:
        # Prefer the largest budget in the acceptable fracture range for stable classifier training.
        row = candidates.sort_values("budget", ascending=False).iloc[0]
        return {
            "recommended_budget": int(row["budget"]),
            "recommended_fraction": float(row["fraction_of_train_pool"]),
            "random_bsm0_file_rate_mean": float(row["bsm0_file_rate_mean"]),
            "reason": "Largest candidate budget with random BSM0 in [0.05, 0.30], balancing coverage-fracture visibility and classifier stability.",
        }

    # Fallback: choose budget whose random BSM0 is closest to 0.15.
    random_rows["dist_to_0p15"] = (random_rows["bsm0_file_rate_mean"] - 0.15).abs()
    row = random_rows.sort_values(["dist_to_0p15", "budget"]).iloc[0]
    return {
        "recommended_budget": int(row["budget"]),
        "recommended_fraction": float(row["fraction_of_train_pool"]),
        "random_bsm0_file_rate_mean": float(row["bsm0_file_rate_mean"]),
        "reason": "Fallback: closest random BSM0 to 0.15.",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--fractions", default="0.025,0.05,0.1,0.2,0.4")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20260511)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()

    feature_csv = root / "data" / PROJECT / DATASET / "04_features" / "paderborn_C63_native_time_wpt_w8192_s8192.csv"
    feature_names_json = root / "data" / PROJECT / DATASET / "05_feature_sets" / "F_paderborn_C63_native_feature_names.json"
    feature_audit_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_C63_native_feature_contract_audit_lock.json"
    record_split_csv = root / "data" / PROJECT / DATASET / "02_splits" / "paderborn_fixed_split_assignments.csv"
    window_split_csv = root / "data" / PROJECT / DATASET / "02_splits" / "paderborn_window_split_assignments.csv"
    split_lock_json = root / "data" / PROJECT / DATASET / "06_locks" / "paderborn_fixed_split_contract_lock.json"

    print("[load] reading inputs")
    feature_df = read_csv(feature_csv, "Paderborn C63 feature table")
    feature_names_obj = read_json(feature_names_json, "feature names JSON")
    feature_audit_lock = read_json(feature_audit_lock_json, "09F feature audit lock")
    record_split = read_csv(record_split_csv, "09G record split assignments")
    window_split = read_csv(window_split_csv, "09G window split assignments")
    split_lock = read_json(split_lock_json, "09G split lock")

    feature_names = feature_names_obj.get("feature_names", [])

    out_base = root / "outputs" / PROJECT / DATASET / "09_paderborn_replication" / "main"
    out_dir = out_base / "results" / STEP
    table_dir = out_base / "tables" / STEP
    log_dir = out_base / "logs" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "09_paderborn_replication"
    lock_dir = root / "data" / PROJECT / DATASET / "06_locks"

    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists; use --overwrite: {norm(out_dir)}")

    for d in [out_dir, table_dir, log_dir, ledger_dir, lock_dir]:
        d.mkdir(parents=True, exist_ok=True)

    issues = []
    warnings = []

    if feature_audit_lock.get("status") != "PASS":
        issues.append(f"09F feature audit lock is not PASS: {feature_audit_lock.get('status')}")
    if split_lock.get("ready_for_09H_protocol_input_audit") is not True:
        issues.append("09G split lock is not ready for 09H.")
    if len(feature_names) != 63:
        issues.append(f"Expected 63 feature names, got {len(feature_names)}.")

    # Join feature rows with window split.
    key_cols = ["window_id_global", "file_key", "record_id", "relative_path"]
    missing_feature_keys = [c for c in key_cols if c not in feature_df.columns]
    missing_window_keys = [c for c in key_cols + ["effective_split"] if c not in window_split.columns]
    if missing_feature_keys:
        issues.append(f"Feature table missing key cols: {missing_feature_keys}")
    if missing_window_keys:
        issues.append(f"Window split missing key cols: {missing_window_keys}")

    feat_with_split = feature_df.merge(
        window_split[key_cols + ["effective_split", "split_seed"]],
        on=key_cols,
        how="left",
    )
    if feat_with_split["effective_split"].isna().any():
        issues.append("Some feature rows did not receive split assignment.")

    # Record-level train_pool / val / test for budget scout.
    train_pool = record_split[record_split["effective_split"] == "train_pool"].copy()
    val_df = record_split[record_split["effective_split"] == "val"].copy()
    test_df = record_split[record_split["effective_split"] == "test"].copy()

    if train_pool.empty or val_df.empty or test_df.empty:
        issues.append("One fixed split is empty.")

    # Ensure concept column exists.
    for df in [train_pool, val_df, test_df]:
        if "concept_main_condition" not in df.columns:
            df["concept_main_condition"] = df["label_main"].astype(str) + "__" + df["condition_id"].astype(str)

    split_feature_counts = count_table(feat_with_split, ["effective_split"], "n_window_rows")
    record_split_counts = count_table(record_split, ["effective_split"], "n_records")
    record_label_condition_counts = count_table(record_split, ["effective_split", "label_main", "condition_id"], "n_records")

    protocol_contract_summary = pd.DataFrame([
        {"metric": "feature_rows", "value": int(len(feature_df))},
        {"metric": "feature_columns", "value": int(len(feature_names))},
        {"metric": "record_split_rows", "value": int(len(record_split))},
        {"metric": "window_split_rows", "value": int(len(window_split))},
        {"metric": "train_pool_records", "value": int(len(train_pool))},
        {"metric": "val_records", "value": int(len(val_df))},
        {"metric": "test_holdout_records", "value": int(len(test_df))},
        {"metric": "train_pool_concepts", "value": int(train_pool["concept_main_condition"].nunique())},
        {"metric": "val_concepts", "value": int(val_df["concept_main_condition"].nunique())},
        {"metric": "test_concepts", "value": int(test_df["concept_main_condition"].nunique())},
        {"metric": "eval_target_for_protocol", "value": "val"},
        {"metric": "selection_pool_for_small_sample", "value": "train_pool"},
        {"metric": "test_usage_in_09H", "value": "holdout_only_not_used_for_selection_or_tuning"},
        {"metric": "n_test_rows_used", "value": 0},
        {"metric": "training_run", "value": False},
    ])

    print("[scout] computing no-training budget scout")
    fractions = parse_floats(args.fractions)
    scout_detail, scout_summary = budget_scout(train_pool, val_df, fractions, args.repeats, args.seed)
    recommendation = recommend_budget(scout_summary)

    status = "PASS" if not issues else "REVIEW_REQUIRED"
    ready = status == "PASS"

    protocol_lock_path = lock_dir / "paderborn_protocol_input_contract_lock.json"

    decision = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "protocol_input_policy": {
            "selection_pool": "train_pool",
            "eval_target": "val",
            "test_holdout": "unused_in_selector_or_budget_scout",
            "label_column": "label_main",
            "condition_column": "condition_id",
            "concept_column": "concept_main_condition",
            "feature_set": "paderborn_C63_native",
            "feature_csv": norm(feature_csv),
            "feature_names_json": norm(feature_names_json),
            "record_split_csv": norm(record_split_csv),
            "window_split_csv": norm(window_split_csv),
        },
        "candidate_fractions": fractions,
        "candidate_budgets": sorted([int(round(f * len(train_pool))) for f in fractions]),
        "budget_scout_repeats": int(args.repeats),
        "budget_recommendation": recommendation,
        "ready_for_09I_paderborn_protocol_ladder": ready,
        "n_test_rows_used": 0,
        "training_run": False,
        "model_tuning_run": False,
        "test_used_for_selection": False,
        "issues": issues,
        "warnings": warnings,
    }

    f01 = table_dir / "01_protocol_input_contract_summary.csv"
    f02 = table_dir / "02_split_feature_window_counts.csv"
    f03 = table_dir / "03_record_split_counts.csv"
    f04 = table_dir / "04_record_label_condition_counts.csv"
    f05 = table_dir / "05_budget_scout_detail.csv"
    f06 = table_dir / "06_budget_scout_summary.csv"
    f07 = out_dir / "01_protocol_input_contract_decision.json"
    f08 = out_dir / "README.md"
    f09 = out_dir / "run_manifest.json"
    f10 = ledger_dir / "10_V5_09H_Paderborn_protocol_input_audit_and_budget_scout.md"

    write_csv(f01, protocol_contract_summary)
    write_csv(f02, split_feature_counts)
    write_csv(f03, record_split_counts)
    write_csv(f04, record_label_condition_counts)
    write_csv(f05, scout_detail)
    write_csv(f06, scout_summary)
    write_json(f07, decision)
    write_json(protocol_lock_path, decision)

    manifest = {
        **decision,
        "input_hashes": {
            "feature_csv": sha256_file(feature_csv),
            "feature_names_json": sha256_file(feature_names_json),
            "feature_audit_lock": sha256_file(feature_audit_lock_json),
            "record_split_csv": sha256_file(record_split_csv),
            "window_split_csv": sha256_file(window_split_csv),
            "split_lock": sha256_file(split_lock_json),
        },
        "output_hashes": {
            "protocol_input_contract_lock": sha256_file(protocol_lock_path),
        },
    }
    write_json(f09, manifest)

    readme = f"""# {STEP}

## 做什么
审计 Paderborn 协议实验输入，并做 no-training 小样本预算 coverage-risk scout。此步骤不训练，不调参，不使用 test。

## 输入
```text
{norm(feature_csv)}
{norm(record_split_csv)}
{norm(window_split_csv)}
```

## 输出
```text
{norm(out_dir)}
{norm(protocol_lock_path)}
```

## 输出结果
```text
status = {status}
selection_pool = train_pool
eval_target = val
test_holdout = unused
recommended_budget = {recommendation.get("recommended_budget")}
recommended_fraction = {recommendation.get("recommended_fraction")}
ready_for_09I_paderborn_protocol_ladder = {ready}
n_test_rows_used = 0
training_run = False
```
"""
    write_text(f08, readme)
    write_text(f10, readme)

    f11 = out_dir / "02_output_hashes.csv"
    write_csv(f11, output_hash_rows([protocol_lock_path, f01, f02, f03, f04, f05, f06, f07, f08, f09, f10]))

    print("status=" + status)
    print(f"project={PROJECT}")
    print(f"dataset={DATASET}")
    print(f"step={STEP}")
    print("training_run=False")
    print("model_tuning_run=False")
    print("n_test_rows_used=0")
    print("selection_pool=train_pool")
    print("eval_target=val")
    print("test_holdout=unused")
    print(f"feature_rows={len(feature_df)}")
    print(f"train_pool_records={len(train_pool)}")
    print(f"val_records={len(val_df)}")
    print(f"test_holdout_records={len(test_df)}")
    print(f"candidate_fractions={fractions}")
    print(f"candidate_budgets={decision['candidate_budgets']}")
    print(f"recommended_budget={recommendation.get('recommended_budget')}")
    print(f"recommended_fraction={recommendation.get('recommended_fraction')}")
    print(f"recommended_reason={recommendation.get('reason')}")
    print(f"ready_for_09I_paderborn_protocol_ladder={ready}")
    print(f"issues={issues}")
    print(f"warnings={warnings}")

    print("\nprotocol_input_contract_summary:")
    print(protocol_contract_summary.to_string(index=False))

    print("\nbudget_scout_summary:")
    cols = [
        "budget", "fraction_of_train_pool", "protocol",
        "bsm0_file_rate_mean", "bsm0_file_rate_std",
        "support_le1_file_rate_mean", "support_mean_mean",
        "density_risk_alpha0p75_mean",
        "selected_n_concepts_mean",
        "selected_label_entropy_norm_mean",
        "selected_min_label_count_mean", "selected_max_label_count_mean",
    ]
    print(scout_summary[cols].to_string(index=False))

    print(f"\nprotocol_input_contract_lock_json={norm(protocol_lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"decision_json={norm(f07)}")
    print(f"ledger={norm(f10)}")


if __name__ == "__main__":
    main()
