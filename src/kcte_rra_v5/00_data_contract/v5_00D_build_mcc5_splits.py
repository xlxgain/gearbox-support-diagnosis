#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


SEED = 20260509
REPEATS = 30
FRACTIONS = [0.2, 0.4]
PROTOCOLS = ["random", "coverage_aware"]
WEAK_LABELS = {"health", "gear_wear", "teeth_break", "teeth_crack"}
EXPECTED_N_FILES = 240
EXPECTED_FIXED_COUNTS = {"train_pool": 144, "val": 48, "test": 48}


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path: Path) -> str:
    return str(path).replace("/", os.sep)


def rel_norm(path: Path, root: Path) -> str:
    try:
        return norm(path.relative_to(root))
    except Exception:
        return norm(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_dict(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def output_hashes(root: Path, files):
    rows = []
    for p in files:
        rows.append({
            "path": norm(p),
            "relative_path": rel_norm(p, root),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p) if p.exists() else "",
        })
    return rows


def target_counts_for_label(n):
    if n == 36:
        return {"train_pool": 22, "val": 7, "test": 7}
    if n == 12:
        return {"train_pool": 6, "val": 3, "test": 3}
    train = int(round(n * 0.60))
    val = int(round(n * 0.20))
    test = n - train - val
    return {"train_pool": train, "val": val, "test": test}


def split_label_rows(label_rows, rng):
    n = len(label_rows)
    target = target_counts_for_label(n)

    groups = defaultdict(list)
    for r in label_rows:
        groups[r["label_speed_load"]].append(r)

    group_items = list(groups.items())
    rng.shuffle(group_items)
    assignments = {}

    if all(len(v) in {2, 6} for _, v in group_items):
        current = Counter()
        leftovers = []

        for concept, rows in group_items:
            rows = list(rows)
            rng.shuffle(rows)
            if len(rows) == 6:
                base = ["train_pool", "train_pool", "train_pool", "val", "test"]
                for rr, sp in zip(rows[:5], base):
                    assignments[rr["_file_key"]] = sp
                    current[sp] += 1
                leftovers.append(rows[5])
            elif len(rows) == 2:
                assignments[rows[0]["_file_key"]] = "train_pool"
                current["train_pool"] += 1
                leftovers.append(rows[1])

        need = []
        for sp in ["train_pool", "val", "test"]:
            k = target[sp] - current[sp]
            if k < 0:
                return split_label_rows_fallback(label_rows, target, rng)
            need.extend([sp] * k)

        if len(need) != len(leftovers):
            return split_label_rows_fallback(label_rows, target, rng)

        rng.shuffle(need)
        rng.shuffle(leftovers)
        for rr, sp in zip(leftovers, need):
            assignments[rr["_file_key"]] = sp

        return assignments

    return split_label_rows_fallback(label_rows, target, rng)


def split_label_rows_fallback(label_rows, target, rng):
    rows = list(label_rows)
    rng.shuffle(rows)
    labels = []
    for sp in ["train_pool", "val", "test"]:
        labels.extend([sp] * target[sp])
    if len(labels) != len(rows):
        labels = labels[:len(rows)]
        while len(labels) < len(rows):
            labels.append("train_pool")
    rng.shuffle(labels)
    return {r["_file_key"]: sp for r, sp in zip(rows, labels)}


def build_fixed_split(metadata_rows):
    rng = random.Random(SEED)
    by_label = defaultdict(list)
    for r in metadata_rows:
        by_label[r["label_8class"]].append(r)

    split_map = {}
    for label, rows in sorted(by_label.items()):
        local_seed = SEED + sum(ord(c) for c in label)
        local_rng = random.Random(local_seed)
        split_map.update(split_label_rows(rows, local_rng))

    fixed_rows = []
    for r in sorted(metadata_rows, key=lambda x: x["_file_key"]):
        sp = split_map[r["_file_key"]]
        rr = dict(r)
        rr["fixed_split"] = sp
        rr["is_train_pool"] = int(sp == "train_pool")
        rr["is_val"] = int(sp == "val")
        rr["is_test"] = int(sp == "test")
        fixed_rows.append(rr)

    return fixed_rows


def support_counts(train_rows):
    c = Counter()
    for r in train_rows:
        c[r["label_speed_load"]] += 1
    return c


def coverage_metrics(selected_rows, test_rows):
    c = support_counts(selected_rows)
    all_support = [c[t["label_speed_load"]] for t in test_rows]
    weak_support = [c[t["label_speed_load"]] for t in test_rows if t["label_8class"] in WEAK_LABELS]

    def mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "bsm0_all": mean([1 if x == 0 else 0 for x in all_support]),
        "bsm0_weak": mean([1 if x == 0 else 0 for x in weak_support]),
        "lowcov_le1_all": mean([1 if x <= 1 else 0 for x in all_support]),
        "lowcov_le1_weak": mean([1 if x <= 1 else 0 for x in weak_support]),
        "support_mean_all": mean(all_support),
        "support_mean_weak": mean(weak_support),
        "support0_rate_all": mean([1 if x == 0 else 0 for x in all_support]),
        "support1_rate_all": mean([1 if x == 1 else 0 for x in all_support]),
        "support2_rate_all": mean([1 if x == 2 else 0 for x in all_support]),
        "support_ge3_rate_all": mean([1 if x >= 3 else 0 for x in all_support]),
    }


def select_random(train_pool_rows, budget, rng):
    return rng.sample(train_pool_rows, budget)


def select_coverage_aware(train_pool_rows, test_rows, budget, rng, alpha=0.75):
    selected = []
    remaining = list(train_pool_rows)
    rng.shuffle(remaining)
    target_by_concept = Counter(t["label_speed_load"] for t in test_rows)
    label_target = Counter(t["label_8class"] for t in test_rows)
    selected_label = Counter()
    support = Counter()

    for _ in range(budget):
        best_idx = None
        best_score = None

        for idx, cand in enumerate(remaining):
            concept = cand["label_speed_load"]
            label = cand["label_8class"]
            n = support[concept]
            m = target_by_concept.get(concept, 0)

            hard_gain = m if n == 0 else 0
            density_gain = m * (math.exp(-alpha * n) - math.exp(-alpha * (n + 1))) if m else 0.0
            label_need = max(0, label_target[label] - selected_label[label])
            label_bonus = 1e-4 * label_need
            score = (hard_gain, density_gain, label_bonus, -selected_label[label], -idx)

            if best_score is None or score > best_score:
                best_score = score
                best_idx = idx

        cand = remaining.pop(best_idx)
        selected.append(cand)
        support[cand["label_speed_load"]] += 1
        selected_label[cand["label_8class"]] += 1

    return selected


def build_small_sample_assignments(fixed_rows):
    train_pool = [r for r in fixed_rows if r["fixed_split"] == "train_pool"]
    val_rows = [r for r in fixed_rows if r["fixed_split"] == "val"]
    test_rows = [r for r in fixed_rows if r["fixed_split"] == "test"]

    all_by_key = {r["_file_key"]: r for r in fixed_rows}
    budgets = {f: int(round(f * len(train_pool))) for f in FRACTIONS}

    assignment_rows = []
    audit_rows = []

    for fraction in FRACTIONS:
        budget = budgets[fraction]
        for repeat_id in range(REPEATS):
            for protocol in PROTOCOLS:
                rng = random.Random(SEED + repeat_id * 1000 + int(fraction * 100) * 10 + len(protocol))

                if protocol == "random":
                    selected = select_random(train_pool, budget, rng)
                elif protocol == "coverage_aware":
                    selected = select_coverage_aware(train_pool, test_rows, budget, rng)
                else:
                    raise ValueError(protocol)

                selected_keys = {r["_file_key"] for r in selected}
                metrics = coverage_metrics(selected, test_rows)

                audit = {
                    "fraction": fraction,
                    "repeat_id": repeat_id,
                    "protocol": protocol,
                    "n_train_files": len(selected),
                    "n_val_files": len(val_rows),
                    "n_test_files": len(test_rows),
                }
                audit.update(metrics)
                audit_rows.append(audit)

                for key in sorted(all_by_key):
                    base = all_by_key[key]
                    if key in selected_keys:
                        small_role = "train"
                    elif base["fixed_split"] == "val":
                        small_role = "val"
                    elif base["fixed_split"] == "test":
                        small_role = "test"
                    else:
                        small_role = "unused_train_pool"

                    assignment_rows.append({
                        "_file_key": key,
                        "fraction": fraction,
                        "repeat_id": repeat_id,
                        "protocol": protocol,
                        "small_split": small_role,
                        "fixed_split": base["fixed_split"],
                        "label_8class": base["label_8class"],
                        "severity": base["severity"],
                        "condition_type": base["condition_type"],
                        "speed_condition": base["speed_condition"],
                        "load_condition": base["load_condition"],
                        "label_speed_load": base["label_speed_load"],
                        "label_speed_load_severity": base["label_speed_load_severity"],
                        "is_train": int(small_role == "train"),
                        "is_val": int(small_role == "val"),
                        "is_test": int(small_role == "test"),
                        "is_unused_train_pool": int(small_role == "unused_train_pool"),
                    })

    return assignment_rows, audit_rows, budgets


def summary_count(rows, keys, count_name="count"):
    c = Counter(tuple(r[k] for k in keys) for r in rows)
    out = []
    for vals, count in sorted(c.items()):
        row = {k: v for k, v in zip(keys, vals)}
        row[count_name] = count
        out.append(row)
    return out


def write_readme(path: Path, metadata_path: Path, data_dir: Path, out_dir: Path, summary):
    text = f"""# V5-00D MCC5 splits

## 1. 在做什么

从 V5 metadata 重建固定 file-level split 和 small-sample random / coverage-aware split。

## 2. 输入

```text
输入地址：
{norm(metadata_path)}
```

## 3. 输出

```text
输出地址：
{norm(data_dir)}
{norm(out_dir)}
```

## 4. 输出结果

```text
status = {summary["status"]}
fixed_train_pool = {summary["fixed_counts"].get("train_pool", 0)}
fixed_val = {summary["fixed_counts"].get("val", 0)}
fixed_test = {summary["fixed_counts"].get("test", 0)}
n_repeats = {summary["n_repeats"]}
fractions = {summary["fractions"]}
protocols = {summary["protocols"]}
n_small_sample_rows = {summary["n_small_sample_rows"]}
n_coverage_audit_rows = {summary["n_coverage_audit_rows"]}
```
"""
    path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    metadata_path = root / "data" / "kcte_rra_v5" / "MCC5" / "01_metadata" / "metadata.csv"
    data_dir = root / "data" / "kcte_rra_v5" / "MCC5" / "02_splits"
    out_dir = root / "outputs" / "kcte_rra_v5" / "MCC5" / "00_data_contract" / "main" / "results" / "V5_00D_splits"

    if not metadata_path.exists():
        raise SystemExit(f"Metadata not found: {norm(metadata_path)}")
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"Output exists. Use --overwrite: {norm(out_dir)}")

    data_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_rows = read_csv_dict(metadata_path)
    fixed_rows = build_fixed_split(metadata_rows)
    small_rows, audit_rows, budgets = build_small_sample_assignments(fixed_rows)

    fixed_counts = dict(Counter(r["fixed_split"] for r in fixed_rows))
    small_n = len(small_rows)
    audit_n = len(audit_rows)

    train_keys = {r["_file_key"] for r in fixed_rows if r["fixed_split"] == "train_pool"}
    val_keys = {r["_file_key"] for r in fixed_rows if r["fixed_split"] == "val"}
    test_keys = {r["_file_key"] for r in fixed_rows if r["fixed_split"] == "test"}

    issues = []
    if len(fixed_rows) != EXPECTED_N_FILES:
        issues.append(f"n_files_expected_{EXPECTED_N_FILES}_got_{len(fixed_rows)}")
    if fixed_counts != EXPECTED_FIXED_COUNTS:
        issues.append(f"fixed_counts_expected_{EXPECTED_FIXED_COUNTS}_got_{fixed_counts}")
    if train_keys & val_keys or train_keys & test_keys or val_keys & test_keys:
        issues.append("fixed_split_overlap")
    expected_small_rows = len(fixed_rows) * REPEATS * len(FRACTIONS) * len(PROTOCOLS)
    if small_n != expected_small_rows:
        issues.append(f"n_small_rows_expected_{expected_small_rows}_got_{small_n}")
    expected_audit_rows = REPEATS * len(FRACTIONS) * len(PROTOCOLS)
    if audit_n != expected_audit_rows:
        issues.append(f"n_audit_rows_expected_{expected_audit_rows}_got_{audit_n}")

    status = "PASS" if not issues else "REVIEW_REQUIRED"

    fixed_csv = data_dir / "fixed_split_assignments.csv"
    small_csv = data_dir / "small_sample_split_assignments.csv"
    audit_csv = data_dir / "small_sample_coverage_bsm_by_repeat.csv"

    write_csv(fixed_csv, fixed_rows)
    write_csv(small_csv, small_rows)
    write_csv(audit_csv, audit_rows)

    out_fixed_csv = out_dir / "01_fixed_split_assignments.csv"
    out_small_csv = out_dir / "02_small_sample_split_assignments.csv"
    out_audit_csv = out_dir / "03_small_sample_coverage_bsm_by_repeat.csv"
    write_csv(out_fixed_csv, fixed_rows)
    write_csv(out_small_csv, small_rows)
    write_csv(out_audit_csv, audit_rows)

    fixed_summary_csv = out_dir / "04_fixed_split_summary.csv"
    small_summary_csv = out_dir / "05_small_sample_summary.csv"
    write_csv(fixed_summary_csv, summary_count(fixed_rows, ["fixed_split"]))
    write_csv(small_summary_csv, summary_count(small_rows, ["fraction", "protocol", "small_split"]))

    label_split_csv = out_dir / "06_fixed_label_split_counts.csv"
    lsl_split_csv = out_dir / "07_fixed_lsl_split_counts.csv"
    write_csv(label_split_csv, summary_count(fixed_rows, ["label_8class", "fixed_split"]))
    write_csv(lsl_split_csv, summary_count(fixed_rows, ["label_speed_load", "fixed_split"]))

    audit_focus_rows = []
    for k in ["fraction", "protocol"]:
        pass
    grouped = defaultdict(list)
    for r in audit_rows:
        grouped[(r["fraction"], r["protocol"])].append(r)
    for (fraction, protocol), rows in sorted(grouped.items()):
        def mean(key):
            return sum(float(r[key]) for r in rows) / len(rows)
        audit_focus_rows.append({
            "fraction": fraction,
            "protocol": protocol,
            "n_repeats": len(rows),
            "n_train_files_mean": mean("n_train_files"),
            "bsm0_all_mean": mean("bsm0_all"),
            "bsm0_weak_mean": mean("bsm0_weak"),
            "lowcov_le1_all_mean": mean("lowcov_le1_all"),
            "lowcov_le1_weak_mean": mean("lowcov_le1_weak"),
            "support_mean_all": mean("support_mean_all"),
            "support_mean_weak": mean("support_mean_weak"),
            "support0_rate_all": mean("support0_rate_all"),
            "support1_rate_all": mean("support1_rate_all"),
            "support2_rate_all": mean("support2_rate_all"),
            "support_ge3_rate_all": mean("support_ge3_rate_all"),
        })
    audit_focus_csv = out_dir / "08_small_sample_coverage_summary.csv"
    write_csv(audit_focus_csv, audit_focus_rows)

    summary = {
        "status": status,
        "created_at": now_str(),
        "project": "kcte_rra_v5",
        "step": "V5-00D_splits",
        "dataset": "MCC5",
        "root": norm(root),
        "input_metadata": norm(metadata_path),
        "data_dir": norm(data_dir),
        "output_dir": norm(out_dir),
        "seed": SEED,
        "n_files": len(fixed_rows),
        "fixed_counts": fixed_counts,
        "n_repeats": REPEATS,
        "fractions": FRACTIONS,
        "protocols": PROTOCOLS,
        "budgets": budgets,
        "n_small_sample_rows": small_n,
        "n_coverage_audit_rows": audit_n,
        "issues": issues,
        "note": "V5 formal budgets use round(fraction * fixed_train_pool). Main fraction 0.4 remains 58 train files.",
    }

    data_manifest = data_dir / "run_manifest.json"
    data_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    run_manifest = out_dir / "run_manifest.json"
    run_manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = out_dir / "README.md"
    ledger = out_dir / "v5_00D_splits_ledger.md"
    write_readme(readme, metadata_path, data_dir, out_dir, summary)
    write_readme(ledger, metadata_path, data_dir, out_dir, summary)

    outputs = [
        fixed_csv, small_csv, audit_csv, data_manifest,
        out_fixed_csv, out_small_csv, out_audit_csv,
        fixed_summary_csv, small_summary_csv, label_split_csv, lsl_split_csv, audit_focus_csv,
        run_manifest, readme, ledger,
    ]
    hash_csv = out_dir / "09_output_hashes.csv"
    write_csv(hash_csv, output_hashes(root, outputs))

    print(f"status = {status}")
    print("project = kcte_rra_v5")
    print("step = V5-00D_splits")
    print("dataset = MCC5")
    print(f"seed = {SEED}")
    print(f"n_files = {len(fixed_rows)}")
    print(f"fixed_counts = {fixed_counts}")
    print(f"n_repeats = {REPEATS}")
    print(f"fractions = {FRACTIONS}")
    print(f"protocols = {PROTOCOLS}")
    print(f"budgets = {budgets}")
    print(f"n_small_sample_rows = {small_n}")
    print(f"n_coverage_audit_rows = {audit_n}")
    print(f"issues = {issues}")
    print(f"fixed_split = {norm(fixed_csv)}")
    print(f"small_sample_split = {norm(small_csv)}")
    print(f"coverage_audit = {norm(audit_csv)}")
    print(f"coverage_summary = {norm(audit_focus_csv)}")
    print(f"output_dir = {norm(out_dir)}")
    print(f"manifest = {norm(run_manifest)}")
    print(f"ledger = {norm(ledger)}")
    print(f"output_hashes = {norm(hash_csv)}")


if __name__ == "__main__":
    main()
