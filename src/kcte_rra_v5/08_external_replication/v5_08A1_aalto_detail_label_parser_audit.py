#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08A1_Aalto_detail_label_parser_audit"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def norm(s):
    return re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def find_default_raw_dir(root: Path):
    candidates = []
    skip = {"outputs", "data", "src", "ledger", ".venv", ".git", "__pycache__"}
    terms = ["aalto", "gear failure", "3012", "agfd"]
    for p in root.iterdir():
        if not p.is_dir() or p.name.lower() in skip:
            continue
        name = p.name.lower()
        score = sum(1 for t in terms if t in name)
        if score <= 0:
            continue
        try:
            n_csv = sum(1 for _ in p.rglob("*.csv"))
        except Exception:
            n_csv = 0
        if n_csv:
            candidates.append((score, n_csv, p))
    candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return candidates[0][2] if candidates else None


def parse_speed_load(path: Path, raw_dir: Path):
    rel_parts = list(path.relative_to(raw_dir).parts)
    speed = "unknown"
    load = "unknown"
    for token in rel_parts:
        m = re.search(r"(\d+(?:\.\d+)?)\s*rpm", token, flags=re.I)
        if m:
            speed = f"{m.group(1)}rpm"
            break
    for token in rel_parts:
        m = re.search(r"(\d+(?:\.\d+)?)\s*nm", token, flags=re.I)
        if m:
            load = f"{m.group(1)}Nm"
            break
    condition = f"{speed}__{load}" if speed != "unknown" and load != "unknown" else "unknown_condition"
    return speed, load, condition


def parse_installation(path: Path, raw_dir: Path):
    for token in path.relative_to(raw_dir).parts:
        m = re.search(r"inst(?:allation)?[\s_\-]*(\d+)", token, flags=re.I)
        if m:
            return f"Inst_{m.group(1)}"
    return "healthy_direct_or_unknown"


def parse_label_from_agfd_filename(path: Path, raw_dir: Path):
    rel = str(path.relative_to(raw_dir)).replace("\\", "/")
    rel_l = rel.lower()
    stem = path.stem
    stem_n = norm(stem)
    tokens = [t for t in stem_n.split("_") if t]

    if "/healthy/" in f"/{rel_l}/" or "\\healthy\\" in rel_l:
        return {
            "label_binary": "healthy",
            "fault_mode": "healthy",
            "severity": "healthy",
            "gear_pair": next((t.upper() for t in tokens if re.fullmatch(r"gp\d+", t)), "unknown"),
            "label_detail": "healthy",
            "parse_rule": "healthy_folder_gp_file",
        }

    label_binary = "faulty" if "/faulty/" in f"/{rel_l}/" or "\\faulty\\" in rel_l else "unknown"

    severity_set = {"mild", "severe", "medium", "moderate", "light", "heavy", "low", "high"}
    gear_pair = next((t.upper() for t in tokens if re.fullmatch(r"gp\d+", t)), "unknown")
    severity = next((t for t in tokens if t in severity_set), "unknown")

    cut_tokens = []
    for t in tokens:
        if re.fullmatch(r"gp\d+", t):
            continue
        if t in severity_set:
            continue
        cut_tokens.append(t)

    fault_mode = "_".join(cut_tokens).strip("_") if cut_tokens else "faulty_unknown"

    if label_binary == "faulty" and fault_mode != "faulty_unknown" and severity != "unknown":
        label_detail = f"{fault_mode}_{severity}"
        rule = "fault_mode_plus_severity_from_filename"
    elif label_binary == "faulty" and fault_mode != "faulty_unknown":
        label_detail = fault_mode
        rule = "fault_mode_only_filename_review"
    else:
        label_detail = "unknown"
        rule = "unparsed_review"

    return {
        "label_binary": label_binary,
        "fault_mode": fault_mode,
        "severity": severity,
        "gear_pair": gear_pair,
        "label_detail": label_detail,
        "parse_rule": rule,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--raw_dir", default="")
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    raw_dir = Path(args.raw_dir).resolve() if args.raw_dir else find_default_raw_dir(root)

    out_base = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = ensure_dir(out_base / "results" / STEP)
    table_dir = ensure_dir(out_base / "tables" / STEP)
    log_dir = ensure_dir(out_base / "logs" / STEP)
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")

    status = "PASS"
    issues = []
    fatal_issues = []

    if raw_dir is None or not raw_dir.exists():
        status = "FAIL"
        fatal_issues.append("Aalto raw_dir not found. Provide --raw_dir.")
        csvs = []
    else:
        csvs = sorted(raw_dir.rglob("*.csv"))

    if not csvs:
        status = "FAIL"
        fatal_issues.append("No CSV files found.")

    rows = []
    for p in csvs:
        speed, load, condition = parse_speed_load(p, raw_dir)
        lab = parse_label_from_agfd_filename(p, raw_dir)
        installation = parse_installation(p, raw_dir)
        rows.append({
            "relative_path": str(p.relative_to(raw_dir)),
            "file_name": p.name,
            "label_binary": lab["label_binary"],
            "fault_mode": lab["fault_mode"],
            "severity": lab["severity"],
            "label_detail": lab["label_detail"],
            "gear_pair": lab["gear_pair"],
            "installation": installation,
            "speed": speed,
            "load": load,
            "condition_id": condition,
            "concept_binary": f'{lab["label_binary"]}__{condition}',
            "concept_detail": f'{lab["label_detail"]}__{condition}',
            "parse_rule": lab["parse_rule"],
            "size_bytes": p.stat().st_size,
        })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "01_aalto_detail_label_parse_by_file.csv", index=False, encoding="utf-8-sig")

    def nunique_clean(col, bad=("unknown", "unknown_condition")):
        if df.empty or col not in df:
            return 0
        return int(df.loc[~df[col].isin(bad), col].nunique())

    summary = [
        {"metric": "n_files", "value": int(len(df))},
        {"metric": "n_label_binary", "value": nunique_clean("label_binary")},
        {"metric": "n_fault_modes_including_healthy", "value": nunique_clean("fault_mode")},
        {"metric": "n_severity_including_healthy", "value": nunique_clean("severity")},
        {"metric": "n_label_detail", "value": nunique_clean("label_detail")},
        {"metric": "n_conditions", "value": nunique_clean("condition_id")},
        {"metric": "n_concepts_binary", "value": nunique_clean("concept_binary")},
        {"metric": "n_concepts_detail", "value": nunique_clean("concept_detail")},
        {"metric": "n_unparsed_label_detail", "value": int((df["label_detail"] == "unknown").sum()) if not df.empty else 0},
        {"metric": "n_unparsed_condition", "value": int((df["condition_id"] == "unknown_condition").sum()) if not df.empty else 0},
    ]
    pd.DataFrame(summary).to_csv(table_dir / "01_aalto_detail_label_parse_summary.csv", index=False, encoding="utf-8-sig")

    dist_rows = []
    for col in ["label_binary", "fault_mode", "severity", "label_detail", "gear_pair", "installation", "condition_id", "concept_detail", "parse_rule"]:
        if col in df:
            for k, v in Counter(df[col]).most_common():
                dist_rows.append({"field": col, "value": k, "count": int(v)})
    pd.DataFrame(dist_rows).to_csv(table_dir / "02_aalto_detail_label_parse_distributions.csv", index=False, encoding="utf-8-sig")

    n_label_detail = nunique_clean("label_detail")
    n_conditions = nunique_clean("condition_id")
    n_concepts_detail = nunique_clean("concept_detail")
    n_unparsed_label = int((df["label_detail"] == "unknown").sum()) if not df.empty else 0
    n_unparsed_condition = int((df["condition_id"] == "unknown_condition").sum()) if not df.empty else 0

    if status == "PASS":
        if n_label_detail != 9:
            issues.append(f"label_detail_count_review_expected_9_got_{n_label_detail}")
        if n_conditions != 18:
            issues.append(f"condition_count_review_expected_18_got_{n_conditions}")
        if n_unparsed_label > 0:
            issues.append(f"unparsed_label_detail_rows_{n_unparsed_label}")
        if n_unparsed_condition > 0:
            issues.append(f"unparsed_condition_rows_{n_unparsed_condition}")

    main_status = "AALTO_DETAIL_LABEL_PARSE_AUDIT_READY"
    if fatal_issues:
        main_status = "AALTO_DETAIL_LABEL_PARSE_AUDIT_FAILED"
    elif issues:
        main_status = "AALTO_DETAIL_LABEL_PARSE_REVIEW_NEEDED"

    decision = {
        "status": status,
        "main_status": main_status,
        "created_at": now(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "raw_dir": str(raw_dir) if raw_dir else "",
        "n_files": int(len(df)),
        "n_label_binary": nunique_clean("label_binary"),
        "n_fault_modes_including_healthy": nunique_clean("fault_mode"),
        "n_severity_including_healthy": nunique_clean("severity"),
        "n_label_detail": n_label_detail,
        "n_conditions": n_conditions,
        "n_concepts_detail": n_concepts_detail,
        "n_unparsed_label_detail": n_unparsed_label,
        "n_unparsed_condition": n_unparsed_condition,
        "expected_label_detail_policy": "AGFD detail label = healthy OR fault_mode + severity; expected 9 classes for AGFD 3012Hz.",
        "inventory_only": True,
        "metadata_lock_created": False,
        "sensor_lock_created": False,
        "window_contract_created": False,
        "feature_extraction_done": False,
        "split_created": False,
        "training_run": False,
        "n_test_rows_used": 0,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }
    write_json(decision, out_dir / "03_aalto_detail_label_parse_decision.json")
    write_json({**decision, "args": vars(args), "output_dir": str(out_dir), "table_dir": str(table_dir)}, out_dir / "run_manifest.json")

    readme = f"""# {STEP}

## 做什么
修正 Aalto 详细标签解析审计：`label_detail = healthy` 或 `fault_mode + severity`。

## 输入
`{raw_dir}`

## 输出
- `01_aalto_detail_label_parse_by_file.csv`
- `01_aalto_detail_label_parse_summary.csv`
- `02_aalto_detail_label_parse_distributions.csv`
- `03_aalto_detail_label_parse_decision.json`

## 结果
- status = `{status}`
- main_status = `{main_status}`
- n_label_detail = `{n_label_detail}`
- n_conditions = `{n_conditions}`
- n_test_rows_used = `0`
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态

```text
status = {status}
main_status = {main_status}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 这一步做什么

修正 Aalto AGFD 详细标签解析，只做审计，不生成正式 metadata/split/window/feature。

## 关键结果

```text
n_files = {len(df)}
n_label_binary = {decision["n_label_binary"]}
n_fault_modes_including_healthy = {decision["n_fault_modes_including_healthy"]}
n_severity_including_healthy = {decision["n_severity_including_healthy"]}
n_label_detail = {n_label_detail}
n_conditions = {n_conditions}
n_concepts_detail = {n_concepts_detail}
n_test_rows_used = 0
```

## 判断

正式外部复现的 detailed label 应使用：

```text
healthy
fault_mode + severity
```

如果 `n_label_detail != 9`，不能进入 metadata lock。
"""
    ledger_path = ledger_dir / "35_V5_08A1_Aalto_detail_label_parser_audit.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    print(f"status={status}")
    print(f"main_status={main_status}")
    print(f"raw_dir={raw_dir}")
    print(f"n_files={len(df)}")
    print(f"n_label_binary={decision['n_label_binary']}")
    print(f"n_fault_modes_including_healthy={decision['n_fault_modes_including_healthy']}")
    print(f"n_severity_including_healthy={decision['n_severity_including_healthy']}")
    print(f"n_label_detail={n_label_detail}")
    print(f"n_conditions={n_conditions}")
    print(f"n_concepts_detail={n_concepts_detail}")
    print(f"n_unparsed_label_detail={n_unparsed_label}")
    print(f"n_unparsed_condition={n_unparsed_condition}")
    print("inventory_only=True")
    print("metadata_lock_created=False")
    print("sensor_lock_created=False")
    print("window_contract_created=False")
    print("feature_extraction_done=False")
    print("split_created=False")
    print("training_run=False")
    print("n_test_rows_used=0")
    print(f"output_dir={out_dir}")
    print(f"ledger_file={ledger_path}")

    if status != "PASS":
        sys.exit(1)


if __name__ == "__main__":
    main()
