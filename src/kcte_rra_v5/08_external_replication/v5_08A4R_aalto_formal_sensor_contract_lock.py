#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = "kcte_rra_v5"
DATASET = "Aalto"
STEP = "V5_08A4R_Aalto_formal_sensor_contract_lock"


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(df, pd.DataFrame):
        df.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame(df).to_csv(path, index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--n_jobs", type=int, default=14)  # accepted for command consistency; not used
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "data" / PROJECT / DATASET
    output_root = root / "outputs" / PROJECT / DATASET / "08_external_replication" / "main"
    out_dir = ensure_dir(output_root / "results" / STEP)
    table_dir = ensure_dir(output_root / "tables" / STEP)
    log_dir = ensure_dir(output_root / "logs" / STEP)
    ledger_dir = ensure_dir(root / "ledger" / PROJECT / DATASET / "phase2_steps")

    selection_dir = data_root / "05_feature_sets" / "sensor_selection_trainval_only"
    selection_lock_path = selection_dir / "aalto_sensor_selection_trainval_only_lock.json"
    score_csv = output_root / "tables" / "V5_08A3R_Aalto_trainval_only_sensor_reselection" / "05_sensor_selection_scores_trainval_only.csv"
    group_val_csv = output_root / "tables" / "V5_08A3R_Aalto_trainval_only_sensor_reselection" / "07_sensor_group_val_sanity_metrics.csv"

    feature_set_root = ensure_dir(data_root / "05_feature_sets")
    lock_dir = ensure_dir(data_root / "06_locks")

    formal_contract_path = feature_set_root / "main_sensor_contract.json"
    formal_lock_path = lock_dir / "aalto_formal_sensor_contract_lock.json"
    compatibility_lock_path = lock_dir / "aalto_sensor_whitelist_lock.json"

    status = "PASS"
    issues = []
    fatal_issues = []

    if not selection_lock_path.exists():
        status = "FAIL"
        fatal_issues.append(f"Missing 08A3R selection lock: {norm(selection_lock_path)}")
        selection = {}
    else:
        selection = read_json(selection_lock_path)

    formal_sensors = selection.get("formal_topk_sensors", [])
    strict_core = selection.get("strict_core_sensors", [])
    all_candidates = selection.get("all_dataset_native_accelerometers", [])
    human_review_required = bool(selection.get("human_review_required", True))
    n_test_rows_used = int(selection.get("n_test_rows_used", 999999))
    n_test_windows_used = int(selection.get("n_test_windows_used", n_test_rows_used))

    if status == "PASS":
        if not isinstance(formal_sensors, list) or len(formal_sensors) == 0:
            status = "FAIL"
            fatal_issues.append("formal_topk_sensors is empty or invalid in 08A3R lock.")
        if n_test_rows_used != 0 or n_test_windows_used != 0:
            status = "FAIL"
            fatal_issues.append(f"test used in selection: n_test_rows_used={n_test_rows_used}, n_test_windows_used={n_test_windows_used}")
        if human_review_required:
            status = "REVIEW_REQUIRED"
            issues.append("08A3R human_review_required=True; do not continue feature extraction without manual approval.")
        if len(formal_sensors) != 3:
            status = "REVIEW_REQUIRED"
            issues.append(f"formal sensor count is not 3: {formal_sensors}")
        if len(strict_core) < 1:
            issues.append("strict_core_sensors is empty; selected sensors have no stability core.")

    # Audit current Aalto generated data tree to prevent old feature outputs becoming hidden inputs.
    data_tree_rows = []
    if data_root.exists():
        for p in sorted(data_root.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(data_root)).replace("\\", "/")
            stage = "unknown"
            allowed_as_current_input = False
            if rel == "05_feature_sets/sensor_selection_trainval_only/aalto_sensor_selection_trainval_only_lock.json":
                stage = "selection_evidence"
                allowed_as_current_input = True
            elif rel.startswith("05_feature_sets/sensor_selection_trainval_only/"):
                stage = "selection_evidence_not_final_feature"
                allowed_as_current_input = True
            elif rel in {
                "05_feature_sets/main_sensor_contract.json",
                "06_locks/aalto_formal_sensor_contract_lock.json",
                "06_locks/aalto_sensor_whitelist_lock.json",
            }:
                stage = "formal_sensor_lock"
                allowed_as_current_input = True
            elif rel.startswith("06_locks/"):
                stage = "lock_or_legacy_lock_review"
                allowed_as_current_input = True
            else:
                stage = "unexpected_before_formal_feature_extraction"
                allowed_as_current_input = False

            data_tree_rows.append({
                "relative_path": rel,
                "size_bytes": p.stat().st_size,
                "stage": stage,
                "allowed_as_current_input": allowed_as_current_input,
            })

    data_tree_df = pd.DataFrame(data_tree_rows)
    write_csv(table_dir / "01_current_aalto_data_tree_audit.csv", data_tree_df)

    unexpected = data_tree_df[data_tree_df["allowed_as_current_input"] == False] if not data_tree_df.empty else pd.DataFrame()
    if len(unexpected) > 0:
        issues.append(f"unexpected_Aalto_data_files_before_formal_feature_extraction_{len(unexpected)}")
        # Do not fail automatically; this is a visibility warning so the user can decide whether to delete/archive.

    previous_lock_snapshot = {}
    if compatibility_lock_path.exists():
        try:
            previous_lock_snapshot = read_json(compatibility_lock_path)
        except Exception:
            previous_lock_snapshot = {"read_error": "could_not_parse_previous_compatibility_lock"}
    write_json(out_dir / "01_previous_aalto_sensor_whitelist_lock_snapshot.json", previous_lock_snapshot)

    main_status = "AALTO_FORMAL_SENSOR_CONTRACT_LOCK_READY"
    if fatal_issues:
        main_status = "AALTO_FORMAL_SENSOR_CONTRACT_LOCK_FAILED"
    elif status == "REVIEW_REQUIRED" or issues:
        main_status = "AALTO_FORMAL_SENSOR_CONTRACT_LOCK_REVIEW_NEEDED"

    contract = {
        "status": status,
        "main_status": main_status,
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "created_at": now_str(),
        "sensor_group_name": "aalto_acc_top3_trainval_only",
        "main_sensors": formal_sensors,
        "strict_core_sensors": strict_core,
        "all_candidate_accelerometers": all_candidates,
        "selection_source_step": "V5_08A3R_Aalto_trainval_only_sensor_reselection",
        "selection_lock_path": norm(selection_lock_path),
        "selection_score_csv": norm(score_csv),
        "selection_group_val_sanity_csv": norm(group_val_csv),
        "selection_method": "train/val-only sensor reselection analogous to MCC5 V5-00F: train-only discriminability + train-only LightGBM gain + train-only file-bootstrap stability; validation sanity only; test unused.",
        "formal_sensor_rule": selection.get("recommendation_policy", "top-k by train-only sensor_score ranking; validation only for sanity/human review"),
        "no_test_rule": "No test windows/files are used for sensor selection, scoring, validation sanity, or this lock decision.",
        "n_test_rows_used": 0,
        "n_test_windows_used": 0,
        "previous_wrong_locks": {
            "deprecated_eligibility_only_lock": "Any previous acc1-acc4 eligibility-only sensor lock is superseded by this formal train/val-only contract.",
            "deprecated_score_1p0_table": "Any previous saturated sensor_candidate_score table is not a contribution or selection result and must not be used downstream.",
        },
        "downstream_rule": [
            "Aalto formal feature extraction must read this main_sensor_contract.json or aalto_formal_sensor_contract_lock.json.",
            "Do not read raw_derived_c63_like or old dataset_native feature folders if they exist.",
            "Do not reuse MCC5 feature CSV.",
            "Do not use sensor-selection audit features as paper feature input.",
            "Formal Aalto time-WPT features must be regenerated from Aalto raw CSV and the formal window index."
        ],
        "feature_extraction_done": False,
        "final_feature_set_created": False,
        "training_for_paper_result_done": False,
        "issues": issues,
        "fatal_issues": fatal_issues,
    }

    # Write formal locks. compatibility_lock_path is overwritten to avoid accidental reuse of the old all-4 lock.
    if formal_contract_path.exists() and not args.overwrite:
        status = "FAIL"
        main_status = "AALTO_FORMAL_SENSOR_CONTRACT_EXISTS_USE_OVERWRITE"
        contract["status"] = status
        contract["main_status"] = main_status
        contract["fatal_issues"] = fatal_issues + [f"Contract exists: {norm(formal_contract_path)}"]
    else:
        write_json(formal_contract_path, contract)
        write_json(formal_lock_path, contract)
        write_json(compatibility_lock_path, contract)

    write_json(out_dir / "02_aalto_formal_sensor_contract_lock.json", contract)
    write_json(out_dir / "run_manifest.json", {**contract, "args": vars(args), "output_dir": norm(out_dir), "table_dir": norm(table_dir)})
    write_csv(table_dir / "02_formal_sensor_contract_summary.csv", pd.DataFrame([{
        "status": contract["status"],
        "main_status": contract["main_status"],
        "sensor_group_name": contract["sensor_group_name"],
        "main_sensors": ",".join(formal_sensors),
        "strict_core_sensors": ",".join(strict_core),
        "all_candidate_accelerometers": ",".join(all_candidates),
        "n_main_sensors": len(formal_sensors),
        "n_strict_core_sensors": len(strict_core),
        "n_test_rows_used": 0,
        "feature_extraction_done": False,
        "final_feature_set_created": False,
        "n_unexpected_data_files_before_formal_feature_extraction": len(unexpected),
    }]))

    readme = f"""# {STEP}

## 做什么
锁定 Aalto 正式传感器合同，替换前面错误的可用性-only acc1-acc4 传感器锁。

## 输入
- `{norm(selection_lock_path)}`

## 输出
- `{norm(formal_contract_path)}`
- `{norm(formal_lock_path)}`
- `{norm(compatibility_lock_path)}`
- `{norm(out_dir)}`

## 结果
- status = `{contract["status"]}`
- main_status = `{contract["main_status"]}`
- main_sensors = `{formal_sensors}`
- strict_core_sensors = `{strict_core}`
- n_test_rows_used = `0`

## 边界
这一步只锁正式传感器，不提正式特征、不训练、不生成 split。后续 Aalto 正式特征必须从 raw CSV 重新提取。
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}

## 状态

```text
status = {contract["status"]}
main_status = {contract["main_status"]}
issues = {issues}
fatal_issues = {fatal_issues}
```

## 这一步做什么

基于 `08A3R` 的 train/val-only 传感器重选结果，锁定 Aalto 正式传感器合同。

## 关键结果

```text
main_sensors = {formal_sensors}
strict_core_sensors = {strict_core}
all_candidate_accelerometers = {all_candidates}
n_test_rows_used = 0
feature_extraction_done = False
final_feature_set_created = False
training_for_paper_result_done = False
```

## 防污染声明

- 前面 `acc1-acc4` 可用性-only lock 已被本合同覆盖。
- 前面 `sensor_candidate_score=1.0` 表已废弃，不能作为贡献或选择依据。
- `sensor_selection_trainval_only` 下的特征只是传感器筛选 audit features，不是论文正式特征。
- Aalto 后续正式 feature extraction 只能读取 `main_sensor_contract.json` 或 `aalto_formal_sensor_contract_lock.json`。
"""
    ledger_path = ledger_dir / "42_V5_08A4R_Aalto_formal_sensor_contract_lock.md"
    ledger_path.write_text(ledger, encoding="utf-8")

    print(f"status={contract['status']}")
    print(f"main_status={contract['main_status']}")
    print(f"main_sensors={formal_sensors}")
    print(f"strict_core_sensors={strict_core}")
    print(f"all_candidate_accelerometers={all_candidates}")
    print("previous_eligibility_only_lock_superseded=True")
    print("previous_sensor_candidate_score_deprecated=True")
    print(f"n_unexpected_data_files_before_formal_feature_extraction={len(unexpected)}")
    print("feature_extraction_done=False")
    print("final_feature_set_created=False")
    print("training_for_paper_result_done=False")
    print("n_test_rows_used=0")
    print(f"formal_contract_path={norm(formal_contract_path)}")
    print(f"formal_lock_path={norm(formal_lock_path)}")
    print(f"compatibility_lock_path={norm(compatibility_lock_path)}")
    print(f"output_dir={norm(out_dir)}")
    print(f"ledger_file={norm(ledger_path)}")

    if contract["status"] == "FAIL":
        sys.exit(1)


if __name__ == "__main__":
    main()
