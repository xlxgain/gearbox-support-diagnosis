#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import csv
import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path


PROJECT = "kcte_rra_v5"
DATASET = "MCC5"
STEP = "V5-00L_main_sensor_contract_and_branch_cleanup"

MAIN_SENSOR_GROUP = "gearbox_xyz"
MAIN_SENSORS_CANONICAL = [
    "gearbox_vibration_x",
    "gearbox_vibration_y",
    "gearbox_vibration_z",
]

BRANCH_OUTPUT_DIRS = [
    ("00_data_contract", "experiments", "exp_004_sensor_branch_registry"),
    ("00_data_contract", "experiments", "exp_005_f75_f50_branch_time_wpt_features"),
    ("00_data_contract", "experiments", "exp_006_branch_feature_set_processing"),
    ("00_data_contract", "experiments", "exp_007_branch_feature_set_trainval_benchmark"),
    ("00_data_contract", "experiments", "exp_008_branch_candidate_registry"),
    ("00_data_contract", "experiments", "exp_009_candidate_freeze_contract"),
    ("01_protocol_ladder", "experiments", "exp_010_protocol_ladder_candidate_probe"),
    ("03_coverage_aware_control", "experiments", "exp_011_trainpool_only_coverage_splits"),
    ("03_coverage_aware_control", "experiments", "exp_012_coverage_aware_candidate_probe_v2"),
]

OLD_MAIN_RESULT_DIRS_TO_ARCHIVE = [
    "V5_00F_sensor_channel_audit",
    "V5_00F_formal_sensor_selection",
    "V5_00F2_sensor_selection_lock",
]

EXPERIMENT_CODE_CANDIDATES = [
    ("src/kcte_rra_v5/00_data_contract/v5_00F3_sensor_branch_registry.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00G_EXP_f75_f50_branch_time_wpt_features.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00H_EXP_branch_feature_set_processing.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00H_EXP_branch_feature_set_processing_v4compatible.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00I_EXP_branch_feature_set_trainval_benchmark.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00J_EXP_branch_candidate_registry.py", "00_data_contract"),
    ("src/kcte_rra_v5/00_data_contract/v5_00K_EXP_candidate_freeze_contract.py", "00_data_contract"),
    ("src/kcte_rra_v5/01_protocol_ladder/v5_01A_EXP_protocol_ladder_candidate_probe.py", "01_protocol_ladder"),
    ("src/kcte_rra_v5/03_coverage_aware_control/v5_02A_EXP_trainpool_only_coverage_splits.py", "03_coverage_aware_control"),
    ("src/kcte_rra_v5/03_coverage_aware_control/v5_02B_EXP_coverage_aware_candidate_probe.py", "03_coverage_aware_control"),
    ("src/kcte_rra_v5/03_coverage_aware_control/v5_02B_EXP_coverage_aware_candidate_probe_v2.py", "03_coverage_aware_control"),
]


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def norm(path):
    return str(Path(path)).replace("/", os.sep)


def sha256_file(path, max_size=512 * 1024 * 1024):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    if path.stat().st_size > max_size:
        return "skipped_large"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        if fieldnames:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)


def output_hash_rows(files):
    rows = []
    for p in files:
        p = Path(p)
        rows.append({
            "path": norm(p),
            "exists": p.exists(),
            "size_bytes": p.stat().st_size if p.exists() else "",
            "sha256": sha256_file(p),
        })
    return rows


def read_lock(root):
    lock_path = (
        root / "data" / PROJECT / DATASET / "05_feature_sets"
        / "sensor_selection_trainval_only" / "sensor_selection_trainval_only_lock.json"
    )
    if not lock_path.exists():
        raise SystemExit(f"train/val-only sensor lock not found: {norm(lock_path)}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    return lock_path, lock


def canonicalize_sensors(sensors):
    s = set(sensors)
    if s == set(MAIN_SENSORS_CANONICAL):
        return MAIN_SENSORS_CANONICAL
    return list(sensors)


def archive_old_main_results(root, apply):
    main_results = root / "outputs" / PROJECT / DATASET / "00_data_contract" / "main" / "results"
    archive_root = (
        root / "outputs" / PROJECT / DATASET / "00_data_contract"
        / "experiments" / "_archived_nonmain_sensor_selection_results"
    )
    archive_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in OLD_MAIN_RESULT_DIRS_TO_ARCHIVE:
        src = main_results / name
        dst = archive_root / name
        row = {
            "name": name,
            "source": norm(src),
            "destination": norm(dst),
            "source_exists": src.exists(),
            "destination_exists_before": dst.exists(),
            "action": "skip_missing",
            "applied": False,
        }

        if src.exists():
            if dst.exists():
                row["action"] = "skip_destination_exists"
            else:
                row["action"] = "move_to_experiments_archive"
                if apply:
                    shutil.move(str(src), str(dst))
                    row["applied"] = True
        rows.append(row)

    return rows


def copy_experiment_code(root, apply):
    exp_code_root = root / "src" / PROJECT / "experiments" / "sensor_branch_comparison"
    rows = []
    if apply:
        exp_code_root.mkdir(parents=True, exist_ok=True)

    for rel, module_name in EXPERIMENT_CODE_CANDIDATES:
        src = root / rel
        dst = exp_code_root / module_name / Path(rel).name
        row = {
            "source": norm(src),
            "destination": norm(dst),
            "source_exists": src.exists(),
            "destination_exists_before": dst.exists(),
            "action": "skip_missing",
            "applied": False,
            "sha256": sha256_file(src) if src.exists() else "",
        }

        if src.exists():
            row["action"] = "copy_to_experiment_code_folder"
            if apply:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                row["applied"] = True

        rows.append(row)

    if apply:
        readme = exp_code_root / "README.md"
        readme.write_text(
            "# Sensor branch comparison experiment code\n\n"
            "## 1. 在做什么\n\n"
            "这里保存 F50/F75、两传感器/三传感器、C36/C54 等支线对比代码。"
            "这些代码不属于当前主线正式流程，后续只用于支线审计和论文补充实验。\n\n"
            "## 2. 输入\n\n"
            "```text\n"
            "输入地址：各脚本内部读取 outputs/kcte_rra_v5/MCC5/*/experiments 与 data/kcte_rra_v5/MCC5/*\n"
            "```\n\n"
            "## 3. 输出\n\n"
            "```text\n"
            "输出地址：outputs/kcte_rra_v5/MCC5/*/experiments/*\n"
            "```\n\n"
            "## 4. 输出结果\n\n"
            "```text\n"
            "这些结果均为 EXPERIMENT_ONLY_NOT_MAIN，不进入主结果区。\n"
            "```\n",
            encoding="utf-8",
        )

    return rows, exp_code_root


def register_branch_outputs(root):
    rows = []
    for module, kind, exp_name in BRANCH_OUTPUT_DIRS:
        p = root / "outputs" / PROJECT / DATASET / module / kind / exp_name
        rows.append({
            "module": module,
            "kind": kind,
            "experiment_name": exp_name,
            "path": norm(p),
            "exists": p.exists(),
            "main_status": "EXPERIMENT_ONLY_NOT_MAIN",
        })
    return rows


def write_main_sensor_contract(root, lock_path, lock, apply):
    data_dir = root / "data" / PROJECT / DATASET / "05_feature_sets"
    out_dir = (
        root / "outputs" / PROJECT / DATASET / "00_data_contract"
        / "main" / "results" / "V5_00L_main_sensor_contract"
    )

    formal_top3 = canonicalize_sensors(lock.get("formal_top3_sensors", MAIN_SENSORS_CANONICAL))
    strict_core = lock.get("strict_core_sensors", [])

    if set(formal_top3) != set(MAIN_SENSORS_CANONICAL):
        status = "REVIEW_REQUIRED"
        issues = [f"formal_top3_not_gearbox_xyz_{formal_top3}"]
    else:
        status = "PASS"
        issues = []

    contract = {
        "status": status,
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "main_sensor_group": MAIN_SENSOR_GROUP,
        "main_sensors": MAIN_SENSORS_CANONICAL,
        "source_trainval_sensor_lock": norm(lock_path),
        "source_trainval_sensor_lock_sha256": sha256_file(lock_path),
        "strict_core_sensors_recorded_as_branch": strict_core,
        "formal_top3_sensors_from_lock": formal_top3,
        "decision": "Use gearbox_xyz as the next mainline sensor group; keep F50/F75 comparison results in experiments only.",
        "reason": [
            "train/val-only sensor selection supports gearbox-end top-3 sensors",
            "gearbox_z is treated as a low-contribution or complementary sensor, not as leakage/pollution",
            "F50 strict-core branch remains experiment-only and is not promoted",
            "mainline should not spend more effort on sensor deletion before core paper modules"
        ],
        "forbidden_for_main": [
            "F50/C36 comparison results as main input unless later explicitly promoted",
            "branch benchmark outputs under experiments as main result tables",
            "old V3/V4 feature tables",
            "test-driven sensor or feature selection"
        ],
        "allowed_next_main_steps": [
            "extract main F75 gearbox_xyz raw-locked time-WPT features",
            "build V4-compatible C75/C63/C54/C39 main feature sets",
            "continue protocol / coverage / failure anatomy modules using main contract"
        ],
        "issues": issues,
    }

    if apply:
        data_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        contract_path = data_dir / "main_sensor_contract.json"
        write_json(contract_path, contract)

        out_contract = out_dir / "01_main_sensor_contract.json"
        write_json(out_contract, contract)

        readme = out_dir / "README.md"
        ledger = out_dir / "v5_00L_main_sensor_contract_ledger.md"
        text = f"""# V5-00L main sensor contract

## 1. 在做什么

从 train/val-only 传感器筛选结果出发，锁定下一阶段主线传感器为 gearbox_xyz。F50/F75 对比结果全部保留在 experiments，不进入主结果。

## 2. 输入

```text
输入地址：
{norm(lock_path)}
```

## 3. 输出

```text
输出地址：
{norm(contract_path)}
{norm(out_dir)}
```

## 4. 输出结果

```text
status = {status}
main_sensor_group = {MAIN_SENSOR_GROUP}
main_sensors = {MAIN_SENSORS_CANONICAL}
strict_core_sensors_recorded_as_branch = {strict_core}
```
"""
        readme.write_text(text, encoding="utf-8")
        ledger.write_text(text, encoding="utf-8")
        return contract, out_dir, [contract_path, out_contract, readme, ledger]

    return contract, out_dir, []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--overwrite_log", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()

    lock_path, lock = read_lock(root)

    output_dir = (
        root / "outputs" / PROJECT / DATASET / "00_data_contract"
        / "experiments" / "exp_013_main_sensor_contract_and_branch_cleanup"
    )
    if output_dir.exists() and not args.overwrite_log:
        raise SystemExit(f"Output exists. Use --overwrite_log: {norm(output_dir)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    archive_rows = archive_old_main_results(root, apply=args.apply)
    code_rows, exp_code_root = copy_experiment_code(root, apply=args.apply)
    branch_rows = register_branch_outputs(root)
    contract, main_contract_out_dir, contract_files = write_main_sensor_contract(root, lock_path, lock, apply=args.apply)

    archive_csv = output_dir / "01_archived_old_main_sensor_results.csv"
    code_csv = output_dir / "02_experiment_code_copy_log.csv"
    branch_csv = output_dir / "03_branch_experiment_output_registry.csv"
    contract_preview_json = output_dir / "04_main_sensor_contract_preview.json"
    action_json = output_dir / "05_cleanup_action_summary.json"

    write_csv(archive_csv, archive_rows)
    write_csv(code_csv, code_rows)
    write_csv(branch_csv, branch_rows)
    write_json(contract_preview_json, contract)

    summary = {
        "status": contract["status"],
        "created_at": now_str(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "root": norm(root),
        "apply": bool(args.apply),
        "source_trainval_sensor_lock": norm(lock_path),
        "main_sensor_group": MAIN_SENSOR_GROUP,
        "main_sensors": MAIN_SENSORS_CANONICAL,
        "strict_core_sensors_recorded_as_branch": contract.get("strict_core_sensors_recorded_as_branch", []),
        "n_old_main_result_dirs_archived_or_checked": len(archive_rows),
        "n_old_main_result_dirs_moved": sum(1 for r in archive_rows if r["applied"]),
        "n_experiment_code_candidates": len(code_rows),
        "n_experiment_code_copied": sum(1 for r in code_rows if r["applied"]),
        "n_branch_experiment_outputs_registered": len(branch_rows),
        "experiment_code_root": norm(exp_code_root),
        "main_contract_output_dir": norm(main_contract_out_dir),
        "main_status": "GEARBOX_XYZ_MAIN_SENSOR_CONTRACT_READY" if contract["status"] == "PASS" else "REVIEW_REQUIRED",
        "issues": contract["issues"],
    }
    write_json(action_json, summary)

    manifest = output_dir / "run_manifest.json"
    readme = output_dir / "README.md"
    ledger = output_dir / "v5_00L_main_sensor_contract_and_branch_cleanup_ledger.md"

    write_json(manifest, summary)

    text = f"""# V5-00L main sensor contract and branch cleanup

## 1. 在做什么

将 F50/F75、两传感器/三传感器等对比结果登记为实验支线；把旧的非正式传感器 main 结果移到 experiments 归档；复制支线代码到 experiments 代码文件夹；并建立 gearbox_xyz 主线传感器合同。

## 2. 输入

```text
输入地址：
{norm(lock_path)}
```

## 3. 输出

```text
输出地址：
{norm(output_dir)}
{norm(main_contract_out_dir)}
{norm(exp_code_root)}
```

## 4. 输出结果

```text
status = {summary["status"]}
apply = {summary["apply"]}
main_sensor_group = {summary["main_sensor_group"]}
main_sensors = {summary["main_sensors"]}
n_old_main_result_dirs_moved = {summary["n_old_main_result_dirs_moved"]}
n_experiment_code_copied = {summary["n_experiment_code_copied"]}
main_status = {summary["main_status"]}
```
"""
    readme.write_text(text, encoding="utf-8")
    ledger.write_text(text, encoding="utf-8")

    output_files = [archive_csv, code_csv, branch_csv, contract_preview_json, action_json, manifest, readme, ledger] + contract_files
    hash_csv = output_dir / "06_output_hashes.csv"
    write_csv(hash_csv, output_hash_rows(output_files))

    print(f"status = {summary['status']}")
    print(f"project = {PROJECT}")
    print(f"step = {STEP}")
    print(f"dataset = {DATASET}")
    print(f"apply = {args.apply}")
    print(f"main_sensor_group = {MAIN_SENSOR_GROUP}")
    print(f"main_sensors = {MAIN_SENSORS_CANONICAL}")
    print(f"strict_core_sensors_recorded_as_branch = {summary['strict_core_sensors_recorded_as_branch']}")
    print(f"n_old_main_result_dirs_moved = {summary['n_old_main_result_dirs_moved']}")
    print(f"n_experiment_code_copied = {summary['n_experiment_code_copied']}")
    print(f"n_branch_experiment_outputs_registered = {summary['n_branch_experiment_outputs_registered']}")
    print(f"experiment_code_root = {norm(exp_code_root)}")
    print(f"main_contract_output_dir = {norm(main_contract_out_dir)}")
    print(f"main_status = {summary['main_status']}")
    print(f"issues = {summary['issues']}")
    print(f"archive_csv = {norm(archive_csv)}")
    print(f"code_csv = {norm(code_csv)}")
    print(f"branch_registry_csv = {norm(branch_csv)}")
    print(f"contract_preview = {norm(contract_preview_json)}")
    print(f"output_dir = {norm(output_dir)}")
    print(f"manifest = {norm(manifest)}")
    print(f"ledger = {norm(ledger)}")
    print(f"output_hashes = {norm(hash_csv)}")


if __name__ == "__main__":
    main()
