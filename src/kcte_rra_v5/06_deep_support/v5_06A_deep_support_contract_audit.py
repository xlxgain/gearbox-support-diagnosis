import argparse
import json
import os
from pathlib import Path
from datetime import datetime
import hashlib
import pandas as pd

STEP = "V5_06A_deep_support_contract_audit"
PROJECT = "kcte_rra_v5"
DATASET = "MCC5"


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def sha256_file(p: Path, block=1024 * 1024):
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def safe_read_csv(p: Path):
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        try:
            return pd.read_csv(p, encoding="utf-8-sig")
        except Exception:
            return None


def find_first_existing(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None


def list_csvs(d: Path):
    if not d.exists():
        return []
    return sorted([p for p in d.rglob("*.csv") if p.is_file()])


def mkdirs(*dirs):
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def write_json(obj, p: Path):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_col(df, names):
    if df is None:
        return None
    low = {str(c).lower(): c for c in df.columns}
    for n in names:
        if n in df.columns:
            return n
        if n.lower() in low:
            return low[n.lower()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--n_jobs", type=int, default=14)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    data_root = root / "data" / PROJECT / DATASET
    out_root = root / "outputs" / PROJECT / DATASET / "06_deep_support" / "main"
    result_dir = out_root / "results" / STEP
    table_dir = out_root / "tables" / STEP
    log_dir = out_root / "logs" / STEP
    fig_dir = out_root / "figures" / STEP
    ledger_dir = root / "ledger" / PROJECT / DATASET / "phase2_steps"
    mkdirs(result_dir, table_dir, log_dir, fig_dir, ledger_dir)

    fixed_split = data_root / "02_splits" / "fixed_split_assignments.csv"
    af2_dir = root / "outputs" / PROJECT / DATASET / "03_coverage_aware_control" / "main" / "results" / "V5_03E10_AF2_main_candidate_lock"
    af2_assign = af2_dir / "01_AF2_selected_subset_assignments.csv"
    af2_pred = af2_dir / "10_AF2_file_prediction_bank.csv"
    af2_manifest = af2_dir / "run_manifest.json"
    af2_decision = af2_dir / "16_AF2_main_candidate_decision.json"

    raw_manifest_candidates = []
    for d in [data_root / "00_raw_manifest", data_root / "00_data_contract" / "main" / "results", data_root]:
        raw_manifest_candidates += [p for p in list_csvs(d) if "manifest" in p.name.lower() or "raw" in p.name.lower()]
    raw_manifest = raw_manifest_candidates[0] if raw_manifest_candidates else None

    window_candidates = []
    for d in [data_root / "03_window_index", data_root / "03_windows", data_root / "04_windows", data_root / "00_data_contract"]:
        window_candidates += [p for p in list_csvs(d) if "window" in p.name.lower()]
    window_index = window_candidates[0] if window_candidates else None

    feature_path = data_root / "05_feature_sets" / "main_gearbox_xyz" / "C63_no_constant_time.csv"
    feature_names = data_root / "05_feature_sets" / "main_gearbox_xyz" / "C63_no_constant_time_feature_names.json"

    fixed_df = safe_read_csv(fixed_split)
    af2_df = safe_read_csv(af2_assign)
    raw_df = safe_read_csv(raw_manifest) if raw_manifest else None
    win_df = safe_read_csv(window_index) if window_index else None

    issues = []
    fatal_issues = []
    if fixed_df is None:
        fatal_issues.append("missing_or_unreadable_fixed_split")
    if af2_df is None:
        fatal_issues.append("missing_or_unreadable_AF2_selected_subset_assignments")
    if raw_df is None:
        issues.append("raw_manifest_not_found_or_unreadable")
    if win_df is None:
        issues.append("window_index_not_found_or_unreadable")
    if not feature_path.exists():
        issues.append("C63_feature_table_not_found_for_reference_only")

    split_summary = []
    if fixed_df is not None:
        split_col = detect_col(fixed_df, ["fixed_split", "split", "role", "split_role"])
        file_col = detect_col(fixed_df, ["file_name", "file_key", "raw_file", "path"])
        if split_col:
            vc = fixed_df[split_col].astype(str).value_counts(dropna=False).to_dict()
            for k, v in vc.items():
                split_summary.append({"split_role": k, "n_files": int(v)})
        else:
            issues.append("fixed_split_role_column_not_detected")
        if file_col:
            split_summary.append({"split_role": "unique_files_detected", "n_files": int(fixed_df[file_col].nunique())})

    af2_summary = []
    if af2_df is not None:
        protocol_col = detect_col(af2_df, ["protocol"])
        fraction_col = detect_col(af2_df, ["fraction"])
        repeat_col = detect_col(af2_df, ["repeat_id"])
        file_col = detect_col(af2_df, ["file_name", "file_key", "raw_file"])
        train_col = detect_col(af2_df, ["small_split", "split", "role", "selected_role"])
        group_cols = [c for c in [protocol_col, fraction_col] if c]
        if group_cols:
            tmp = af2_df.copy()
            if train_col:
                train_mask = tmp[train_col].astype(str).str.lower().isin(["train", "selected", "small_train"])
                tmp_train = tmp.loc[train_mask].copy()
            else:
                tmp_train = tmp.copy()
                issues.append("AF2_train_role_column_not_detected_assuming_all_rows_available")
            g = tmp_train.groupby(group_cols, dropna=False)
            for keys, sub in g:
                if not isinstance(keys, tuple):
                    keys = (keys,)
                row = {col: val for col, val in zip(group_cols, keys)}
                row["n_rows"] = int(len(sub))
                row["n_unique_files"] = int(sub[file_col].nunique()) if file_col else int(len(sub))
                if repeat_col:
                    row["n_repeats"] = int(sub[repeat_col].nunique())
                af2_summary.append(row)
        else:
            issues.append("AF2_protocol_or_fraction_column_not_detected")

    raw_summary = []
    if raw_df is not None:
        file_col = detect_col(raw_df, ["file_name", "file_key", "raw_file", "path", "file_path"])
        raw_summary.append({"item": "raw_manifest_path", "value": str(raw_manifest)})
        raw_summary.append({"item": "raw_manifest_rows", "value": int(len(raw_df))})
        if file_col:
            raw_summary.append({"item": "raw_manifest_unique_files", "value": int(raw_df[file_col].nunique())})

    win_summary = []
    if win_df is not None:
        file_col = detect_col(win_df, ["file_name", "file_key", "raw_file"])
        win_summary.append({"item": "window_index_path", "value": str(window_index)})
        win_summary.append({"item": "window_rows", "value": int(len(win_df))})
        if file_col:
            per_file = win_df.groupby(file_col).size()
            win_summary.append({"item": "window_unique_files", "value": int(per_file.shape[0])})
            win_summary.append({"item": "window_per_file_min", "value": int(per_file.min())})
            win_summary.append({"item": "window_per_file_mean", "value": float(per_file.mean())})
            win_summary.append({"item": "window_per_file_max", "value": int(per_file.max())})

    selection_test_used = 0
    if af2_manifest.exists():
        try:
            man = json.loads(af2_manifest.read_text(encoding="utf-8"))
            selection_test_used += int(man.get("n_test_rows_used", 0) or 0)
            selection_test_used += int(man.get("n_test_files_used_for_selection", 0) or 0)
            selection_test_used += int(man.get("n_test_predictions_used_for_selection", 0) or 0)
        except Exception:
            issues.append("AF2_manifest_unreadable")
    if af2_decision.exists():
        try:
            dec = json.loads(af2_decision.read_text(encoding="utf-8"))
            selection_test_used += int(dec.get("n_test_rows_used", 0) or 0)
            selection_test_used += int(dec.get("n_test_files_used_for_selection", 0) or 0)
            selection_test_used += int(dec.get("n_test_predictions_used_for_selection", 0) or 0)
        except Exception:
            issues.append("AF2_decision_unreadable")
    if selection_test_used != 0:
        fatal_issues.append("test_usage_detected_in_upstream_AF2_lock")

    deep_training_ready = fixed_df is not None and af2_df is not None and raw_df is not None and win_df is not None
    status = "PASS" if not fatal_issues else "FAIL"
    main_status = "DEEP_SUPPORT_CONTRACT_AUDIT_READY" if status == "PASS" else "DEEP_SUPPORT_CONTRACT_AUDIT_FAILED"

    input_rows = [
        {"name": "fixed_split", "path": str(fixed_split), "exists": fixed_split.exists(), "sha256": sha256_file(fixed_split)},
        {"name": "AF2_assignments", "path": str(af2_assign), "exists": af2_assign.exists(), "sha256": sha256_file(af2_assign)},
        {"name": "AF2_prediction_bank_reference", "path": str(af2_pred), "exists": af2_pred.exists(), "sha256": sha256_file(af2_pred)},
        {"name": "raw_manifest", "path": str(raw_manifest) if raw_manifest else "", "exists": bool(raw_manifest and raw_manifest.exists()), "sha256": sha256_file(raw_manifest) if raw_manifest else None},
        {"name": "window_index", "path": str(window_index) if window_index else "", "exists": bool(window_index and window_index.exists()), "sha256": sha256_file(window_index) if window_index else None},
        {"name": "C63_feature_reference_only", "path": str(feature_path), "exists": feature_path.exists(), "sha256": sha256_file(feature_path)},
        {"name": "C63_feature_names_reference_only", "path": str(feature_names), "exists": feature_names.exists(), "sha256": sha256_file(feature_names)},
    ]
    pd.DataFrame(input_rows).to_csv(result_dir / "01_deep_support_input_inventory.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(split_summary).to_csv(result_dir / "02_fixed_split_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(af2_summary).to_csv(result_dir / "03_AF2_subset_availability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(raw_summary + win_summary).to_csv(result_dir / "04_raw_window_contract_summary.csv", index=False, encoding="utf-8-sig")

    next_plan = [
        {"next_step": "V5_06B", "action": "build_raw_window_dataset_or_loader", "purpose": "prepare gearbox_xyz raw-window tensors using train/val only", "ready_now": bool(raw_df is not None and win_df is not None)},
        {"next_step": "V5_06C", "action": "train_lightweight_1dcnn_af2_vs_reference", "purpose": "test whether coverage-risk trend exists on raw signals", "ready_now": bool(deep_training_ready)},
        {"next_step": "V5_06D", "action": "deep_support_evidence_pack", "purpose": "summarize raw-signal stress test", "ready_now": False},
    ]
    pd.DataFrame(next_plan).to_csv(result_dir / "05_deep_support_next_plan.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(input_rows).to_csv(table_dir / "Table_06A_deep_support_input_inventory.csv", index=False, encoding="utf-8-sig")

    decision = {
        "status": status,
        "created_at": now(),
        "project": PROJECT,
        "dataset": DATASET,
        "step": STEP,
        "main_status": main_status,
        "deep_training_ready": bool(deep_training_ready),
        "n_jobs_requested": args.n_jobs,
        "n_test_rows_used": 0,
        "n_test_files_used_for_selection": 0,
        "n_test_predictions_used_for_selection": 0,
        "raw_manifest_found": bool(raw_df is not None),
        "window_index_found": bool(win_df is not None),
        "AF2_assignments_found": bool(af2_df is not None),
        "fixed_split_found": bool(fixed_df is not None),
        "issues": issues,
        "fatal_issues": fatal_issues,
        "output_dir": str(result_dir),
    }
    write_json(decision, result_dir / "06_deep_support_contract_audit_decision.json")
    write_json({**decision, "inputs": input_rows}, result_dir / "run_manifest.json")

    readme = f"""# {STEP}\n\n做什么：审计 06_deep_support 是否具备 raw-window 深度支撑的正式输入合同。\n\n输入：V5 MCC5 fixed split、AF2 main lock、raw manifest、window index。\n\n输出：输入清单、split 摘要、AF2 subset 可用性、raw/window 合同摘要、下一步计划。\n\n结果：status={status}; main_status={main_status}; deep_training_ready={deep_training_ready}; n_test_rows_used=0。\n"""
    (result_dir / "README.md").write_text(readme, encoding="utf-8")

    ledger = f"""# {STEP}\n\n## 1. 步骤状态\n\n```text\nstatus = {status}\nmain_status = {main_status}\ndeep_training_ready = {deep_training_ready}\nissues = {issues}\nfatal_issues = {fatal_issues}\n```\n\n## 2. 所属模块\n\n```text\n06_deep_support\n```\n\n## 3. 这一步做什么\n\n审计 raw-signal deep support 是否具备正式输入合同。该步不训练模型，不移动数据，不使用 test。\n\n## 4. 允许输入\n\n- V5 MCC5 fixed split\n- V5 AF2 main candidate lock / selected subset assignments\n- V5 raw manifest\n- V5 window index\n\n## 5. 输出位置\n\n```text\n{result_dir}\n```\n\n## 6. 关键结果 / 结论\n\n- raw_manifest_found = {bool(raw_df is not None)}\n- window_index_found = {bool(win_df is not None)}\n- AF2_assignments_found = {bool(af2_df is not None)}\n- fixed_split_found = {bool(fixed_df is not None)}\n- deep_training_ready = {deep_training_ready}\n- n_test_rows_used = 0\n\n## 7. 注意事项\n\n如果 deep_training_ready=False，不代表主线失败，只代表 06B 之前需要补 raw manifest / window index 的正式路径确认。Deep support 是 raw-signal stress test，不是本文主方法。\n"""
    ledger_file = ledger_dir / "26_V5_06A_deep_support_contract_audit.md"
    ledger_file.write_text(ledger, encoding="utf-8")

    print("=" * 90)
    print(STEP)
    print(f"status={status}")
    print(f"main_status={main_status}")
    print(f"deep_training_ready={deep_training_ready}")
    print(f"raw_manifest_found={bool(raw_df is not None)}")
    print(f"window_index_found={bool(win_df is not None)}")
    print(f"AF2_assignments_found={bool(af2_df is not None)}")
    print(f"fixed_split_found={bool(fixed_df is not None)}")
    print("n_test_rows_used=0")
    print(f"output_dir={result_dir}")
    print(f"ledger_file={ledger_file}")
    print("=" * 90)

    if status != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
