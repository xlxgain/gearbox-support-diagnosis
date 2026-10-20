#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06F_deep_R20_full_then_downstream_v4.py

Run the R20 deep upgrade correctly:
1) Run patched 06A in FULL mode, not smoke.
2) Verify actual 06A output by content: 20 repeats / 120 metric rows.
3) Run patched 06B/06C/06D/06E from the verified R20 06A output.

Why this exists
---------------
The earlier runner called patched 06A without --mode full, so the original 06A
defaulted to smoke mode and produced only R1/E1. This script forces full mode
and validates output contents before downstream steps.

It does NOT modify original scripts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd


BASE_RESULTS_REL = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results")
PATCH_DIR_REL = Path("src/kcte_rra_v7/MCC5/06_robustness_external_support/_r20_patched")
RUNNER_OUT_NAME = "V7_06F_deep_R20_full_then_downstream_v4"

OUT_NAMES = {
    "06B": "V7_06B_R20_mcc5_deep_bsm_anatomy_pack",
    "06C": "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit",
    "06D": "V7_06D_R20_mcc5_deep_writing_lock_pack",
    "06E": "V7_06E_R20_mcc5_deep_handoff_pack",
}

REQ_06A_FILES = [
    "04_file_meta_used.csv",
    "05_selected_files_by_protocol_seed.csv",
    "06_bsm_by_protocol_seed.csv",
    "08_filelevel_metrics_by_run.csv",
    "10_file_predictions_by_run.csv",
    "13_deep_bsm_reliability_summary.csv",
    "16_deep_claim_gate.csv",
]


def jdefault(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_csv(path: Path) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    return pd.DataFrame()


def run_cmd(cmd: List[str], cwd: Path, log_path: Path) -> Tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    captured: List[str] = []
    with log_path.open("w", encoding="utf-8", errors="ignore") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n")
        log.write("CWD: " + str(cwd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            captured.append(line)
            log.write(line)
        proc.wait()
        log.write(f"\nRETURN_CODE={proc.returncode}\n")
        return int(proc.returncode), "".join(captured)


def find_script(patch_dir: Path, key: str) -> Path:
    cand = sorted(patch_dir.glob(f"*{key}*.py"))
    if not cand:
        raise FileNotFoundError(f"Cannot find patched {key} script under {patch_dir}. Run the R20 prepare step first.")
    return cand[0]


def inspect_06a_dir(p: Path) -> Dict[str, Any]:
    missing = [f for f in REQ_06A_FILES if not (p / f).exists()]
    row: Dict[str, Any] = {
        "dir": str(p),
        "name": p.name,
        "has_required_files": len(missing) == 0,
        "missing": missing,
        "n_rows": None,
        "n_arch": None,
        "n_protocols": None,
        "n_repeats": None,
        "min_repeat": None,
        "max_repeat": None,
        "epochs_values": "",
        "max_windows_per_file_values": "",
        "status_pass_rows": None,
        "mtime": p.stat().st_mtime if p.exists() else 0,
    }
    metrics = p / "08_filelevel_metrics_by_run.csv"
    if metrics.exists():
        df = read_csv(metrics)
        row["n_rows"] = int(len(df))
        if "architecture" in df.columns:
            row["n_arch"] = int(df["architecture"].astype(str).nunique())
        if "protocol" in df.columns:
            row["n_protocols"] = int(df["protocol"].astype(str).nunique())
        if "repeat_id" in df.columns:
            rep = pd.to_numeric(df["repeat_id"], errors="coerce").dropna()
            row["n_repeats"] = int(rep.nunique()) if len(rep) else 0
            row["min_repeat"] = int(rep.min()) if len(rep) else None
            row["max_repeat"] = int(rep.max()) if len(rep) else None
        if "epochs" in df.columns:
            vals = sorted(set(pd.to_numeric(df["epochs"], errors="coerce").dropna().astype(int).tolist()))
            row["epochs_values"] = ",".join(map(str, vals))
        if "max_windows_per_file" in df.columns:
            vals = sorted(set(pd.to_numeric(df["max_windows_per_file"], errors="coerce").dropna().astype(int).tolist()))
            row["max_windows_per_file_values"] = ",".join(map(str, vals))
        if "status" in df.columns:
            row["status_pass_rows"] = int((df["status"].astype(str) == "PASS").sum())
    return row


def detect_r20_06a(base_results: Path) -> Tuple[Path, List[Dict[str, Any]]]:
    candidates: List[Dict[str, Any]] = []
    for p in base_results.iterdir():
        if not p.is_dir():
            continue
        info = inspect_06a_dir(p)
        if info["has_required_files"]:
            candidates.append(info)

    r20 = [
        c for c in candidates
        if int(c.get("n_repeats") or 0) >= 20 or int(c.get("n_rows") or 0) >= 120
    ]
    if not r20:
        raise FileNotFoundError(f"No R20-like 06A output found. candidates={candidates[:30]}")
    r20.sort(key=lambda c: (int(c.get("n_repeats") or 0), int(c.get("n_rows") or 0), float(c.get("mtime") or 0)), reverse=True)
    return Path(r20[0]["dir"]), candidates


def parse_supported_options(help_text: str) -> Dict[str, bool]:
    opts = {}
    for opt in [
        "--mode", "--repeats", "--n_repeats", "--epochs", "--max_windows_per_file",
        "--torch_threads", "--protocols", "--architectures", "--fraction",
        "--overwrite", "--root", "--output_dir", "--out_dir"
    ]:
        opts[opt] = opt in help_text
    return opts


def build_06a_full_args(root: Path, help_text: str, overwrite: bool) -> List[str]:
    opts = parse_supported_options(help_text)
    args: List[str] = []
    if opts["--root"]:
        args += ["--root", str(root)]
    if opts["--mode"]:
        args += ["--mode", "full"]
    else:
        raise RuntimeError("06A script help does not expose --mode; cannot safely force full run.")
    if opts["--repeats"]:
        args += ["--repeats", "20"]
    elif opts["--n_repeats"]:
        args += ["--n_repeats", "20"]
    if opts["--epochs"]:
        args += ["--epochs", "8"]
    if opts["--max_windows_per_file"]:
        args += ["--max_windows_per_file", "0"]
    if opts["--torch_threads"]:
        args += ["--torch_threads", "14"]
    if opts["--protocols"]:
        args += ["--protocols", "random_budget,label_uniform_random,cbi_lucf_v1"]
    if opts["--architectures"]:
        args += ["--architectures", "tiny_cnn,tiny_resnet"]
    if opts["--fraction"]:
        args += ["--fraction", "0.4"]
    if overwrite and opts["--overwrite"]:
        args += ["--overwrite"]
    return args


def run_one(key: str, script: Path, args: List[str], root: Path, log_dir: Path) -> Dict[str, Any]:
    cmd = [sys.executable, str(script)] + args
    rc, _ = run_cmd(cmd, cwd=root, log_path=log_dir / f"{key}.log")
    return {
        "key": key,
        "script": str(script),
        "status": "PASS" if rc == 0 else "FAIL",
        "return_code": rc,
        "command": " ".join(cmd),
        "log": str(log_dir / f"{key}.log"),
    }


def finish(status: str, runner_out: Path, run_rows: List[Dict[str, Any]], sources: Dict[str, str], candidates: List[Dict[str, Any]], started: datetime) -> int:
    ended = datetime.now()
    manifest = {
        "status": status,
        "step": "V7_06F_deep_R20_full_then_downstream_v4",
        "created_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": ended.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": (ended - started).total_seconds(),
        "out_dir": str(runner_out),
        "sources": sources,
        "candidate_06a_outputs": candidates,
        "run_rows": run_rows,
        "next_if_pass": "Inspect R20 06D/06E outputs; then refresh 99A/99D/99F with M6 source pointed to R20.",
    }
    write_json(runner_out / "V7_06F_deep_R20_full_then_downstream_v4_manifest.json", manifest)

    print(f"status={status}")
    print("step=V7_06F_deep_R20_full_then_downstream_v4")
    print(f"out_dir={runner_out}")
    print(f"manifest={runner_out / 'V7_06F_deep_R20_full_then_downstream_v4_manifest.json'}")
    if candidates:
        print("candidate_06a_outputs:")
        for c in sorted(candidates, key=lambda x: (x.get("n_rows") or 0, x.get("mtime") or 0), reverse=True)[:12]:
            print(f"  rows={c.get('n_rows')} repeats={c.get('n_repeats')} epochs={c.get('epochs_values')} maxwin={c.get('max_windows_per_file_values')} dir={c.get('dir')}")
    for r in run_rows:
        print(f"{r['key']}: {r['status']} rc={r['return_code']} log={r['log']}")
    return 0 if status == "PASS" else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip_06a_if_r20_exists", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    base_results = root / BASE_RESULTS_REL
    patch_dir = root / PATCH_DIR_REL
    runner_out = base_results / RUNNER_OUT_NAME
    log_dir = runner_out / "logs"
    runner_out.mkdir(parents=True, exist_ok=True)

    started = datetime.now()
    run_rows: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []
    sources: Dict[str, str] = {}

    scripts = {k: find_script(patch_dir, k) for k in ["06A", "06B", "06C", "06D", "06E"]}

    # Check whether R20 already exists.
    r20_exists = False
    try:
        source_06a, candidates = detect_r20_06a(base_results)
        r20_exists = True
        print(f"existing_R20_06A_detected={source_06a}")
    except Exception:
        source_06a = None  # type: ignore

    if not r20_exists or not args.skip_06a_if_r20_exists:
        # Capture 06A help, then force full mode.
        help_rc, help_text = run_cmd([sys.executable, str(scripts["06A"]), "--help"], cwd=root, log_path=log_dir / "06A_help.log")
        if help_rc != 0:
            return finish("FAIL_06A_HELP", runner_out, run_rows, sources, candidates, started)

        try:
            full_args = build_06a_full_args(root, help_text, overwrite=args.overwrite)
        except Exception as exc:
            sources["06a_arg_error"] = f"{type(exc).__name__}: {exc}"
            return finish("FAIL_06A_ARG_BUILD", runner_out, run_rows, sources, candidates, started)

        print("running_06A_full_command=" + " ".join([sys.executable, str(scripts["06A"])] + full_args))
        r = run_one("06A_FULL", scripts["06A"], full_args, root, log_dir)
        run_rows.append(r)
        if r["status"] != "PASS":
            return finish("FAIL_06A_FULL", runner_out, run_rows, sources, candidates, started)

        # Re-detect R20 by content after full run.
        try:
            source_06a, candidates = detect_r20_06a(base_results)
        except Exception as exc:
            sources["06a_detection_error_after_full"] = f"{type(exc).__name__}: {exc}"
            return finish("FAIL_NO_R20_06A_AFTER_FULL", runner_out, run_rows, sources, candidates, started)

    assert source_06a is not None
    out_06b = base_results / OUT_NAMES["06B"]
    out_06c = base_results / OUT_NAMES["06C"]
    out_06d = base_results / OUT_NAMES["06D"]
    out_06e = base_results / OUT_NAMES["06E"]
    ow = ["--overwrite"] if args.overwrite else []

    sources.update({
        "source_06a": str(source_06a),
        "out_06b": str(out_06b),
        "out_06c": str(out_06c),
        "out_06d": str(out_06d),
        "out_06e": str(out_06e),
    })

    print(f"verified_R20_source_06a={source_06a}")

    r = run_one("06B", scripts["06B"], ["--root", str(root), "--source_dir", str(source_06a), "--output_dir", str(out_06b)] + ow, root, log_dir)
    run_rows.append(r)
    if r["status"] != "PASS":
        return finish("FAIL_06B", runner_out, run_rows, sources, candidates, started)

    r = run_one("06C", scripts["06C"], ["--root", str(root), "--source_dir", str(source_06a), "--out_dir", str(out_06c)] + ow, root, log_dir)
    run_rows.append(r)
    if r["status"] != "PASS":
        return finish("FAIL_06C", runner_out, run_rows, sources, candidates, started)

    r = run_one(
        "06D",
        scripts["06D"],
        ["--root", str(root), "--source_06a", str(source_06a), "--source_06b", str(out_06b), "--source_06c", str(out_06c), "--out_dir", str(out_06d)] + ow,
        root,
        log_dir,
    )
    run_rows.append(r)
    if r["status"] != "PASS":
        return finish("FAIL_06D", runner_out, run_rows, sources, candidates, started)

    r = run_one(
        "06E",
        scripts["06E"],
        ["--root", str(root), "--source_06a", str(source_06a), "--source_06b", str(out_06b), "--source_06c", str(out_06c), "--source_06d", str(out_06d), "--out_dir", str(out_06e)] + ow,
        root,
        log_dir,
    )
    run_rows.append(r)
    if r["status"] != "PASS":
        return finish("FAIL_06E", runner_out, run_rows, sources, candidates, started)

    return finish("PASS", runner_out, run_rows, sources, candidates, started)


if __name__ == "__main__":
    raise SystemExit(main())
