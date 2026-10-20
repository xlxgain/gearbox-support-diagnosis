#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06F_deep_R20_upgrade_runner.py

Upgrade the current V7 deep stress module from R10 to R20 by creating patched
R20 copies of the existing V7_06A--06E scripts and optionally executing them.

Conservative rules:
- Original scripts are not edited.
- Patched copies are written under:
  src/kcte_rra_v7/MCC5/06_robustness_external_support/_r20_patched/
- Audit output is written under:
  outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/
    V7_06F_deep_R20_upgrade_runner/
- R20 outputs are not automatically promoted into the canonical 06E path.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SCRIPT_DIR_REL = Path("src/kcte_rra_v7/MCC5/06_robustness_external_support")
AUDIT_OUT_REL = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results/V7_06F_deep_R20_upgrade_runner")

SCRIPT_KEYS = [
    ("06A", ["06A", "rawsignal", "cnn", "stress"]),
    ("06B", ["06B", "deep", "bsm", "anatomy"]),
    ("06C", ["06C", "tail", "floor"]),
    ("06D", ["06D", "deep", "writing", "lock"]),
    ("06E", ["06E", "deep", "handoff"]),
]


def jdefault(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_text(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except Exception:
            continue
    return path.read_text(errors="ignore")


def find_source_script(script_dir: Path, key: str, tokens: List[str]) -> Optional[Path]:
    if not script_dir.exists():
        return None
    candidates = []
    for p in script_dir.rglob("*.py"):
        if "_r20_patched" in str(p).lower():
            continue
        name = p.name.lower()
        if key.lower() in name and all(t.lower() in name for t in tokens if t != key):
            candidates.append(p)
    if not candidates:
        for p in script_dir.rglob("*.py"):
            if "_r20_patched" in str(p).lower():
                continue
            if key.lower() in p.name.lower():
                candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda p: (("fixed" in p.name.lower()), len(p.name), p.name))
    return candidates[0]


def patch_repeat_line(line: str) -> Tuple[str, bool]:
    original = line
    low = line.lower()

    if any(k in low for k in ["r10", "f40_r10", "repeat", "repeats", "output", "out_dir", "name", "prefix", "expected"]):
        pairs = [
            ("F40_R10_E8_BOTH", "F40_R20_E8_BOTH"),
            ("f40_r10_e8_both", "f40_r20_e8_both"),
            ("R10_E8_BOTH", "R20_E8_BOTH"),
            ("r10_e8_both", "r20_e8_both"),
        ]
        for a, b in pairs:
            line = line.replace(a, b)

    if re.search(r"(n_repeats|num_repeats|repeats|repeat_count|N_REPEATS|NUM_REPEATS|REPEATS)\s*[:=]\s*10\b", line):
        line = re.sub(
            r"((?:n_repeats|num_repeats|repeats|repeat_count|N_REPEATS|NUM_REPEATS|REPEATS)\s*[:=]\s*)10\b",
            r"\g<1>20",
            line,
        )

    if "default=10" in line and "repeat" in low:
        line = line.replace("default=10", "default=20")

    if "range(10)" in line and ("repeat" in low or "seed" in low):
        line = line.replace("range(10)", "range(20)")

    if "60" in line and any(k in low for k in ["expected", "rows", "n_rows", "deep_run_complete"]):
        line = re.sub(r"\b60\b", "120", line)

    return line, line != original


def patch_output_names(text: str) -> str:
    replacements = {
        "V7_06A_mcc5_rawsignal_cnn_stress_test_FULL_F40_R10_E8_BOTH":
            "V7_06A_mcc5_rawsignal_cnn_stress_test_FULL_F40_R20_E8_BOTH",
        "V7_06B_mcc5_deep_bsm_anatomy_pack":
            "V7_06B_R20_mcc5_deep_bsm_anatomy_pack",
        "V7_06C_mcc5_deep_tail_floor_bsm_response_audit":
            "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit",
        "V7_06D_mcc5_deep_writing_lock_pack":
            "V7_06D_R20_mcc5_deep_writing_lock_pack",
        "V7_06E_mcc5_deep_handoff_pack":
            "V7_06E_R20_mcc5_deep_handoff_pack",
        "V7_deep_stress_anatomy_handoff_manifest.json":
            "V7_deep_stress_anatomy_R20_handoff_manifest.json",
        "F40_R10_E8_BOTH": "F40_R20_E8_BOTH",
        "f40_r10_e8_both": "f40_r20_e8_both",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    return text


def patch_script(src: Path, dst: Path, key: str) -> Dict[str, Any]:
    text = patch_output_names(read_text(src))
    patched_lines = []
    n_changed = 0
    for line in text.splitlines(keepends=True):
        new_line, changed = patch_repeat_line(line)
        patched_lines.append(new_line)
        n_changed += int(changed)

    header = (
        "# -*- coding: utf-8 -*-\n"
        f"# AUTO-GENERATED R20 PATCHED COPY from {src.name}\n"
        f"# Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        "# Original scripts are not edited.\n\n"
    )
    patched_text = "".join(patched_lines)
    if patched_text.startswith("#!"):
        pos = patched_text.find("\n")
        patched_text = patched_text[:pos + 1] + header + patched_text[pos + 1:]
    else:
        patched_text = header + patched_text

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(patched_text, encoding="utf-8")
    return {"key": key, "source": str(src), "patched": str(dst), "exists": True, "n_patched_lines": n_changed}


def prepare_patches(root: Path, out_dir: Path, overwrite: bool) -> Tuple[List[Path], List[Dict[str, Any]]]:
    script_dir = root / SCRIPT_DIR_REL
    patch_dir = script_dir / "_r20_patched"
    if patch_dir.exists() and overwrite:
        shutil.rmtree(patch_dir)
    patch_dir.mkdir(parents=True, exist_ok=True)

    patched = []
    rows = []
    for key, tokens in SCRIPT_KEYS:
        src = find_source_script(script_dir, key, tokens)
        if src is None:
            rows.append({"key": key, "source": "", "patched": "", "exists": False, "error": f"source script not found under {script_dir}"})
            continue
        dst = patch_dir / f"v7_06F_R20_patched_{src.name}"
        row = patch_script(src, dst, key)
        patched.append(dst)
        rows.append(row)

    write_json(out_dir / "01_patch_manifest.json", {
        "status": "PASS" if all(r.get("exists") for r in rows) else "MISSING_SOURCE_SCRIPTS",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script_dir": str(script_dir),
        "patch_dir": str(patch_dir),
        "patches": rows,
    })
    return patched, rows


def script_key_from_path(path: Path) -> str:
    m = re.search(r"(06[A-E])", path.name, re.IGNORECASE)
    return m.group(1).upper() if m else path.stem


def run_command(cmd: List[str], cwd: Path, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="ignore") as log:
        log.write("COMMAND: " + " ".join(cmd) + "\n")
        log.write("CWD: " + str(cwd) + "\n\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
        log.write(f"\nRETURN_CODE={proc.returncode}\n")
        return int(proc.returncode)


def run_script(script: Path, root: Path, out_dir: Path, mode: str, extra_args: List[str]) -> Dict[str, Any]:
    key = script_key_from_path(script)
    if mode == "prepare":
        return {"script": str(script), "key": key, "status": "PREPARED_NOT_RUN", "return_code": ""}

    base = [sys.executable, str(script)]
    if mode == "smoke":
        cmd = base + ["--help"]
        log = out_dir / "logs" / f"{key}_{script.stem}_help.log"
        rc = run_command(cmd, cwd=root, log_path=log)
        return {"script": str(script), "key": key, "status": "HELP_OK" if rc == 0 else "HELP_FAILED", "return_code": rc, "log": str(log)}

    attempts = [
        base + ["--root", str(root), "--overwrite"] + extra_args,
        base + ["--root", str(root)] + extra_args,
        base + extra_args,
    ]
    last = None
    for i, cmd in enumerate(attempts, start=1):
        log = out_dir / "logs" / f"{key}_{script.stem}_attempt{i}.log"
        rc = run_command(cmd, cwd=root, log_path=log)
        last = {"script": str(script), "key": key, "status": "FAIL", "return_code": rc, "command": " ".join(cmd), "log": str(log)}
        if rc == 0:
            last["status"] = "PASS"
            return last
    return last or {"script": str(script), "key": key, "status": "FAIL_NO_ATTEMPT", "return_code": 999}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--mode", choices=["prepare", "smoke", "run"], default="prepare")
    ap.add_argument("--out_dir", default=str(AUDIT_OUT_REL))
    ap.add_argument("--keep_existing_patches", action="store_true")
    ap.add_argument("--manual_after_prepare", action="store_true")
    ap.add_argument("--extra_arg", action="append", default=[])
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    started = datetime.now()
    patched, patch_rows = prepare_patches(root, out_dir, overwrite=not args.keep_existing_patches)

    exec_mode = "prepare" if args.manual_after_prepare else args.mode
    run_rows = []
    status = "PASS"

    if any(not r.get("exists") for r in patch_rows):
        status = "MISSING_SOURCE_SCRIPTS"
    elif exec_mode == "prepare":
        status = "PREPARED"
    else:
        for p in sorted(patched, key=script_key_from_path):
            rr = run_script(p, root, out_dir, exec_mode, args.extra_arg)
            run_rows.append(rr)
            if rr["status"] not in {"PASS", "HELP_OK", "PREPARED_NOT_RUN"}:
                status = "FAIL"
                break

    ended = datetime.now()
    manifest = {
        "status": status,
        "step": "V7_06F_deep_R20_upgrade_runner",
        "created_at": started.strftime("%Y-%m-%d %H:%M:%S"),
        "finished_at": ended.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": (ended - started).total_seconds(),
        "root": str(root),
        "mode": args.mode,
        "execute_mode": exec_mode,
        "out_dir": str(out_dir),
        "patched_scripts": patch_rows,
        "run_rows": run_rows,
        "expected_deep_matrix_after_R20": {
            "architectures": 2,
            "protocols": 3,
            "repeats": 20,
            "expected_rows": 120,
        },
        "next_steps_if_pass": [
            "Inspect R20 06A/06B/06C/06D/06E outputs.",
            "Compare R20 against R10 direction: BSM0, density-risk, average metrics, G-mean/min-recall tail floor.",
            "Only after review, update global handoff scripts to point M6_deep_stress to R20 06E manifest.",
            "Rerun 99A, 99D, 99F.",
        ],
        "boundary": [
            "R20 deep remains raw-signal stress evidence, not a SOTA neural benchmark.",
            "Do not promote R20 automatically before checking claim gates.",
        ],
    }
    write_json(out_dir / "V7_06F_deep_R20_upgrade_runner_manifest.json", manifest)

    print(f"status={status}")
    print("step=V7_06F_deep_R20_upgrade_runner")
    print(f"mode={args.mode}")
    print(f"out_dir={out_dir}")
    print(f"manifest={out_dir / 'V7_06F_deep_R20_upgrade_runner_manifest.json'}")
    print(f"patch_manifest={out_dir / '01_patch_manifest.json'}")
    print("patched_scripts:")
    for r in patch_rows:
        print(f"  {r.get('key')}: {r.get('patched') or 'MISSING'}")
    if run_rows:
        print("run_rows:")
        for r in run_rows:
            print(f"  {r.get('key')}: {r.get('status')} rc={r.get('return_code')} log={r.get('log','')}")
    if status in {"PASS", "PREPARED"}:
        print("next=inspect_outputs_or_run_full")
        return 0
    print("next=inspect_manifest_and_logs")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
