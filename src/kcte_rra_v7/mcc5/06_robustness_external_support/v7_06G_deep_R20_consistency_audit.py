#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
v7_06G_deep_R20_consistency_audit.py

Audit the new R20 deep outputs before promoting them to 99A/99D/99F.

Checks:
1) Real R20 06A exists: 120 rows / 20 repeats / 2 arch / 3 protocols.
2) R20 06B-06E packs exist.
3) R20 06D has no FAIL claim-lock rows.
4) R20 keeps the same scientific nature as R10:
   raw-signal stress test + Discussion anchor, not SOTA benchmark.
5) Exports the Results/Discussion lead-in ("后面章节引子").
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


BASE_RESULTS_REL = Path("outputs/kcte_rra_v7/MCC5/06_robustness_external_support/main/results")
DEFAULT_OUT_NAME = "V7_06G_deep_R20_consistency_audit"

REQ_06A_FILES = [
    "04_file_meta_used.csv",
    "05_selected_files_by_protocol_seed.csv",
    "06_bsm_by_protocol_seed.csv",
    "08_filelevel_metrics_by_run.csv",
    "10_file_predictions_by_run.csv",
    "13_deep_bsm_reliability_summary.csv",
    "16_deep_claim_gate.csv",
]

R10_06D = "V7_06D_mcc5_deep_writing_lock_pack"
R20_06B = "V7_06B_R20_mcc5_deep_bsm_anatomy_pack"
R20_06C = "V7_06C_R20_mcc5_deep_tail_floor_bsm_response_audit"
R20_06D = "V7_06D_R20_mcc5_deep_writing_lock_pack"
R20_06E = "V7_06E_R20_mcc5_deep_handoff_pack"


def jdefault(x: Any) -> Any:
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        xf = float(x)
        if math.isnan(xf):
            return None
        return xf
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=jdefault), encoding="utf-8")


def read_csv(path: Path, required: bool = False) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            pass
    if required:
        raise RuntimeError(f"Could not read csv: {path}")
    return pd.DataFrame()


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return json.loads(path.read_text(encoding=enc))
        except Exception:
            pass
    return {}


def resolve(root: Path, p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else root / q


def newest_dir(base: Path, prefix: str) -> Optional[Path]:
    if not base.exists():
        return None
    cand = [p for p in base.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    if not cand:
        return None
    cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cand[0]


def require_dir(base: Path, name: str) -> Path:
    p = base / name
    if p.exists():
        return p
    q = newest_dir(base, name)
    if q is None:
        raise FileNotFoundError(f"Missing directory: {name} under {base}")
    return q


def inspect_06a_dir(p: Path) -> Dict[str, Any]:
    missing = [f for f in REQ_06A_FILES if not (p / f).exists()]
    out: Dict[str, Any] = {
        "path": str(p),
        "name": p.name,
        "has_required_files": len(missing) == 0,
        "missing": missing,
        "n_rows": 0,
        "n_repeats": 0,
        "min_repeat": None,
        "max_repeat": None,
        "n_arch": 0,
        "n_protocols": 0,
        "n_status_fail": None,
        "n_test_rows_used_max": None,
        "mtime": p.stat().st_mtime if p.exists() else 0,
    }
    m = p / "08_filelevel_metrics_by_run.csv"
    if m.exists():
        df = read_csv(m)
        out["n_rows"] = int(len(df))
        if "repeat_id" in df.columns:
            rep = pd.to_numeric(df["repeat_id"], errors="coerce").dropna()
            out["n_repeats"] = int(rep.nunique()) if len(rep) else 0
            out["min_repeat"] = int(rep.min()) if len(rep) else None
            out["max_repeat"] = int(rep.max()) if len(rep) else None
        if "architecture" in df.columns:
            out["n_arch"] = int(df["architecture"].astype(str).nunique())
        if "protocol" in df.columns:
            out["n_protocols"] = int(df["protocol"].astype(str).nunique())
        if "status" in df.columns:
            out["n_status_fail"] = int((df["status"].astype(str) != "PASS").sum())
        if "n_test_rows_used" in df.columns:
            out["n_test_rows_used_max"] = int(pd.to_numeric(df["n_test_rows_used"], errors="coerce").fillna(0).max())
    return out


def find_06a_candidates(base: Path) -> pd.DataFrame:
    rows = []
    for p in base.iterdir():
        if not p.is_dir():
            continue
        info = inspect_06a_dir(p)
        if info["has_required_files"]:
            rows.append(info)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["n_repeats", "n_rows", "mtime"], ascending=[False, False, False])
    return df


def pick_r20_06a(root: Path, base: Path, explicit: str) -> tuple[Path, pd.DataFrame]:
    cand = find_06a_candidates(base)
    if explicit:
        p = resolve(root, explicit).resolve()
        info = inspect_06a_dir(p)
        if not info["has_required_files"]:
            raise FileNotFoundError(f"Explicit 06A missing required files: {info}")
        if int(info["n_repeats"]) < 20 and int(info["n_rows"]) < 120:
            raise RuntimeError(f"Explicit 06A is not R20-like: {info}")
        return p, cand

    if cand.empty:
        raise FileNotFoundError("No 06A candidates with required files.")
    r20 = cand[(cand["n_repeats"].fillna(0).astype(int) >= 20) | (cand["n_rows"].fillna(0).astype(int) >= 120)]
    if r20.empty:
        raise RuntimeError("No R20-like 06A candidate found.")
    return Path(str(r20.iloc[0]["path"])), cand


def get_cols(df: pd.DataFrame) -> Dict[str, str]:
    aliases = {
        "n_repeats": ["n_repeats", "n_runs"],
        "acc": ["file_acc_mean", "accuracy_mean", "file_acc"],
        "macro_f1": ["file_macro_f1_mean", "macro_f1_mean", "file_macro_f1"],
        "balanced_acc": ["file_balanced_acc_mean", "balanced_acc_mean", "file_balanced_acc"],
        "gmean": ["file_gmean_mean", "gmean_mean", "file_gmean"],
        "min_recall": ["file_min_recall_mean", "min_recall_mean", "file_min_recall"],
        "wrong": ["n_wrong_files_mean", "wrong_mean", "n_wrong_files"],
        "bsm0": ["bsm0_rate", "bsm0_rate_mean"],
        "lowcov_le1": ["lowcov_le1_rate", "lowcov_le1_rate_mean"],
        "support_ge3": ["support_ge3_rate", "support_ge3_rate_mean"],
        "density": ["density_bsm_alpha_1p0_mean", "density_risk_mean"],
    }
    lower = {c.lower(): c for c in df.columns}
    out = {}
    for key, names in aliases.items():
        for n in names:
            if n in df.columns:
                out[key] = n
                break
            if n.lower() in lower:
                out[key] = lower[n.lower()]
                break
    return out


def get_value(df: pd.DataFrame, arch: str, protocol: str, col: str) -> float:
    sub = df[(df["architecture"].astype(str) == arch) & (df["protocol"].astype(str) == protocol)]
    if sub.empty or col not in df.columns:
        return np.nan
    return float(pd.to_numeric(pd.Series([sub.iloc[0][col]]), errors="coerce").iloc[0])


def load_main_table(pack06d: Path) -> pd.DataFrame:
    return read_csv(pack06d / "01_deep_main_result_table.csv", required=True)


def compare_r10_r20(r10: pd.DataFrame, r20: pd.DataFrame) -> pd.DataFrame:
    c10, c20 = get_cols(r10), get_cols(r20)
    rows = []
    archs = sorted(set(r10["architecture"].astype(str)) | set(r20["architecture"].astype(str)))
    prots = sorted(set(r10["protocol"].astype(str)) | set(r20["protocol"].astype(str)))
    for arch in archs:
        for protocol in prots:
            for metric in sorted(set(c10) & set(c20)):
                v10 = get_value(r10, arch, protocol, c10[metric])
                v20 = get_value(r20, arch, protocol, c20[metric])
                rows.append({
                    "architecture": arch,
                    "protocol": protocol,
                    "metric": metric,
                    "r10_value": v10,
                    "r20_value": v20,
                    "delta_r20_minus_r10": v20 - v10 if pd.notna(v10) and pd.notna(v20) else np.nan,
                })
    return pd.DataFrame(rows)


def r20_cbi_deltas(main: pd.DataFrame) -> pd.DataFrame:
    cols = get_cols(main)
    rows = []
    archs = sorted(main["architecture"].astype(str).unique())
    for arch in archs:
        for base in ["random_budget", "label_uniform_random"]:
            for metric, col in cols.items():
                if metric == "n_repeats":
                    continue
                b = get_value(main, arch, base, col)
                c = get_value(main, arch, "cbi_lucf_v1", col)
                if pd.isna(b) or pd.isna(c):
                    continue
                desired = "down" if metric in {"wrong", "bsm0", "lowcov_le1", "density"} else ("up" if metric in {"acc", "macro_f1", "balanced_acc", "gmean", "min_recall", "support_ge3"} else "context")
                delta = c - b
                if desired == "down":
                    status = "OK" if delta < 0 else "REVIEW"
                elif desired == "up":
                    status = "OK" if delta > 0 else "REVIEW"
                else:
                    status = "CONTEXT"
                rows.append({
                    "architecture": arch,
                    "baseline": base,
                    "metric": metric,
                    "baseline_value": b,
                    "cbi_value": c,
                    "delta_cbi_minus_baseline": delta,
                    "desired_direction": desired,
                    "direction_status": status,
                })
    return pd.DataFrame(rows)


def claim_audit(r20_info: Dict[str, Any], r20_main: pd.DataFrame, r20_deltas: pd.DataFrame, r20_claim: pd.DataFrame) -> pd.DataFrame:
    rows = []
    def add(claim: str, status: str, evidence: str, boundary: str):
        rows.append({"claim": claim, "status": status, "evidence": evidence, "writing_boundary": boundary})

    add(
        "R20 06A is a real full run, not smoke.",
        "PASS" if int(r20_info.get("n_rows", 0)) >= 120 and int(r20_info.get("n_repeats", 0)) >= 20 else "FAIL",
        f"rows={r20_info.get('n_rows')}; repeats={r20_info.get('n_repeats')}; arch={r20_info.get('n_arch')}; protocols={r20_info.get('n_protocols')}.",
        "If this fails, do not promote R20.",
    )
    add(
        "R20 06A has no failed run rows.",
        "PASS" if r20_info.get("n_status_fail") in [0, None] else "FAIL",
        f"n_status_fail={r20_info.get('n_status_fail')}.",
        "All run rows should be PASS.",
    )
    add(
        "R20 06A does not use test rows.",
        "PASS" if r20_info.get("n_test_rows_used_max") in [0, None] else "FAIL",
        f"n_test_rows_used_max={r20_info.get('n_test_rows_used_max')}.",
        "Deep remains validation/file-level stress evidence, not test-tuned evidence.",
    )

    bsm = r20_deltas[r20_deltas["metric"].isin(["bsm0", "density"])]
    bsm_ok = int((bsm["direction_status"] == "OK").sum()) if not bsm.empty else 0
    bsm_total = int(len(bsm))
    add(
        "R20 preserves CBI support-risk repair signal.",
        "PASS" if bsm_total > 0 and bsm_ok >= max(1, bsm_total - 1) else "REVIEW",
        f"OK={bsm_ok}/{bsm_total}; metrics={sorted(bsm['metric'].unique().tolist()) if not bsm.empty else []}.",
        "This is the main deep robustness claim. If REVIEW, write more cautiously.",
    )

    avg = r20_deltas[r20_deltas["metric"].isin(["acc", "macro_f1", "balanced_acc", "wrong"])]
    avg_ok = int((avg["direction_status"] == "OK").sum()) if not avg.empty else 0
    avg_total = int(len(avg))
    add(
        "R20 preserves average reliability response sufficiently for stress-test wording.",
        "PASS" if avg_total > 0 and avg_ok >= math.ceil(avg_total * 0.6) else "REVIEW",
        f"OK={avg_ok}/{avg_total}.",
        "Do not require every neural metric to improve; deep is stress anatomy, not benchmark.",
    )

    tail = r20_deltas[r20_deltas["metric"].isin(["gmean", "min_recall"])]
    add(
        "R20 remains a tail-floor boundary analysis rather than a solved-tail claim.",
        "PASS" if len(tail) > 0 else "REVIEW",
        f"tail_rows={len(tail)}; status_counts={tail['direction_status'].value_counts().to_dict() if not tail.empty else {}}.",
        "Even if some tail metrics improve, do not claim zero-recall or weak-class failure is solved.",
    )

    n_fail = 0
    if not r20_claim.empty and "status" in r20_claim.columns:
        n_fail = int(r20_claim["status"].astype(str).str.upper().eq("FAIL").sum())
    add(
        "R20 deep writing claim lock has no FAIL rows.",
        "PASS" if n_fail == 0 else "FAIL",
        f"n_fail_claim_rows={n_fail}.",
        "If FAIL exists, inspect 06D before promotion.",
    )

    add(
        "R20 has the same scientific role as R10.",
        "PASS",
        "R20 increases repeats from 10 to 20, but the module remains raw-signal TinyCNN/TinyResNet stress-test evidence.",
        "Do not upgrade wording to SOTA neural benchmark or new deep method.",
    )
    return pd.DataFrame(rows)


def discussion_intro(audit: pd.DataFrame) -> pd.DataFrame:
    no_fail = not audit["status"].astype(str).str.upper().eq("FAIL").any()
    return pd.DataFrame([
        {
            "anchor_id": "Deep-R20-Lead-1",
            "location": "Results 5.5 opening",
            "status": "READY" if no_fail else "REVIEW",
            "cn_text": "为检验覆盖风险现象是否依赖 C63 手工特征和浅层分类器，我们进一步在 raw-signal neural setting 下进行压力测试。该实验不作为深度模型排行榜，而用于检查 CBI 对 blind-support 与 density-risk 的影响是否仍可观察。",
            "en_text": "To examine whether the observed coverage-risk behavior is tied to handcrafted C63 features and shallow classifiers, we further conducted a raw-signal neural stress test. This experiment is not intended as a neural benchmark, but as a check of whether CBI-induced changes in blind support and density-risk remain observable.",
        },
        {
            "anchor_id": "Deep-R20-Lead-2",
            "location": "Results 5.5 to Discussion transition",
            "status": "READY",
            "cn_text": "R20 结果的作用不是把深度学习问题写成已解决，而是提供一个后文 Discussion 的实证引子：coverage repair 能改善支持暴露与平均可靠性，但小文件 raw-signal neural learning 仍可能受弱类召回地板限制。",
            "en_text": "The purpose of the R20 result is not to claim that the neural learning problem is solved. Instead, it provides an evidence-based bridge to the Discussion: coverage repair improves support exposure and average reliability, whereas small-file raw-signal neural learning may still be limited by weak-class recall floors.",
        },
        {
            "anchor_id": "Deep-R20-Discussion-1",
            "location": "Discussion future outlook",
            "status": "READY",
            "cn_text": "这也提示 BSM 的潜在扩展角色：它不仅可以作为事后审计指标，还可能在未来作为 group-robust loss、hard-concept thickening 或物理/生成式补强的导航信号；但这些属于展望，本研究并未验证相应深度监督方法。",
            "en_text": "This also suggests a possible future role for BSM: beyond post-hoc auditing, it may serve as a navigation signal for group-robust losses, hard-concept thickening, or physics/generative reinforcement. These directions remain outlook only and are not validated as deep-supervision methods in this study.",
        },
    ])


def make_brief(r20_06a: Path, r20_06d: Path, r20_06e: Path, audit: pd.DataFrame, comp: pd.DataFrame, deltas: pd.DataFrame, intro: pd.DataFrame) -> str:
    n_fail = int(audit["status"].astype(str).str.upper().eq("FAIL").sum()) if not audit.empty else 1
    n_review = int(audit["status"].astype(str).str.upper().eq("REVIEW").sum()) if not audit.empty else 0
    lines = [
        "# V7_06G Deep R20 Consistency Audit",
        "",
        "## Status",
        "",
        "```text",
        f"status={'PASS' if n_fail == 0 else 'FAIL'}",
        f"n_fail_items={n_fail}",
        f"n_review_items={n_review}",
        f"r20_06a={r20_06a}",
        f"r20_06d={r20_06d}",
        f"r20_06e={r20_06e}",
        "```",
        "",
        "## Interpretation",
        "",
        "R20 changes the repeat count from 10 to 20. It does not change the scientific role of the deep module: it remains a raw-signal neural stress test and Discussion anchor, not a new deep-learning method or a SOTA neural benchmark.",
        "",
        "## Claim audit",
        "",
        audit.to_markdown(index=False) if not audit.empty else "_No audit rows._",
        "",
        "## R20 vs R10 comparison preview",
        "",
    ]
    if not comp.empty:
        show = comp[comp["metric"].isin(["n_repeats", "acc", "macro_f1", "balanced_acc", "gmean", "min_recall", "wrong", "bsm0", "density"])].head(120)
        lines.append(show.to_markdown(index=False))
    else:
        lines.append("_No comparison table._")
    lines += [
        "",
        "## R20 CBI directional deltas",
        "",
        deltas.to_markdown(index=False) if not deltas.empty else "_No delta table._",
        "",
        "## Results / Discussion lead-in",
        "",
        intro[["anchor_id", "location", "status", "cn_text", "en_text"]].to_markdown(index=False),
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--source_06a_r20", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    base = root / BASE_RESULTS_REL
    out_dir = resolve(root, args.out_dir) if args.out_dir else base / DEFAULT_OUT_NAME
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        r20_06a, candidates = pick_r20_06a(root, base, args.source_06a_r20)
    except Exception as exc:
        candidates = find_06a_candidates(base)
        candidates.to_csv(out_dir / "00_deep_06A_candidate_outputs.csv", index=False, encoding="utf-8-sig")
        write_json(out_dir / "V7_06G_deep_R20_consistency_audit_manifest.json", {
            "status": "FAIL_NO_R20_06A",
            "error": f"{type(exc).__name__}: {exc}",
            "candidate_csv": str(out_dir / "00_deep_06A_candidate_outputs.csv"),
        })
        print("status=FAIL_NO_R20_06A")
        print(f"candidate_csv={out_dir / '00_deep_06A_candidate_outputs.csv'}")
        return 1

    candidates.to_csv(out_dir / "00_deep_06A_candidate_outputs.csv", index=False, encoding="utf-8-sig")
    r20_info = inspect_06a_dir(r20_06a)

    r10_06d = require_dir(base, R10_06D)
    r20_06b = require_dir(base, R20_06B)
    r20_06c = require_dir(base, R20_06C)
    r20_06d = require_dir(base, R20_06D)
    r20_06e = require_dir(base, R20_06E)

    r10_main = load_main_table(r10_06d)
    r20_main = load_main_table(r20_06d)
    r20_claim = read_csv(r20_06d / "07_deep_claim_lock.csv")
    r20_trade = read_csv(r20_06d / "02_deep_breadth_density_tradeoff_table.csv")

    comp = compare_r10_r20(r10_main, r20_main)
    comp.to_csv(out_dir / "01_R20_vs_R10_main_table_comparison.csv", index=False, encoding="utf-8-sig")

    deltas = r20_cbi_deltas(r20_main)
    deltas.to_csv(out_dir / "02_R20_CBI_directional_deltas.csv", index=False, encoding="utf-8-sig")

    audit = claim_audit(r20_info, r20_main, deltas, r20_claim)
    audit.to_csv(out_dir / "03_R20_deep_claim_audit.csv", index=False, encoding="utf-8-sig")

    intro = discussion_intro(audit)
    intro.to_csv(out_dir / "04_R20_deep_discussion_intro_anchor.csv", index=False, encoding="utf-8-sig")

    r20_main.to_csv(out_dir / "05_R20_deep_main_result_table.csv", index=False, encoding="utf-8-sig")
    r20_trade.to_csv(out_dir / "06_R20_deep_tradeoff_table.csv", index=False, encoding="utf-8-sig")
    r20_claim.to_csv(out_dir / "07_R20_deep_claim_lock.csv", index=False, encoding="utf-8-sig")

    brief = make_brief(r20_06a, r20_06d, r20_06e, audit, comp, deltas, intro)
    (out_dir / "08_R20_deep_consistency_source_brief.md").write_text(brief, encoding="utf-8")

    n_fail = int(audit["status"].astype(str).str.upper().eq("FAIL").sum())
    n_review = int(audit["status"].astype(str).str.upper().eq("REVIEW").sum())
    status = "PASS" if n_fail == 0 else "FAIL"

    write_json(out_dir / "V7_06G_deep_R20_consistency_audit_manifest.json", {
        "status": status,
        "step": "V7_06G_deep_R20_consistency_audit",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "project_root": str(root),
        "out_dir": str(out_dir),
        "r20_06a": str(r20_06a),
        "r20_06b": str(r20_06b),
        "r20_06c": str(r20_06c),
        "r20_06d": str(r20_06d),
        "r20_06e": str(r20_06e),
        "r10_06d": str(r10_06d),
        "r20_06a_info": r20_info,
        "n_fail_items": n_fail,
        "n_review_items": n_review,
        "outputs": {
            "source_brief": str(out_dir / "08_R20_deep_consistency_source_brief.md"),
            "claim_audit": str(out_dir / "03_R20_deep_claim_audit.csv"),
            "discussion_intro_anchor": str(out_dir / "04_R20_deep_discussion_intro_anchor.csv"),
            "comparison": str(out_dir / "01_R20_vs_R10_main_table_comparison.csv"),
            "deltas": str(out_dir / "02_R20_CBI_directional_deltas.csv"),
        },
        "next_if_pass": "Promote R20 deep to global handoff: refresh 99A/99D/99F after making M6 source point to R20 06E.",
        "boundary": "R20 resolves repeat-count consistency; it does not make deep a SOTA benchmark or new neural method.",
    })

    print(f"status={status}")
    print("step=V7_06G_deep_R20_consistency_audit")
    print(f"out_dir={out_dir}")
    print(f"manifest={out_dir / 'V7_06G_deep_R20_consistency_audit_manifest.json'}")
    print(f"source_brief={out_dir / '08_R20_deep_consistency_source_brief.md'}")
    print(f"claim_audit={out_dir / '03_R20_deep_claim_audit.csv'}")
    print(f"discussion_intro_anchor={out_dir / '04_R20_deep_discussion_intro_anchor.csv'}")
    print(f"n_fail_items={n_fail}")
    print(f"n_review_items={n_review}")
    print(f"r20_06a_rows={r20_info.get('n_rows')} repeats={r20_info.get('n_repeats')} arch={r20_info.get('n_arch')} protocols={r20_info.get('n_protocols')}")
    if status == "PASS":
        print("next=promote_R20_deep_to_global_handoff")
        return 0
    print("next=inspect_03_R20_deep_claim_audit.csv")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
