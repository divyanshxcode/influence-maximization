"""Immutable experiment run tracking, manifests, hashing, and provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CKPT_DIR = ROOT_DIR / "checkpoints"
DATA_DIR = ROOT_DIR / "data"
PAPER_RUN_POINTER = RESULTS_DIR / "PAPER_RUN_ID.txt"

REQUIRED_PAPER_ARTIFACTS: List[str] = [
    "adaptive_hybrid_lite_distill.json",
    "adaptive_v1_v2_benchmark.json",
    "askubuntu_recall_diagnostic.json",
    "block_overlap_rescoring.json",
    "budget_by_block.json",
    "causal_bridge_validation.json",
    "cuda_gpu_timings.json",
    "cuda_gpu_timings_v2.json",
    "exact_and_v2_ablations.json",
    "external_and_real_cascade.json",
    "factorial_2x2_verdict.json",
    "fairness_extension.json",
    "hop_analysis.json",
    "large_network_rr_benchmark.json",
    "learning_vs_structure_5x3.json",
    "matched_benchmarks.json",
    "memory_af_and_5seed.json",
    "multi_checkpoint_variance.json",
    "preregistered_holdout_v2_amendments.json",
    "preregistered_holdout_v2_protocol.json",
    "preregistered_unseen_hypotheses.json",
    "prospective_dynamic.json",
    "residual_and_regime_check.json",
    "sweeps_and_rss.json",
    "temporal_rigor_config_f.json",
    "three_changes_results.json",
    "touplegdd_finetuned_results.json",
    "touplegdd_results.json",
    "training_meta.json",
    "unclipped_and_multibudget_rr.json",
    "unseen_frozen_eval.json",
    "unseen_untouched_holdout_v2.json",
    "win_loss_dissection.json",
]


def sha256_file(path: Path) -> Optional[str]:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_revision() -> Dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", ".", ":(exclude)results"],
                cwd=ROOT_DIR,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception:
        return {"commit": None, "dirty": None}


def count_model_parameters(model: nn.Module) -> Dict[str, int]:
    total = int(sum(p.numel() for p in model.parameters()))
    trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    return {"total": total, "trainable": trainable}


def collect_checkpoint_inventory() -> Dict[str, Dict[str, Any]]:
    from src.models import (
        GLIEEstimator,
        GLIEGraphTransformer,
        GLIEOriginalBaseline,
        GNNRanker,
        build_glie_gt_lite,
    )

    specs = {
        "glie": lambda: GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3),
        "glie_gt": lambda: GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1),
        "glie_gt_k50": lambda: GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1),
        "glie_gt_lite": lambda: build_glie_gt_lite(),
        "glie_gt_mem_f": lambda: GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True),
        "gnn_rank": lambda: GNNRanker(in_dim=5, hidden_dim=64, num_layers=3),
        "glie_orig": lambda: GLIEOriginalBaseline(in_dim=2, hidden_dim=64, num_layers=3),
    }
    inventory: Dict[str, Dict[str, Any]] = {}
    if CKPT_DIR.exists():
        for p in sorted(CKPT_DIR.glob("*.pt")):
            stem = p.stem
            params = None
            for k in sorted(specs.keys(), key=len, reverse=True):
                if stem == k or stem.startswith(k + "_"):
                    ctor = specs[k]
                    try:
                        m = ctor()
                        state = torch.load(p, map_location="cpu", weights_only=True)
                        m.load_state_dict(state)
                        params = count_model_parameters(m)["total"]
                    except Exception:
                        params = None
                    break
            inventory[p.name] = {
                "path": str(p.relative_to(ROOT_DIR)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "params": params,
            }
    return inventory


def collect_dataset_inventory(names: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, Any]]:
    inventory: Dict[str, Dict[str, Any]] = {}
    if not DATA_DIR.exists():
        return inventory
    filter_set = set(names) if names is not None else None
    for pat in ("*.txt", "*.txt.gz", "*.csv.gz"):
        for p in sorted(DATA_DIR.glob(pat)):
            stem = p.name[:-7] if p.name.endswith(".txt.gz") or p.name.endswith(".csv.gz") else p.stem
            if filter_set is not None and stem not in filter_set:
                continue
            # Prefer extracted .txt digest when present, otherwise record compressed dataset digest
            if stem in inventory:
                continue
            inventory[stem] = {
                "path": str(p.relative_to(ROOT_DIR)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    csr_dir = DATA_DIR / "cache_csr"
    if csr_dir.exists():
        for p in sorted(csr_dir.glob("*.npz")):
            key = f"csr::{p.stem}"
            if filter_set is not None and p.stem not in filter_set and key not in filter_set:
                continue
            inventory[key] = {
                "path": str(p.relative_to(ROOT_DIR)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    return inventory


def collect_hardware_env() -> Dict[str, Any]:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def create_run_dir(tag: str, set_as_paper_run: bool = False) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    safe_tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)
    run_id = f"{stamp}_{safe_tag}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if set_as_paper_run:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        PAPER_RUN_POINTER.write_text(run_id + "\n", encoding="utf-8")
    return run_dir


def get_os_peak_rss_mb(include_children: bool = True) -> Dict[str, float]:
    """
    Measure true operating-system resident high-water mark (ru_maxrss) in MiB
    separately for Python process and child C++ subprocesses.
    """
    divisor = float(1024 * 1024) if sys.platform == "darwin" else 1024.0
    self_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / divisor
    child_mb = float(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss) / divisor if include_children else 0.0
    return {
        "self_peak_rss_mb": round(self_mb, 2),
        "child_peak_rss_mb": round(child_mb, 2),
        "max_peak_rss_mb": round(max(self_mb, child_mb), 2),
    }


def resolve_paper_run_dir() -> Optional[Path]:
    if not PAPER_RUN_POINTER.exists():
        return None
    rid = PAPER_RUN_POINTER.read_text(encoding="utf-8").strip()
    if not rid:
        return None
    p = RUNS_DIR / rid
    return p if p.exists() else None


def collect_upstream_provenance() -> Dict[str, Any]:
    opim_dir = ROOT_DIR / "external_baselines" / "OPIM1.1"
    opim_src = opim_dir / "OPIM.cpp"
    opim_alg = opim_dir / "alg.cpp"
    opim_bin = opim_dir / "OPIM1.1_bin"
    touple_ckpt = ROOT_DIR / "external_baselines" / "ToupleGDD" / "tripling.ckpt"
    req_file = ROOT_DIR / "requirements.txt"
    combined_opim_sha: Optional[str] = None
    if opim_src.is_file() and opim_alg.is_file():
        combined_opim_sha = hashlib.sha256(opim_src.read_bytes() + opim_alg.read_bytes()).hexdigest()
    prov: Dict[str, Any] = {
        "official_opim": {
            "upstream_repo": "https://github.com/tangj90/OPIM (OPIM1.1)",
            "rng_note": "Upstream OPIM.cpp seeds dSFMT via time(nullptr) (1s spacing enforced on fast graphs)",
            "source_sha256": combined_opim_sha,
            "binary_sha256": sha256_file(opim_bin),
        },
        "touplegdd": {
            "repo": "Dtrycode/ToupleGDD",
            "git_commit": "8ee2620c7c938ce7740698ef3247bcc43428e4fb",
            "tripling_ckpt_sha256": sha256_file(touple_ckpt),
            "analysis_scope": "embedding_init_sensitivity_only_not_end_to_end_retraining",
        },
        "requirements_txt_sha256": sha256_file(req_file),
    }
    return prov


def mark_run_artifact_fresh(run_dir: Path, filename: str, note: Optional[str] = None) -> None:
    """Record in _provenance_sidecar.json that `filename` was freshly regenerated inside `run_dir`."""
    sidecar_path = run_dir / "_provenance_sidecar.json"
    sc: Dict[str, Any] = {}
    if sidecar_path.is_file():
        try:
            loaded = json.loads(sidecar_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                sc.update(loaded)
        except Exception:
            pass
    entry: Dict[str, Any] = {"status": "fresh", "source_run": run_dir.name}
    if note:
        entry["note"] = note
    sc[filename] = entry
    sidecar_path.write_text(json.dumps(sc, indent=2), encoding="utf-8")


def collect_holdout_provenance(run_dir: Optional[Path] = None) -> Dict[str, Any]:
    proto_path = (run_dir / "preregistered_holdout_v2_protocol.json") if (run_dir and (run_dir / "preregistered_holdout_v2_protocol.json").exists()) else (RESULTS_DIR / "preregistered_holdout_v2_protocol.json")
    amend_path = (run_dir / "preregistered_holdout_v2_amendments.json") if (run_dir and (run_dir / "preregistered_holdout_v2_amendments.json").exists()) else (RESULTS_DIR / "preregistered_holdout_v2_amendments.json")
    return {
        "original_protocol_commit": "79ff0bf73da4b544b01e60925fde0a9dea23bbfe",
        "original_protocol_sha256": sha256_file(proto_path),
        "amendments_sha256": sha256_file(amend_path),
    }


def write_run_manifest(
    run_dir: Path,
    tag: str,
    datasets: Optional[Iterable[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Iterable[str]] = None,
    artifact_provenance: Optional[Dict[str, Any]] = None,
    upstream_provenance: Optional[Dict[str, Any]] = None,
    holdout_provenance: Optional[Dict[str, Any]] = None,
    extra_fields: Optional[Dict[str, Any]] = None,
) -> Path:
    out_path = run_dir / "manifest.json"
    sidecar_prov_path = run_dir / "_provenance_sidecar.json"
    merged_prov: Dict[str, Any] = {}
    if out_path.exists():
        try:
            old_m = json.loads(out_path.read_text(encoding="utf-8"))
            if isinstance(old_m.get("artifact_provenance"), dict):
                merged_prov.update(old_m["artifact_provenance"])
        except Exception:
            pass
    if sidecar_prov_path.exists():
        try:
            sc = json.loads(sidecar_prov_path.read_text(encoding="utf-8"))
            if isinstance(sc, dict):
                sc_mtime = sidecar_prov_path.stat().st_mtime_ns
                for k_sc, v_sc in sc.items():
                    art_p = run_dir / k_sc
                    if isinstance(v_sc, dict) and v_sc.get("status", "").startswith("inherited") and art_p.is_file() and art_p.stat().st_mtime_ns > sc_mtime:
                        merged_prov[k_sc] = {"status": "fresh", "source_run": run_dir.name}
                    else:
                        merged_prov[k_sc] = v_sc
        except Exception:
            pass
    if artifact_provenance:
        merged_prov.update(artifact_provenance)

    art_list = sorted(set(artifacts)) if artifacts is not None else sorted(
        p.name for p in run_dir.glob("*.json") if p.name not in ("manifest.json", "_provenance_sidecar.json")
    )
    art_hashes = {name: sha256_file(run_dir / name) for name in art_list if (run_dir / name).is_file()}
    for name in art_list:
        if name not in merged_prov:
            merged_prov[name] = {"status": "fresh", "source_run": run_dir.name}

    manifest: Dict[str, Any] = {
        "run_id": run_dir.name,
        "tag": tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_unix": time.time(),
        "git": get_git_revision(),
        "hardware": collect_hardware_env(),
        "checkpoints": collect_checkpoint_inventory(),
        "datasets": collect_dataset_inventory(datasets),
        "config": config or {},
        "artifacts": art_list,
        "artifact_provenance": merged_prov,
        "artifact_hashes": art_hashes,
        "upstream_provenance": upstream_provenance if upstream_provenance is not None else collect_upstream_provenance(),
        "holdout_provenance": holdout_provenance if holdout_provenance is not None else collect_holdout_provenance(run_dir),
    }
    if extra_fields:
        manifest.update(extra_fields)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def publish_paper_run(run_dir: Path, strict_artifacts: bool = True) -> Path:
    """Validate manifest.json (complete hashes, run_id match, parseable JSONs) and atomically set PAPER_RUN_ID.txt."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("run_id") != run_dir.name:
        raise RuntimeError(f"Manifest run_id mismatch: expected {run_dir.name!r}, got {manifest.get('run_id')!r}")

    hashes = manifest.get("artifact_hashes")
    if not isinstance(hashes, dict) or not hashes:
        raise RuntimeError(f"Manifest in {run_dir.name} has empty or invalid artifact_hashes")

    expected_artifacts = list(REQUIRED_PAPER_ARTIFACTS) if strict_artifacts else list(manifest.get("artifacts") or [])
    if strict_artifacts:
        missing = [a for a in REQUIRED_PAPER_ARTIFACTS if not (run_dir / a).is_file()]
        if missing:
            raise RuntimeError(f"Run {run_dir.name} is missing required artifacts: {missing}")
    if not expected_artifacts:
        raise RuntimeError(f"Manifest in {run_dir.name} lists zero artifacts")

    for name in expected_artifacts:
        p = run_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Artifact listed in manifest missing: {p}")
        if name not in hashes or not isinstance(hashes[name], str) or len(hashes[name]) != 64:
            raise RuntimeError(f"Manifest missing valid SHA-256 hash entry for required artifact: {name}")
        if p.suffix.lower() == ".json":
            json.loads(p.read_text(encoding="utf-8"))
        actual = sha256_file(p)
        if actual != hashes[name]:
            raise RuntimeError(f"Hash mismatch for {name}: expected {hashes[name]}, got {actual}")

    for name, expected in hashes.items():
        p = run_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Artifact listed in artifact_hashes missing: {p}")
        if p.suffix.lower() == ".json":
            json.loads(p.read_text(encoding="utf-8"))
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"Hash mismatch for {name}: expected {expected}, got {actual}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=RESULTS_DIR, delete=False, prefix=".paper_run_", suffix=".tmp") as tf:
        tf.write(run_dir.name + "\n")
        tmp_name = tf.name
    os.replace(tmp_name, PAPER_RUN_POINTER)
    return PAPER_RUN_POINTER


def _main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Create/finalize run manifest and optionally publish PAPER_RUN_ID.txt")
    parser.add_argument("--run-dir", type=str, required=True, help="Target run directory under results/runs/ or path")
    parser.add_argument("--tag", type=str, default="conference_reproduction", help="Manifest tag")
    parser.add_argument("--strict-artifacts", action="store_true", help="Require all 33 canonical paper artifacts")
    parser.add_argument("--publish", action="store_true", help="Validate manifest & update results/PAPER_RUN_ID.txt")
    args = parser.parse_args(argv)

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        cand = RUNS_DIR / run_dir
        run_dir = cand if cand.exists() else (ROOT_DIR / run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.strict_artifacts:
        missing = [a for a in REQUIRED_PAPER_ARTIFACTS if not (run_dir / a).is_file()]
        if missing:
            raise SystemExit(f"ERROR: missing required artifacts in {run_dir}: {missing}")

    existing_cfg: Dict[str, Any] = {}
    existing_datasets: Optional[List[str]] = None
    m_path = run_dir / "manifest.json"
    if m_path.is_file():
        try:
            old_m = json.loads(m_path.read_text(encoding="utf-8"))
            existing_cfg = old_m.get("config", {})
            if isinstance(old_m.get("datasets"), dict) and old_m["datasets"]:
                existing_datasets = list(old_m["datasets"].keys())
        except Exception:
            existing_cfg = {}

    write_run_manifest(run_dir=run_dir, tag=args.tag, datasets=existing_datasets, config=existing_cfg)
    if args.publish:
        ptr = publish_paper_run(run_dir, strict_artifacts=args.strict_artifacts)
        print(f"Published PAPER_RUN_ID={run_dir.name} -> {ptr}")
    else:
        print(f"Wrote manifest -> {run_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
