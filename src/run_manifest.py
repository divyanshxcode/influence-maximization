"""Immutable experiment run tracking, manifests, hashing, and provenance."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RUNS_DIR = RESULTS_DIR / "runs"
CKPT_DIR = ROOT_DIR / "checkpoints"
DATA_DIR = ROOT_DIR / "data"
PAPER_RUN_POINTER = RESULTS_DIR / "PAPER_RUN_ID.txt"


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
                ["git", "status", "--porcelain"], cwd=ROOT_DIR, stderr=subprocess.DEVNULL, text=True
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
    from src.models import GLIEEstimator, GLIEGraphTransformer, GLIEOriginalBaseline, GNNRanker

    specs = {
        "glie": lambda: GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3),
        "glie_gt": lambda: GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1),
        "glie_gt_k50": lambda: GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1),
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
    for p in sorted(DATA_DIR.glob("*.txt")):
        if names is not None and p.stem not in set(names):
            continue
        inventory[p.stem] = {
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


def resolve_paper_run_dir() -> Optional[Path]:
    if not PAPER_RUN_POINTER.exists():
        return None
    rid = PAPER_RUN_POINTER.read_text(encoding="utf-8").strip()
    if not rid:
        return None
    p = RUNS_DIR / rid
    return p if p.exists() else None


def write_run_manifest(
    run_dir: Path,
    tag: str,
    datasets: Optional[Iterable[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    artifacts: Optional[Iterable[str]] = None,
) -> Path:
    manifest = {
        "run_id": run_dir.name,
        "tag": tag,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "timestamp_unix": time.time(),
        "git": get_git_revision(),
        "hardware": collect_hardware_env(),
        "checkpoints": collect_checkpoint_inventory(),
        "datasets": collect_dataset_inventory(datasets),
        "config": config or {},
        "artifacts": list(artifacts or []),
    }
    out_path = run_dir / "manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path
