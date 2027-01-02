"""Record everything needed to repeat a run, in the run's folder (for R2) and in runs/<run>/ (for git).

train.py calls `record` at every start, and each start or resume is added to "sessions".
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from config import CHECKPOINTS, ENCODER, ENCODER_REVISION, GRAPH_DIR, LLMS, ONEHOP_DIR, PCST_DIR, Config

HERE = Path(__file__).resolve().parent
PACKAGES = ("torch", "transformers", "tokenizers", "peft", "torch-geometric", "pcst-fast", "numpy", "pyarrow")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", HERE, *args], capture_output=True, text=True, check=True).stdout.strip()


def session(command: str, commit: str | None = None, started: str | None = None) -> dict:
    return {
        "started_utc": started or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "commit": commit or git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "-uno", "--", ".") else ""),
        "python": platform.python_version(), "packages": {name: version(name) for name in PACKAGES},
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def record(config: Config, trainable: dict[str, int], this_session: dict) -> dict:
    folder = CHECKPOINTS / config.run_name
    path, llm = folder / "run_config.json", LLMS[config.llm]
    earlier = json.loads(path.read_text())["sessions"] if path.exists() else []
    manifests = {d.name: json.loads((d / "manifest.json").read_text()) for d in (GRAPH_DIR, PCST_DIR)}
    content = {
        "run": config.run_name, "config": asdict(config),
        "llm": {"repo": llm.repo, "revision": llm.revision, "dtype": "bfloat16", "chat_template_args": llm.template_args},
        "text_encoder": {"repo": ENCODER, "revision": ENCODER_REVISION},
        "trainable_parameters": {**trainable, "total": sum(trainable.values())},
        "optimizer": "AdamW, one step per batch, no gradient accumulation",
        "data": {"folders": [f"processed/{d.parent.name}/{d.name}" for d in (ONEHOP_DIR, GRAPH_DIR, PCST_DIR)],
                 "manifests": manifests},
        "sessions": earlier + [this_session],
    }
    text = json.dumps(content, indent=2) + "\n"
    for target in (folder, HERE / "runs" / config.run_name):
        target.mkdir(parents=True, exist_ok=True)
        (target / "run_config.json").write_text(text)
    return content


def current_command() -> str:
    return " ".join([".venv/bin/python", *sys.argv])
