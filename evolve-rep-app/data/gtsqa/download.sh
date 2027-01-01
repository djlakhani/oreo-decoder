#!/usr/bin/env bash
# Download GTSQA at a fixed revision to $WORKSPACE/raw/gtsqa and check every file. Run inside tmux.
# Afterwards: push raw/gtsqa
set -euo pipefail
WORKSPACE="${WORKSPACE:-/workspace}"
REVISION=21dfffc27e239f8b30f7c680c69c54d7a7d28420
TARGET="$WORKSPACE/raw/gtsqa"

mkdir -p "$TARGET" "$WORKSPACE/datasets"
uvx --from huggingface_hub hf download Graphcore/GTSQA --repo-type dataset --revision "$REVISION" --local-dir "$TARGET"

python3 - "$TARGET" "$REVISION" <<'PY'
import hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

target, revision = Path(sys.argv[1]), sys.argv[2]
url = f"https://huggingface.co/api/datasets/Graphcore/GTSQA/tree/{revision}?recursive=true"
files = [f for f in json.load(urllib.request.urlopen(url)) if f["type"] == "file"]

def check(item):
    path = target / item["path"]
    if not path.exists() or path.stat().st_size != item["size"]:
        return f"wrong size or missing: {item['path']}"
    if "lfs" in item:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while block := handle.read(1 << 22):
                digest.update(block)
        if digest.hexdigest() != item["lfs"]["oid"]:
            return f"wrong SHA-256: {item['path']}"

with ThreadPoolExecutor(8) as pool:
    problems = [p for p in pool.map(check, files) if p]
if problems:
    sys.exit("\n".join(problems))
print(f"Checked {len(files)} files, {sum(f['size'] for f in files) / 1e9:.1f} GB")
PY

rm -rf "$TARGET/.cache"
ln -sfn "$TARGET" "$WORKSPACE/datasets/GTSQA"  # where data-inspection/gtsqa_data.py looks
echo "DOWNLOAD OK"
