#!/usr/bin/env bash
# Build the patched wheel on top of the locally available 1209 serving image.
set -euo pipefail
cd "$(dirname "$0")/../.."
experiment=experiments/2026-12-13-tp8-scaling
base=${BASE_IMAGE:-spark-ds41f:1209}
commit=$(git rev-parse HEAD)
git diff --quiet HEAD -- "$experiment" packages/spark_ds41 || {
    echo "Commit changes to the package and experiment before building." >&2
    exit 1
}
context=$(mktemp -d)
trap 'rm -rf -- "$context"' EXIT
git archive "$commit:packages/spark_ds41" | tar -xf - -C "$context"
tree=$(python3 -B - "$context" "$experiment/candidate.json" <<'PY'
from pathlib import Path
import sys
from spark_ds41f.build import tree_digest
from spark_ds41f.config import read_cluster

digest = tree_digest(Path(sys.argv[1]))
profile = read_cluster(sys.argv[2])
container = profile["container"]
if (container["expected_labels"]["local.spark-ds41f.spark_ds41.tree"] != digest
        or container["image"] != f"spark-ds41f:1209-scaling-{digest[:12]}"):
    raise SystemExit("Package does not match the scaling profile")
print(digest)
PY
)
tag="spark-ds41f:1209-scaling-${tree:0:12}"
echo "Commit $commit, package $tree, image $tag"
if [[ ${1:-} == --check && $# == 1 ]]; then exit 0; fi
if (( $# )); then echo "usage: $0 [--check]" >&2; exit 2; fi
python3 -B - "$base" <<'PY'
import json
import subprocess
import sys
from spark_ds41f.config import read_json

base = read_json("config/cluster.json")["container"]
image, = json.loads(subprocess.check_output(["docker", "image", "inspect", "--", sys.argv[1]]))
labels = image["Config"].get("Labels") or {}
if image["Architecture"] != "arm64" or image["Os"] != "linux":
    raise SystemExit("Expected a linux/arm64 image")
for key, value in base["expected_labels"].items():
    if labels.get(key) != value:
        raise SystemExit(f"Unexpected parent label {key}")
PY
if docker image inspect "$tag" >/dev/null 2>&1; then
    echo "Image already exists: $tag" >&2
    exit 1
fi
docker buildx build --load --network=none --platform linux/arm64 \
    --build-arg "BASE_IMAGE=$base" --build-arg "TREE=$tree" --build-arg "COMMIT=$commit" \
    --tag "$tag" -f "$experiment/Dockerfile" "$context"
