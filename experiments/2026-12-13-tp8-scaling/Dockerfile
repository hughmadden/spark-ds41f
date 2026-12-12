# Extend an existing local 1209 image with the standalone runtime package.
ARG BASE_IMAGE=spark-ds41f:1209
FROM ${BASE_IMAGE}
ARG TREE
ARG COMMIT
COPY . /opt/spark-ds41f/candidate/spark_ds41/
RUN --network=none set -eu; \
    test -n "$COMMIT" && test -n "$TREE"; \
    python3 -m pip install --no-index --no-deps --no-build-isolation --no-cache-dir \
        --force-reinstall /opt/spark-ds41f/candidate/spark_ds41; \
    python3 - <<'PY'
from pathlib import Path
import spark_ds41
from spark_ds41.tilelang import moe_panels, paired_prefill

root = Path("/opt/spark-ds41f/candidate/spark_ds41/spark_ds41")
installed = Path(spark_ds41.__file__).resolve().parent
if installed == root:
    raise SystemExit("Expected an installed wheel")
for source in root.rglob("*.py"):
    if source.read_bytes() != (installed / source.relative_to(root)).read_bytes():
        raise SystemExit(f"wheel mismatch: {source}")
print("Verified installed package", installed)
PY
LABEL org.opencontainers.image.revision="${COMMIT}" \
      local.spark-ds41f.spark_ds41.tree="${TREE}"
