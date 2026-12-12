# TP8 prefill and decode integration

[Base](base.json) · [Launch profile](candidate.json) · [Results](results.json) · [Decision](decision.md)

This is an integration build for the 1209 switched eight-rank shape. It combines
a lower all-reduce dispatch cutoff, paired query projections, split expert output
and a prefill budget aligned to the KV block size. The profile also changes
compilation, available KV memory and the served aliases. Attribution needs a
separate control for each variable. Start with the [image-preserving dispatch
experiment](../2026-12-13-tp8-dispatch/README.md).

## Hypothesis and gates

The prefill hypothesis is that pairing head groups reduces idle work and that
exchanging a completed output panel while computing the next one reduces
the critical path. Both must retain the original rank order and BF16 rounding.
Test each independently before measuring the interaction.

1. Hold the model, image, dispatch cutoff, prefill budget, KV capacity, JIT
   settings, vision and physical rank order fixed. Use the same warmed image
   with both feature flags off as control. Enable each feature alone, then both.
   Compare cold prompts of 16K, 32K, 35K and 256K tokens with zero prefix hits.
2. Require first-use bitwise comparisons on eligible layers and a matching
   same-width Sonar determinism gate, including logprobs. Reject mismatches,
   memory guard violations, swap growth, preemptions and request errors.
3. Follow the [screening instructions](../../SCALING.md#screen-and-qualify).
   Keep both independent boots per configuration and the control pair.
   Compare the paired 32K input rate against both repeat margins. Check that
   any improvement survives the off-boundary sizes and leaves decode and
   time to first token without a reproducible regression. Test the larger
   batch budget separately before attributing any boundary gain to kernels.

## Reproduce the component checks

Use the [tested commit](https://github.com/hughmadden/spark-ds41f/commit/591f4433ca50d93b2191109a486d8a6ae97faf87)
for the image build. The receipts here describe one GB10, with no model server
or network peers. Run from a clean checkout with Python 3.12 and the pinned
[bench dependencies](../../requirements/bench-client.txt). Use example maps
only in a disposable controller test checkout.

```sh
d=experiments/2026-12-13-tp8-scaling
python3 scripts/example_site.py
bin/spark --cluster-config "$d/candidate.json" doctor
python3 -B -m unittest discover -s tests -p 'test_*.py'
python3 -B scripts/render_docs.py --check
"$d/build.sh" --check
```

For classification, set `VLLM` to the prepared vLLM Git repository corresponding
to [base.json](base.json). The selection check counts files, not executed tests.

```sh
python3 -B scripts/release_tests.py check "$VLLM" \
  de7cf7f8cb5dc47d2e65207e0fabbe2c8f0d73b3 \
  ebbddec2e825bbb16a92e1c04425d42d3c0741bc config/release-tests.json
```

Build from a verified local 1209 parent as described in the [guide](../../SCALING.md#prepare-the-candidate).
The following commands assume CDI and an idle GB10. The example node maps are
unused by these isolated tests.

```bash
image=spark-ds41f:1209-scaling-7e25982f7155
run_package_checks() {
    docker run --rm --network=none --pull=never --device=nvidia.com/gpu=all \
        --memory=30g --memory-swap=30g --shm-size=2g --entrypoint=python3 \
        --workdir=/opt/spark-ds41f/candidate/spark_ds41 \
        --env HF_HUB_OFFLINE=1 --env TILELANG_COMPILE_WORKERS=6 --env MAX_JOBS=6 \
        "$image" -B -m pytest -p no:cacheprovider -q -rfEs --tb=short --durations=5 "$@"
}
moe=tests/kernels/moe/test_deepseek_v41_tilelang_moe.py
run_package_checks tests/kernels/test_prepare_memory_awareness.py \
    tests/models/test_moe_panels.py tests/models/test_paired_prefill.py \
    "$moe::test_tp8_panel_down_and_folded_combine" "$moe::test_tp8_compact_moe_bits" \
    tests/v1/spec_decode/test_copy_drafts.py::test_copy_index_does_not_depend_on_insertion_order
run_package_checks tests/models/test_deepseek_v4_1_sp_prefill.py \
    tests/models/test_deepseek_v41_sp_project_reduce_scatter.py
docker run --rm --network=none --pull=never --device=nvidia.com/gpu=all \
    --memory=24g --memory-swap=24g --shm-size=2g --entrypoint=python3 \
    --mount "type=bind,src=$PWD/tests,dst=/suite/tests,readonly" \
    --mount "type=bind,src=$PWD/packages/spark_ds41,dst=/suite/packages/spark_ds41,readonly" \
    --workdir=/suite --env VLLM_DS41_TP8_MOE_PANELS=2 --env OMP_NUM_THREADS=1 \
    "$image" -B -m unittest discover -s tests -p 'test_tp8_[cp]*.py' -v
```

The controller summary omits unrelated host output. The other files under
[runs](runs/) are the test runners’ output. The first in-image retry used a
pattern that also selected the host profile suite without the controller
package mounted. Its [import failure](runs/torch-selection-error.txt) is kept.
The narrower command above ran the [six PyTorch tests](runs/torch.txt).
