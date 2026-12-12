# DeepSeek V4.1 Flash on four or eight switched DGX Sparks

This fork starts from Christopher Owen’s [1209 release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1209).
It includes his subsequent [deterministic copy-index correction](https://github.com/christopherowen/spark-ds41f/commit/473ae68a30df4d00a5d06f8515bb3767e3719c68)
and an [experimental TP8 profile](experiments/2026-12-13-tp8-scaling/candidate.json).
Upstream performance tables describe the upstream images. Qualify this build on
your own hardware before relying on it.

## Choose the layout

| Workload | Layout | What to measure |
| --- | --- | --- |
| Independent queues or parallel documents | Two independent `tp4-switched` engines on disjoint groups of four | Aggregate throughput and each request’s time to first token |
| One interactive stream or one large document | One `tp8-switched` engine with the experimental profile | Time to first token, generated tokens per second and output quality |

**Two replicas.** Use two separate checkouts of the original 1209 release with its
stock image. Give each head its own `config/nodes-switched.local.json` with ranks
0–3, its own head address and a disjoint set of workers. Check the listener and
site settings on each head. The upstream profile listens on all interfaces by
default. Check each checkout and follow the [upstream launch procedure](docs/setup.md#7-first-start)
with the same shape selected. On each test head, check the site selection
and set it to `tp4-switched` before syncing so remote checks resolve the same shape.

```sh
bin/spark site shape tp4-switched --apply
bin/spark --shape tp4-switched --cluster-config config/cluster.json doctor
```

Keep each group on a single switch where possible.
Send each complete request to one replica and keep follow-up turns there for cache
reuse. Each replica has its own KV cache. The fork provides no request router.

**One TP8 engine.** Place ranks 0–3 on one switch and 4–7 on the other when
the fabric spans two switches. Each group exchanges the first output projection’s values and
scales during eligible prefill steps. All eight ranks still participate in the model. Use one image and
one profile across the group. A partial rollout can desynchronize collectives.

## What changes on TP8

- The BF16 all-reduce dispatch cutoff is 160 KiB. Larger eligible reductions use rank-ordered reduce-scatter and all-gather.
- Encoder prefill can pair head groups and split query rows while retaining eight-way KV writes. The expert path can overlap output projection with two exchanges of smaller panels. Both paths check their first eligible invocation against the original implementation.
- The 33,216-token batch budget reserves 192 decode rows, leaving 33,024 for prefill. A 32K prompt plus a small tail fits in one chunk. The entire tokenized prompt, including the chat template, counts toward this boundary.
- The profile keeps vision enabled, serves the stock model on loopback and requests six compilation workers. During cold compilation the serving thread can use the container CPU set before returning to its pinned CPUs.
- Packed reductions and compact expert output stay off in this profile.

The candidate uses **12 GiB of KV cache per rank**, compared with 25.5 GiB
in stock TP8. The configured context limit does not establish how many full
contexts fit at once. Measure capacity and memory headroom with your intended
context lengths and concurrency. Treat a full-size KV pool as a separate
configuration requiring a fresh startup and load test.

## Prepare the candidate

From the repository root, use a clean checkout of the published branch specified
in [candidate.json](experiments/2026-12-13-tp8-scaling/candidate.json).
Follow [host and fabric setup](docs/setup.md) for switched Sparks, the pinned
checkpoint and the local `config/nodes-switched8.local.json` map. The candidate
inherits the release’s 64 KiB kernel and memory-saver settings. Check that the
controller and every rank have the intended fork as `origin`. Review any
`deployment.repository`, `deployment.branch` and `deployment.path` overrides in
`config/site.json` because they take precedence over the candidate.

For a controller-only check on a disposable clone, run
`python3 scripts/example_site.py` to supply example maps. Never launch with
those addresses. The first configuration check may fetch the pinned SparkNet
topology. Use Python 3.12 or later. Install CPU PyTorch to run all compact,
packed and paired-layout checks. The kernel and copy-index GPU tests require
the [in-image test environment](docs/testing.md).

```sh
experiment=experiments/2026-12-13-tp8-scaling
profile="$experiment/candidate.json"
"$experiment/build.sh" --check
bin/spark --cluster-config "$profile" doctor
python3 -B -m unittest discover -s tests -p 'test_tp8*.py'
python3 -B -m unittest discover -s packages/spark_ds41/tests/models -p 'test_paired_prefill.py'
python3 -B -m unittest discover -s packages/spark_ds41/tests/models -p 'test_moe_panels.py'
```

The [build helper](experiments/2026-12-13-tp8-scaling/build.sh) checks the
committed package against the candidate without Docker in `--check` mode.
For the actual build, use an idle Linux ARM64 host with Docker Buildx and a
**local, smoke-tested** `spark-ds41f:1209` parent. If needed, build that parent in
a separate checkout of the original release tag using its [image guide](docker/README.md).
The [candidate Dockerfile](experiments/2026-12-13-tp8-scaling/Dockerfile)
installs a separate wheel over that parent. If your local parent has a different
tag, set `BASE_IMAGE` to that tag. The architecture and release source labels
must still match. Keep the stock tag for rollback.

```sh
experiments/2026-12-13-tp8-scaling/build.sh
```

## Launch on an idle eight-node group

Make the resulting image available on the head. Run the following commands
there, from the same published commit and with the real node map. Inspect the
sync plan before applying it. Sync checks out that commit on the selected
nodes and distributes the image. Verify the ordered layers, runtime configuration,
source labels and revision. Docker image IDs can differ across storage backends
even for [identical content](docs/setup.md#6-image).

```sh
profile=experiments/2026-12-13-tp8-scaling/candidate.json
bin/spark --cluster-config "$profile" cluster sync
bin/spark --cluster-config "$profile" cluster sync --apply
bin/spark --cluster-config "$profile" cluster start
```

Inspect the live and planned shapes, memory guards, node list and host actions.
Resolve any preflight failures first. After confirming that all ranks are available,
start them together.

```sh
bin/spark --cluster-config "$profile" cluster start --apply
bin/spark --cluster-config "$profile" doctor --live
```

Verify [a text request](docs/setup.md#8-verify) and an image request on the
head. Exercise a fresh text prompt over 8,192 tokens with no concurrent decode.
Check rank 0 for `TP8 paired prefill bitwise match` and
`TP8 expert panels bitwise match` lines. All ranks run the checks but only
rank 0 logs success. Inspect all ranks for errors. Exclude startup and first-use
checks from throughput timings.

## Screen and qualify

Run the pinned Sonar client on the head. Supply the loopback URL explicitly
because `bench` otherwise targets the management address. Start with a short
matrix, then save a full matrix on each of two separate boots.

```sh
profile=experiments/2026-12-13-tp8-scaling/candidate.json
url=http://127.0.0.1:8000
bin/spark --cluster-config "$profile" bench --url "$url" --compare none \
  --suites quality,decode,prefill,prefix --concurrency 1,16,32 \
  --prefill-sizes 16384,32768,35840 --prefill-text source
python3 scripts/sonar_determinism.py "$url" --tokens 192 --long-lines 700 --wide
bin/spark --cluster-config "$profile" bench --url "$url" --compare none --full
```

`--compare none` records a run without assuming any release reference applies.
Retain each run’s command, image identity, raw results and failures. For an
explicit comparison, pass a matched `bench.json` to `--compare`. Follow the
[switched qualification guide](docs/switched-qualification.md) for repeat boots
and sustained workloads. Sonar’s named `screen` and `release` suites include an
engine grid that requires a separate [development profile](docs/release-benchmark.md#arms).
The candidate leaves development RPC disabled.

- Separate the first compilation from a restart with warm compiler caches.
  For cold prefill, use distinct documents and verify zero cached prompt tokens.
  For hot follow-ups, record the cached count and new input length separately.
  Include prompts on both sides of the chunk boundary and a representative long
  context. A short screen cannot establish sustained performance at full load.
- Compare fixed prompts and greedy answers at the same tensor-parallel width
  first. Changing the width can change completions, including arithmetic answers.
  Check quality on representative tasks before switching traffic.
- For replicas, distinguish fixed total concurrency from doubled demand. Compare
  the same pair of cold documents on one engine and on both engines. Synchronize
  the clients and verify that their requests overlap. Divide total prompt tokens
  by elapsed time from first dispatch to the last one-token reply. For decode,
  divide generated tokens by elapsed time through the final reply. Include the
  drain even if one replica finishes earlier.

## Roll back

Stop the candidate with its original profile on the head. Inspect the stop plan
before applying it.

```sh
profile=experiments/2026-12-13-tp8-scaling/candidate.json
bin/spark --cluster-config "$profile" cluster stop
bin/spark --cluster-config "$profile" cluster stop --apply
```

Keep the logs. Restore the original release checkout, site settings, image and
node map on the whole group. Follow [upstream restart and verification](docs/setup.md#7-first-start).
A stopped container is retained for inspection. Review that container before
using the upstream replacement option.
