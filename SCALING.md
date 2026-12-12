# DeepSeek V4.1 Flash on four or eight switched DGX Sparks

This fork starts from Christopher Owen’s [1209 release](https://github.com/christopherowen/spark-ds41f/releases/tag/spark-ds41f-1209).
It includes his subsequent [deterministic copy-index correction](https://github.com/christopherowen/spark-ds41f/commit/473ae68a30df4d00a5d06f8515bb3767e3719c68)
and an experimental TP8 runtime. Upstream performance tables describe the upstream images.
The fork profile needs separate qualification on your hardware.

## Choose the layout

| Workload | Layout | What to measure |
| --- | --- | --- |
| Independent queues or parallel documents | Two independent `tp4-switched` engines on disjoint groups of four, each local to a switch where possible | Aggregate throughput and each request’s time to first token |
| One interactive stream or a single large document | One engine on eight switched Sparks with the [TP8 profile](config/tp8-scaling.json) | Time to first token, generated tokens per second and output quality |

Each four-rank replica can use the unmodified 1209 image and its own node map.
Run one controller per group. Send each complete request to one replica and keep
follow-up turns there for prefix reuse. The two caches are independent. A single
request will only use the four devices of its assigned replica. No router is included.

For the eight-rank profile, ranks 0–3 and 4–7 exchange query data in separate
groups. Place each group on the same switch when possible. All eight ranks must
use the same image, environment and compatible interconnect. A partial rollout
can cause ranks to enter different collectives.

## What changes on TP8

- SparkNet dispatches reductions above 160 KiB to the rank-ordered reduce-scatter and all-gather path.
- Eligible encoder prefill pairs head groups and splits query rows while retaining eight-way KV writes. The expert path can overlap the output projection with two exchanges of smaller panels. Both paths check their first eligible invocation against the original implementation.
- The batch budget of 33,216 tokens reserves 192 slots for decode. This leaves 33,024 prefill tokens so a 32K prompt plus a small tail can fit in one chunk. The profile sets a conservative 12 GiB KV pool per rank. This reduces cache capacity relative to stock TP8.
- The profile keeps vision, serves the stock model on loopback, and uses six compiler threads for cold kernels. During compilation the serving thread can use its original container CPU set before returning to its pinned CPUs.
- Packed reductions and compact expert output are separate experiments and stay off in this profile.

## Prepare the image

Start from a clean checkout of `codex/spark-ds41f-1209-scaling`. Use a Linux ARM64
build host with Python 3.12 or later, Docker Buildx and a **local, smoke-tested**
`spark-ds41f:1209` image. If needed, build the parent in a separate checkout of the
original release tag using its [image guide](docker/README.md). The stock source
locks in this fork still describe the parent. The fork installs a new
`spark_ds41` wheel in a separate image without rebuilding the parent dependencies.

```sh
docker/build-scaling.sh --check
docker/build-scaling.sh
```

The first command verifies the package in Git against the profile without Docker.
The second checks the parent labels, builds from the committed package alone and
compares installed Python files to source. It refuses to replace an existing tag.
Load the same image on all ranks and verify matching IDs, source labels and
revision before launch. The build helper never contacts the other nodes.

## Check the profile

Follow [upstream setup](README.md) for weights, site cabling and your local
`config/nodes-switched8.local.json`. The following command validates configuration
without starting a server. First use may fetch the pinned SparkNet topology.

```sh
bin/spark --cluster-config config/tp8-scaling.json doctor
```

For an offline example site, use a **disposable checkout** and run
`python3 scripts/example_site.py` first. Never launch with the example addresses.
For a real deployment use the same `--cluster-config config/tp8-scaling.json`
on the upstream cluster commands. Review the launch plan and host settings first.
To revert, stop the experimental engine and return to the original 1209 checkout,
image and site profile on every rank.

## Verify and compare

The following CPU checks use the configured node map. Install CPU PyTorch for the
compact and packed tests, which otherwise skip. The kernel and copy-index GPU
tests require the upstream CUDA test environment.

```sh
python3 -B -m unittest discover -s tests -p 'test_tp8*.py'
python3 -B -m unittest discover -s packages/spark_ds41/tests/models -p 'test_paired_prefill.py'
python3 -B -m unittest discover -s packages/spark_ds41/tests/models -p 'test_moe_panels.py'
```

After startup, verify image input and first-use comparisons on every rank.
Exercise cold prompts above 8K tokens and exclude reference checks from timings.
Compare fixed prompts and greedy answers at the **same** TP width first. Changing
the width can change completions, including arithmetic answers. Verify representative
tasks before switching traffic.

For two replicas, report fixed total concurrency separately from doubled demand.
For paired cold prompts, confirm zero prefix hits and time from first dispatch
to the last one-token reply. Divide the total input token count by that interval.
For decode, use generated tokens across both engines over the same wall-clock
window. Adding individual peak rates can overstate simultaneous throughput.
