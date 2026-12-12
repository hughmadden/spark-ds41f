"""Check the fork profile without starting Docker or connecting to any hosts."""
from argparse import Namespace
import json
import unittest

from spark_ds41f import config
from spark_ds41f.build import tree_digest


class ScalingProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cluster, cls.nodes, _ = config.configuration(
            Namespace(cluster_config="config/tp8-scaling.json")
        )

    def test_image_identifies_source(self):
        container = self.cluster["container"]
        tree = tree_digest(config.ROOT / "packages/spark_ds41")
        stock = config.read_json("config/cluster.json")["container"]
        expected = dict(stock["expected_labels"])
        expected["local.spark-ds41f.spark_ds41.tree"] = tree
        self.assertEqual(container["expected_labels"], expected)
        self.assertEqual(container["image"], f"spark-ds41f:1209-scaling-{tree[:12]}")
        self.assertNotEqual(container["image"], stock["image"])

    def test_all_ranks(self):
        self.assertEqual(config.served_model_names(self.cluster), ["deepseek-v4.1-flash"])
        self.assertEqual(len(self.nodes["nodes"]), 8)
        for node in self.nodes["nodes"]:
            with self.subTest(rank=node["rank"]):
                cmd = config.rendered_docker_command(self.cluster, node)
                self.assertIn(self.cluster["container"]["image"], cmd)
                for setting in (
                    "DS41_PARALLEL_JIT=1",
                    "TILELANG_PREPARE_EXECUTOR=thread",
                    "TILELANG_COMPILE_WORKERS=6",
                    "SPARKNET_ROCE_ALLREDUCE_DISPATCH_MAX_BYTES=163840",
                    "VLLM_DS41_TP8_PAIRED_PREFILL=1",
                    "VLLM_DS41_TP8_PAIRED_PREFILL_CHECK=first",
                    "VLLM_DS41_TP8_MOE_PANELS=2",
                    "VLLM_DS41_TP8_MOE_PANELS_CHECK=first",
                ):
                    self.assertEqual(cmd.count(setting), 1)
                self.assertNotIn("--language-model-only", cmd)
                self.assertGreater(json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])["image"], 0)
                for flag, value in (
                    ("--host", "127.0.0.1"),
                    ("--max-num-batched-tokens", "33216"),
                    ("--long-prefill-token-threshold", "33024"),
                    ("--kv-cache-memory-bytes", str(12 << 30)),
                ):
                    self.assertEqual(cmd.count(flag), 1)
                    self.assertEqual(cmd[cmd.index(flag) + 1], value)
