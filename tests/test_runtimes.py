"""Unit tests for runtime observation providers (stdlib unittest)."""
from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from qfit.runtimes import BasaltProvider, RuntimeInstance, RuntimeRegistry
from qfit.runtimes.llamacpp import (LlamaCppProvider, arg_value, arg_values,
                                    connect_host, format_params, int_arg)
from qfit.runtimes.ollama import OllamaRuntimeProvider, expired


class ParseTests(unittest.TestCase):
    def test_arg_value_split_and_equals(self):
        args = ["llama-server", "--model", "/x.gguf", "--port=8091", "-c", "4096"]
        self.assertEqual(arg_value(args, "--model", "-m"), "/x.gguf")
        self.assertEqual(arg_value(args, "--port"), "8091")
        self.assertEqual(int_arg(args, "--ctx-size", "-c"), 4096)
        self.assertEqual(arg_value(args, "--missing", default="d"), "d")
        both = ["--override-tensor", "a=CPU", "--override-tensor=b=CUDA0"]
        self.assertEqual(arg_values(both, "--override-tensor", "-ot"), ["a=CPU", "b=CUDA0"])

    def test_connect_host_wildcards(self):
        self.assertEqual(connect_host("0.0.0.0"), "127.0.0.1")
        self.assertEqual(connect_host(""), "127.0.0.1")
        self.assertEqual(connect_host("::"), "127.0.0.1")
        self.assertEqual(connect_host("127.0.0.1"), "127.0.0.1")

    def test_format_params(self):
        self.assertEqual(format_params(1_100_048_384), "1.1B")
        self.assertEqual(format_params(361_820_000), "361.8M")
        self.assertEqual(format_params(0), "")

    def test_expired(self):
        now = time.time()
        self.assertTrue(expired("2000-01-01T00:00:00+00:00", now))
        self.assertFalse(expired("2999-01-01T00:00:00+00:00", now))
        self.assertFalse(expired(None, now))
        self.assertFalse(expired("not-a-date", now))


class OllamaAttributionTests(unittest.TestCase):
    def test_foreign_llama_server_same_blob_is_not_attributed(self):
        ps = [{"name": "tinyllama:latest", "size": 100, "size_vram": 100}]
        layers = [{"mediaType": "application/vnd.ollama.image.model",
                   "digest": "sha256:abc", "size": 100}]
        rows = [
            {"pid": 200, "index": 0, "gib": 1.0, "blob": "sha256-abc"},  # foreign
            {"pid": 201, "index": 1, "gib": 2.0, "blob": "sha256-abc"},  # ollama
        ]
        client = type("C", (), {"ps": lambda self: ps, "base_url": "http://ollama"})()
        prov = OllamaRuntimeProvider(client, models_dir="/models")
        with patch("qfit.runtimes.ollama.runner_procs", return_value=rows), \
             patch("qfit.runtimes.ollama.is_ollama_runner", lambda pid: pid == 201), \
             patch("qfit.runtimes.ollama.gguf.local_manifest_layers", return_value=layers):
            got = prov.runner_by_model(ps)
        self.assertEqual(got, {"tinyllama:latest": {1: 2.0}})

    def test_runner_memory_is_measured_per_pid_not_per_gpu_row(self):
        ps = [{"name": "tinyllama:latest", "size": 100, "size_vram": 100}]
        layers = [{"mediaType": "application/vnd.ollama.image.model",
                   "digest": "sha256:abc", "size": 100}]
        # same pid appears once per GPU; host memory must count only once
        rows = [
            {"pid": 201, "index": 0, "gib": 1.0, "blob": "sha256-abc"},
            {"pid": 201, "index": 1, "gib": 1.0, "blob": "sha256-abc"},
        ]
        client = type("C", (), {"ps": lambda self: ps, "base_url": "http://ollama"})()
        prov = OllamaRuntimeProvider(client, models_dir="/models")
        with patch("qfit.runtimes.ollama.runner_procs", return_value=rows), \
             patch("qfit.runtimes.ollama.is_ollama_runner", lambda pid: True), \
             patch("qfit.runtimes.ollama.gguf.local_manifest_layers", return_value=layers), \
             patch("qfit.runtimes.ollama.memory_info",
                   return_value={"rss_kib": 1024 * 1024, "pss_kib": 512 * 1024}):
            got = prov.runner_memory_by_model(ps)
        row = got["tinyllama:latest"]
        self.assertAlmostEqual(row["rss"], 1.0)
        self.assertAlmostEqual(row["pss"], 0.5)
        self.assertEqual(row["pids"], {201})

    def test_expired_ps_row_becomes_stopping_and_not_unloadable(self):
        ps = [{"name": "m:latest", "size": 1024**3, "size_vram": 1024**3,
               "expires_at": "2000-01-01T00:00:00+00:00", "details": {}}]
        client = type("C", (), {"ps": lambda self: ps, "base_url": "http://ollama"})()
        prov = OllamaRuntimeProvider(client)
        with patch("qfit.runtimes.ollama.runner_procs", return_value=[]):
            rows = prov.instances()
        self.assertEqual(rows[0].status, "stopping")
        self.assertFalse(rows[0].can_unload)


class LlamaCppTests(unittest.TestCase):
    def _proc(self):
        return {"pid": 4242, "state": "S", "cmdline": [
            "llama-server", "--model", "/models/x.gguf", "--alias", "x-test",
            "--host", "0.0.0.0", "--port", "8091", "--ctx-size", "8192",
            "--parallel", "2", "--override-tensor", "per_layer_token_embd.weight=CPU"]}

    def _probe(self, health_status=200):
        return {
            "health_status": health_status,
            "health": {},
            "props": {"model_path": "/models/x.gguf", "model_alias": "x-test",
                      "total_slots": 2, "model_ftype": "Q4_0",
                      "default_generation_settings": {"n_ctx": 8192}},
            "models": {"data": [{"id": "x-test", "meta": {
                "n_params": 1_100_048_384, "size": 635990016}}]},
            "slots": [{"n_ctx": 8192, "is_processing": True},
                      {"n_ctx": 8192, "is_processing": False}],
        }

    def test_instance_normalizes_process_probe_and_memory(self):
        prov = LlamaCppProvider()
        gpu_rows = [{"pid": 4242, "index": 0, "gib": 1.5, "blob": "x.gguf"},
                    {"pid": 4242, "index": 1, "gib": 0.5, "blob": "x.gguf"}]
        with patch.object(prov, "_probe", return_value=self._probe()), \
             patch.object(prov, "_gguf_meta", return_value={
                 "general.architecture": "llama",
                 "general.parameter_count": 1_100_048_384}), \
             patch("qfit.runtimes.llamacpp.memory_info",
                   return_value={"rss_kib": 512 * 1024, "pss_kib": 384 * 1024}):
            row = prov._instance(self._proc(), gpu_rows)
        self.assertEqual(row.key, "llama.cpp:x-test@8091")
        self.assertEqual(row.status, "ready")
        self.assertEqual(row.endpoint, "http://127.0.0.1:8091")
        self.assertEqual(row.context_length, 8192)
        self.assertEqual(row.total_slots, 2)
        self.assertEqual(row.processing, 1)
        self.assertEqual(row.vram_per_gpu, {0: 1.5, 1: 0.5})
        self.assertAlmostEqual(row.ram_gb, 0.375)
        self.assertAlmostEqual(row.size_gb, 2.375)
        self.assertTrue(row.meta["cpu_moe"])
        self.assertFalse(row.can_unload)

    def test_health_503_means_loading(self):
        prov = LlamaCppProvider()
        with patch.object(prov, "_probe", return_value=self._probe(503)), \
             patch.object(prov, "_gguf_meta", return_value={}), \
             patch("qfit.runtimes.llamacpp.memory_info",
                   return_value={"rss_kib": 0, "pss_kib": 0}):
            row = prov._instance(self._proc(), [])
        self.assertEqual(row.status, "loading")

    def test_rss_is_the_host_memory_fallback_when_pss_is_unreadable(self):
        prov = LlamaCppProvider()
        with patch.object(prov, "_probe", return_value=self._probe()), \
             patch.object(prov, "_gguf_meta", return_value={}), \
             patch("qfit.runtimes.llamacpp.memory_info",
                   return_value={"rss_kib": 512 * 1024, "pss_kib": 0}):
            row = prov._instance(self._proc(), [])
        self.assertAlmostEqual(row.ram_gb, 0.5)
        self.assertAlmostEqual(row.ram_rss_gb, 0.5)

    def test_one_bad_server_does_not_hide_the_others(self):
        prov = LlamaCppProvider()
        procs = [self._proc(), {**self._proc(), "pid": 4343}]
        def build(p, rows):
            if p["pid"] == 4242:
                raise RuntimeError("bad probe")
            row = RuntimeInstance(key="llama.cpp:ok@8092", provider="llama.cpp", name="ok")
            return row
        with patch.object(prov, "_servers", return_value=procs), \
             patch.object(prov, "_instance", side_effect=build), \
             patch("qfit.runtimes.llamacpp.runner_procs", return_value=[]):
            rows = prov.instances()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0].status, "unreachable")
        self.assertEqual(rows[1].name, "ok")

    def test_probe_uses_cmdline_api_key_only_for_http_auth(self):
        prov = LlamaCppProvider()
        calls = []
        def fake_get(url, headers=None):
            calls.append((url, headers or {}))
            return 200, {}
        with patch.object(prov, "_get_json", side_effect=fake_get):
            prov._probe("http://127.0.0.1:8091", "secret")
        self.assertTrue(calls)
        self.assertTrue(all(h.get("Authorization") == "Bearer secret"
                            for _url, h in calls))

    def test_malformed_slots_do_not_break_context_probe(self):
        prov = LlamaCppProvider()
        probe = self._probe()
        probe["slots"] = ["bad"]
        with patch.object(prov, "_probe", return_value=probe), \
             patch.object(prov, "_gguf_meta", return_value={}), \
             patch("qfit.runtimes.llamacpp.memory_info",
                   return_value={"rss_kib": 0, "pss_kib": 0}):
            row = prov._instance(self._proc(), [])
        self.assertEqual(row.context_length, 8192)


class BasaltTests(unittest.TestCase):
    FRONT = {"pid": 10, "ppid": 1, "comm": "python", "state": "S", "exe": "/v/bin/python", "cmdline": [
        "/v/bin/python", "-m", "serve.server", "--engine-bin", "/b/bin/basalt", "--model",
        "/m/DS-1.750bpw-v2.basalt", "--host", "127.0.0.1", "--port", "8085", "--max-context", "65536"]}
    ENGINE = {"pid": 11, "ppid": 10, "comm": "basalt", "state": "S", "exe": "/b/bin/basalt",
              "cmdline": ["/b/bin/basalt", "--serve", "--model", "/m/DS-1.750bpw-v2.basalt"]}
    OTHER = {"pid": 12, "ppid": 1, "comm": "bash", "state": "S", "exe": "/bin/bash",
             "cmdline": ["bash", "serve-basalt.sh"]}

    def _rows(self, procs, probe):
        prov = BasaltProvider()
        gpu = [{"pid": 11, "index": 0, "gib": 21.0, "blob": ""}, {"pid": 11, "index": 1, "gib": 23.0, "blob": ""}]
        mem = lambda pid: {"rss_kib": (46 if pid == 11 else 0.1) * 1024 ** 2, "pss_kib": 0}
        with patch("qfit.runtimes.basalt.scan_processes", return_value=procs), \
             patch("qfit.runtimes.llamacpp.runner_procs", return_value=gpu), \
             patch("qfit.runtimes.llamacpp.memory_info", side_effect=mem), \
             patch.object(prov, "_probe", return_value=probe) as p:
            return prov.instances(), p

    def test_front_end_and_engine_are_one_server(self):
        rows, probe = self._rows([self.OTHER, self.ENGINE, self.FRONT], {
            "health_status": 200, "props": {"model_alias": "DS", "total_slots": 1,
            "model_path": "/m/DS-1.750bpw-v2.basalt"}, "models": {}, "slots": [
                {"n_ctx": 65536, "is_processing": True, "tok_s": 33.9, "ctx_used": 554, "request_state": "thinking"}]})
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(probe.call_args[0][0], "http://127.0.0.1:8085")
        self.assertEqual((r.key, r.provider, r.status, r.pid, r.pids), ("basalt:DS@8085", "basalt", "ready", 11, [10, 11]))
        self.assertEqual((r.vram_gb, r.ram_gb, r.context_length, r.quant), (44.0, 46.0, 65536, "1.75-bit"))
        self.assertEqual((r.meta["tok_s"], r.meta["phase"], r.processing), (33.9, "thinking", 1))

    def test_front_end_without_an_engine(self):
        rows, _ = self._rows([self.FRONT], {"health_status": 503, "props": None, "models": None, "slots": None})
        self.assertEqual((rows[0].status, rows[0].name, rows[0].context_length), ("loading", "DS-1.750bpw-v2", 65536))
        rows, _ = self._rows([self.FRONT], {"health_status": 200, "props": {}, "models": {}, "slots": []})
        self.assertEqual((rows[0].status, rows[0].detail), ("ready", "no model loaded"))


class RegistryTests(unittest.TestCase):
    def test_provider_failure_is_isolated(self):
        class Good:
            name = "good"
            def instances(self):
                return [RuntimeInstance(key="good:x", provider="good", name="x")]
        class Bad:
            name = "bad"
            def instances(self):
                raise RuntimeError("boom")
        snap = RuntimeRegistry([Good(), Bad()]).snapshot(max_age=0)
        self.assertEqual(len(snap["instances"]), 1)
        reports = {r["name"]: r for r in snap["providers"]}
        self.assertTrue(reports["good"]["up"])
        self.assertFalse(reports["bad"]["up"])
        self.assertIn("boom", reports["bad"]["error"])


if __name__ == "__main__":
    unittest.main()
