# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for runtime observation providers (stdlib unittest)."""
from __future__ import annotations

import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from qfit.runtimes import BasaltProvider, RuntimeInstance, RuntimeRegistry
from qfit.runtimes.basalt import metric, read_pack
from qfit.runtimes.llamacpp import (LlamaCppProvider, arg_value, arg_values,
                                    connect_host, file_parts, format_params, int_arg)
from qfit.runtimes.ollama import OllamaRuntimeProvider, expired, weights_on_disk
from qfit.runtimes.proc import mapped_files
from qfit.runtimes.speed import SpeedMeter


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


class SpeedTests(unittest.TestCase):
    """The counters are what an ollama 27B runner really answered."""

    def setUp(self):
        self.now = 0.0
        self.meter = SpeedMeter(clock=lambda: self.now)

    def look(self, at, task, decoded, read=58258, ctx=94902, busy=True, server=1):
        self.now = at
        return self.meter.read(server, [{
            "id": 0, "id_task": task, "is_processing": busy, "n_prompt_tokens": ctx,
            "n_prompt_tokens_processed": read, "next_token": [{"n_decoded": decoded}]}])

    def test_speed_is_the_difference_between_two_looks(self):
        self.assertEqual(self.look(0, 7, 4495), {"phase": "writing", "ctx_used": 94902})
        self.assertEqual(self.look(2, 7, 4629)["tok_s"], 67.0)

    def test_only_the_present_counts(self):
        self.look(0, 7, 100)
        self.assertNotIn("tok_s", self.look(60, 7, 4000))       # nobody looked for a minute
        self.assertEqual(self.look(62, 7, 4100)["tok_s"], 50.0)

    def test_reading_and_the_next_request_start_over(self):
        self.look(0, 7, 7190)
        self.assertEqual(self.look(1, 8, 0, read=512), {"phase": "reading the prompt", "ctx_used": 94902})
        self.assertEqual(self.look(2, 8, 0, read=1155)["tok_s"], 643.0)
        self.assertNotIn("tok_s", self.look(3, 8, 29, read=1159))

    def test_idle_and_strange_answers_are_quiet(self):
        self.assertEqual(self.look(0, 7, 0, busy=False), {})
        for bad in (None, {}, ["bad"], [{"is_processing": True, "next_token": []}][:0]):
            self.assertEqual(self.meter.read(1, bad), {})

    def test_ollama_asks_its_runner(self):
        client = type("C", (), {"ps": lambda self: [], "base_url": "http://ollama"})()
        prov = OllamaRuntimeProvider(client)
        slots = [{"id": 0, "id_task": 1, "is_processing": True, "next_token": [{"n_decoded": 5}]}]
        reply = type("R", (), {"status_code": 200, "json": lambda self: slots})()
        with patch("qfit.runtimes.ollama.cmdline", return_value=["llama-server", "--port", "33213"]), \
             patch.object(prov._http, "get", return_value=reply) as get:
            self.assertEqual(prov._live([42])["phase"], "writing")
        get.assert_called_once_with("http://127.0.0.1:33213/slots")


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


class OnDiskTests(unittest.TestCase):
    """Weights in neither VRAM nor RAM. The numbers are measured ones."""
    KIB = 1024 ** 2

    def test_smaps_counts_only_the_model_file(self):
        with tempfile.TemporaryDirectory() as d:
            model = Path(d) / "my model.gguf"
            model.touch()
            (Path(d) / "7").mkdir()
            (Path(d) / "7" / "smaps").write_text(
                f"7f00-7f10 r--s 00001000 00:2a 99    {model.resolve()}\nSize:   13750312 kB\nRss:    208 kB\n"
                "Pss:    104 kB\nVmFlags: rd sh\n7f20-7f30 r-xp 00000000 00:2a 5     /usr/lib/libcuda.so\n"
                "Size:   5000 kB\nRss:    5000 kB\n7f40-7f50 rw-p 00000000 00:00 0 \nSize:   9000 kB\nRss:    9000 kB\n")
            with patch("qfit.runtimes.proc.PROC", Path(d)):
                self.assertEqual(mapped_files(7, {str(model)}), {"size_kib": 13750312, "rss_kib": 208})
                self.assertEqual(mapped_files(7, {"/other.gguf"}), {"size_kib": 0, "rss_kib": 0})
                self.assertIsNone(mapped_files(8, {str(model)}))

    def test_file_parts(self):
        self.assertEqual(file_parts("/m/x.gguf"), ["/m/x.gguf"])
        self.assertEqual(file_parts("/m/x-00001-of-00003.gguf"),
                         [f"/m/x-0000{i}-of-00003.gguf" for i in (1, 2, 3)])

    def test_ollama_estimate(self):
        qwen4 = {"weights_gb": 33.59, "cpu_weights_gb": 13.38}
        self.assertAlmostEqual(weights_on_disk(qwen4, 1.0, 0.34), 13.27)
        # layers offloaded to the CPU are read into RAM: nothing left on the disk
        bielik = {"weights_gb": 6.26, "cpu_weights_gb": 0.069}
        self.assertEqual(weights_on_disk(bielik, 3.367 / 6.849, 3.39), 0.0)
        self.assertEqual(weights_on_disk({"weights_gb": 2.46, "cpu_weights_gb": 0}, 1.3 / 2.935, 1.94), 0.0)

    def _llama(self, mapped, rss, vram, file):
        with patch("qfit.runtimes.llamacpp.mapped_files",
                   return_value={"size_kib": mapped * self.KIB, "rss_kib": rss * self.KIB}):
            parts, est = LlamaCppProvider()._on_disk({"pid": 1}, ["/m"], file, vram, {})
        return round(parts["weights"], 2), est

    def test_llamacpp_mapped_minus_resident(self):
        self.assertEqual(self._llama(13.38, 0.0, 20.8, 33.6), (13.38, False))
        self.assertEqual(self._llama(0, 0, 20.0, 20.0), (0, False))
        # one range over the whole file: 40 GiB of it are on the GPUs
        self.assertEqual(self._llama(100, 30, 40, 100), (30, True))

    def _pack(self, path, sections):
        head, body, at = bytearray(4096), b"", 4096
        head[:16] = struct.pack("<8sII", b"BASALTMF", 3, len(sections))
        for i, (name, data) in enumerate(sections.items()):
            size = data if isinstance(data, int) else len(data)
            head[64 + 128 * i:64 + 128 * i + 80] = struct.pack("<64sQQ", name.encode(), at + len(body), size)
            body += b"" if isinstance(data, int) else data
        Path(path).write_bytes(head + body)

    def test_basalt_table_and_spilled_experts(self):
        gib = 1024 ** 3
        prom = ('# TYPE basalt_experts gauge\nbasalt_experts_spilled{model="DS"} 6400\n'
                'basalt_experts_spilled_bytes{model="DS"} 74602905600\nbasalt_experts{model="DS"} 15360\n')
        self.assertEqual(metric(prom, "basalt_experts"), 15360)
        self.assertIsNone(metric(prom, "basalt_expert"))
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/m.basalt"
            self._pack(path, {"meta": b"{}", "experts": 96 * gib, "engram": 150 * gib})
            prov, p = BasaltProvider(), {"pid": 11, "front_pid": 10, "engine_cmdline": ["basalt", "--serve"]}
            look = lambda p, text: prov._on_disk(p, [path], 250, 44, {"metrics": text})
            self.assertEqual(look(p, prom), ({"n-gram table": 150, "experts": 40}, True))
            in_ram = {**p, "engine_cmdline": ["basalt", "--ple-io", "ram"]}
            self.assertEqual(look(in_ram, prom), ({"experts": 40}, True))
            self.assertEqual(look(p, "basalt_experts 15360\n"), ({"n-gram table": 150}, False))
            self.assertEqual(look(p, ""), (None, False))                     # server doesn't tell
            self.assertEqual(look({**p, "front_pid": 11}, prom), (None, False))    # no engine
            # qwen4exp packs keep the table among the plain tensors
            self._pack(path, {"meta": json.dumps({"tensors": {"per_layer_token_embd.weight": {"bytes": 7}}}).encode()})
            self.assertEqual(read_pack(path), {"experts": 0, "ngram": 7, "parts": 0})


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
