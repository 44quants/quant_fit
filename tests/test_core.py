# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Core tests — no ollama, no GPU needed. python -m unittest tests/test_core.py"""
from __future__ import annotations

import asyncio
import os
import re
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from qfit import config, hw, resolve, sizing, verify
from qfit.server import Bus, create_app

LLAMA = dict(name="llama", arch="llama", weights_gb=4.6, layers=32, attn_layers=32,
             kv_heads=8, head_dim=128, emb=4096, ctx_native=131072)


def machine(*free):
    return hw.Hardware(gpus=[hw.Gpu(i, "gpu", 24.0, 24.0 - f) for i, f in enumerate(free)],
                       ram_total_gb=64, ram_used_gb=8)


class CpuPower(unittest.TestCase):
    """The processor's energy counter, when we may read it."""

    def test_watts_from_two_looks(self):
        with tempfile.TemporaryDirectory() as td:
            def zone(name, uj, what="package-0"):
                z = Path(td) / name
                z.mkdir(exist_ok=True)
                for f, v in (("name", what), ("energy_uj", uj), ("max_energy_range_uj", 10**9),
                             ("constraint_0_max_power_uw", 125_000_000)):
                    (z / f).write_text(f"{v}\n")
            now = [100.0]
            with patch.object(hw, "RAPL", Path(td)), patch.object(hw, "_prev_uj", None), \
                 patch.object(hw, "_cpu_w", None), patch.object(hw.time, "monotonic", lambda: now[0]):
                self.assertEqual(hw._cpu_power(), (None, None))         # nobody lets us
                zone("intel-rapl:0", 900_000_000)
                zone("intel-rapl:0:0", 1, "core")
                self.assertEqual(hw._cpu_power(), (None, 125.0))
                now[0] += 2
                zone("intel-rapl:0", 100_000_000)                       # it started over
                self.assertEqual(hw._cpu_power(), (100.0, 125.0))
                now[0] += 0.1                                           # another page asks
                self.assertEqual(hw._cpu_power(), (100.0, 125.0))
                (Path(td) / "intel-rapl:0" / "energy_uj").unlink()
                self.assertEqual(hw._cpu_power()[0], None)


class Context(unittest.TestCase):
    """OLLAMA_CONTEXT_LENGTH is a default, not a cap (checked against 0.40)."""

    def test_explicit_wins_over_server_default(self):
        self.assertEqual(resolve.to_req({"ctx": 8192}, LLAMA, server_ctx=2048).ctx, 8192)

    def test_fallback_order(self):
        self.assertEqual(resolve.to_req({}, LLAMA, server_ctx=2048).ctx, 2048)
        self.assertEqual(resolve.to_req({}, {**LLAMA, "ctx_modelfile": 4096}, server_ctx=2048).ctx, 4096)
        self.assertEqual(resolve.to_req({}, LLAMA).ctx, 131072)
        self.assertEqual(resolve.to_req({}, LLAMA, server_ctx=1 << 20).ctx, 131072)


class Plan(unittest.TestCase):
    def plan(self, hardware, **kw):
        return sizing.plan([resolve.to_req({"ctx": 8192, **kw}, LLAMA)], hardware)

    def test_single_gpu_picks_roomiest(self):
        self.assertEqual(self.plan(machine(10, 20))["models"][0]["placement"], "gpu1")

    def test_spills_to_ram_without_overfilling_gpus(self):
        p = self.plan(machine(3))
        self.assertEqual(p["verdict"], "partial CPU offload")
        for s in p["slots"]:
            self.assertLessEqual(s["used_gb"] + s["system_gb"], s["capacity_gb"])

    def test_kv_is_linear_and_quantized(self):
        a, b = (resolve.to_req({"ctx": c, "kv_type": "f16"}, LLAMA) for c in (8192, 16384))
        self.assertAlmostEqual(sizing.kv_cache_gb(b), 2 * sizing.kv_cache_gb(a))
        self.assertAlmostEqual(sizing.kv_cache_gb(a, kv_type="q8_0") / sizing.kv_cache_gb(a), 1.0625 / 2)


class Verify(unittest.TestCase):
    def test_second_model_is_not_billed_for_the_first(self):
        used, loaded = {0: 1.0}, []

        class Fake:
            def ps(self):
                return [{"name": n, "size": g * 2**30, "size_vram": g * 2**30,
                         "context_length": 8192} for n, g in loaded]

            def load(self, name, **kw):
                g = 8 if name == "a:latest" else 1
                loaded.append((name, g)); used[0] += g

            def unload(self, name): pass

        reqs = [resolve.to_req({"name": n, "ctx": 8192}, LLAMA) for n in ("a:latest", "b:latest")]
        with patch.object(verify, "_gpu_used", lambda *a: dict(used)), \
             patch.object(verify, "_ollama_rss_gb", lambda: 0.0), patch.object(verify.time, "sleep"):
            r = verify.verify(reqs, {}, Fake())
        self.assertEqual([m["actual"]["vram_gb"] for m in r["models"]], [8, 1])


class Hardware(unittest.TestCase):
    def test_missing_sensors_do_not_hide_the_gpu(self):
        line = "0, NVIDIA GH200, 98304, 512, [N/A], 0000:01:00.0, [N/A], [Not Supported], 41\n"
        with patch.object(hw.shutil, "which", return_value="x"), patch.object(hw, "_run", return_value=line):
            g, = hw._nvidia_gpus()
        self.assertEqual((g.vram_gb, g.util_pct, g.power_w, g.temp_c), (96.0, None, None, 41.0))


class Server(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        cfg = config.Config(home=d, conf_dir=d / "conf", db_path=d / "t.db",
                            ollama_url="http://127.0.0.1:9", runtime_providers=[])
        self.app = create_app(cfg)
        self.c = TestClient(self.app, base_url="http://127.0.0.1", follow_redirects=False)
        self.token = config.ensure_token(d / "conf")
        self.d = d

    def tearDown(self):
        self.tmp.cleanup()

    def auth(self):
        return {"Authorization": f"Bearer {self.token}"}

    def test_token_file_is_private(self):
        self.assertEqual(stat.S_IMODE(os.stat(self.d / "conf/token").st_mode), 0o600)

    def test_auth(self):
        self.assertEqual(self.c.get("/api/loadouts").status_code, 401)
        self.assertEqual(self.c.get("/api/loadouts", headers={"Authorization": "Bearer é".encode()}).status_code, 401)
        self.assertEqual(self.c.get("/api/loadouts", headers=self.auth()).status_code, 200)
        self.assertEqual(self.c.get("/", headers={"host": "evil.example"}).status_code, 403)
        self.assertEqual(self.c.post("/api/plan", json={}, headers={**self.auth(), "origin": "http://evil.example"}).status_code, 403)

    def test_page_links_versioned_assets(self):
        """A cached script of an older release must not run on a newer page."""
        html = self.c.get("/", headers=self.auth()).text
        links = re.findall(r'(?:src|href)="(/[^"#]+)"', html)
        self.assertGreater(len(links), 3)
        for link in links:
            self.assertRegex(link, r"^/v-[0-9a-f]{8}/")
            self.assertEqual(self.c.get(link).status_code, 200, link)

    def test_static(self):
        r = self.c.get("/app.js")
        self.assertEqual((r.status_code, r.headers["cache-control"]), (200, "no-cache"))
        self.assertEqual(self.c.get("/index.html").status_code, 307)

    def test_survives_without_ollama(self):
        self.assertIsNone(self.c.get("/api/health").json()["ollama"])
        self.assertEqual(self.c.get("/api/models", headers=self.auth()).status_code, 502)
        self.assertEqual(self.c.post("/api/models/x/unload", headers=self.auth()).status_code, 502)
        with patch("qfit.resolve.remote_arch", return_value=dict(LLAMA)):
            p = self.c.post("/api/plan", json={"models": [{"name": "llama", "ctx": 4096}]}, headers=self.auth())
        self.assertEqual(p.status_code, 200, p.text)
        self.assertFalse(p.json()["models"][0]["downloaded"])

    def test_loadout_roundtrip(self):
        h = self.auth()
        self.assertEqual(self.c.put("/api/loadouts/%20", json={"spec": {}}, headers=h).status_code, 400)
        self.c.put("/api/loadouts/night", json={"spec": {"models": []}}, headers=h)
        self.assertEqual(self.c.get("/api/loadouts", headers=h).json()["loadouts"][0]["name"], "night")


class Events(unittest.TestCase):
    def test_stalled_tab_keeps_newest(self):
        async def go():
            b = Bus(); b.bind(asyncio.get_running_loop()); q = b.subscribe()
            for i in range(1500):
                b.publish({"i": i})
            await asyncio.sleep(0.05)
            last = None
            while not q.empty():
                last = q.get_nowait()
            return last
        self.assertEqual(asyncio.run(go()), {"i": 1499})


class Compute(unittest.TestCase):
    """sched_reserve lines from the journal: (kv_heads, head_dim, emb, ff,
    recurrent layers, draft layers), ctx, split, MiB per GPU, MiB on the host."""
    LLAMA = (8, 128, 4096, 14336, 0, 0)
    QWEN35 = (4, 256, 2560, 9216, 24, 0)
    MEASURED = [
        (LLAMA, 4096, False, 112.01, 44.02),
        (LLAMA, 8192, False, 232.02, 96.04),
        (LLAMA, 16384, False, 248.02, 112.04),
        (LLAMA, 32768, False, 280.02, 144.04),
        (LLAMA, 65536, False, 688.04, 416.07),
        (LLAMA, 131072, True, 2880.16, 2400.28),
        ((5, 64, 960, 2560, 0, 0), 8192, False, 57.27, 34.79),
        ((3, 64, 576, 1536, 0, 0), 8192, False, 40.77, 27.29),
        ((4, 64, 2048, 5632, 0, 0), 2048, False, 47.03, 22.02),
        (QWEN35, 8192, False, 158.03, 66.05),
        (QWEN35, 32768, False, 302.03, 114.05),
        (QWEN35, 65536, False, 732.06, 356.09),
        (QWEN35, 131072, False, 1244.06, 612.09),
        (QWEN35, 262144, True, 5400.29, 4316.38),
        ((4, 256, 5120, 17408, 48, 1), 262144, True, 2168.15, 1134.09),
    ]

    def test_matches_llama_cpp_buffers(self):
        for (kvh, hd, emb, ff, rec, draft), ctx, split, gpu, host in self.MEASURED:
            m = sizing.ModelReq(name="m", ctx=ctx, layers=32, attn_layers=8, kv_heads=kvh, head_dim=hd,
                         emb=emb, ff=ff, recurrent_layers=rec, draft_layers=draft)
            with self.subTest(emb=emb, ctx=ctx):
                self.assertAlmostEqual(sizing.device_compute_gb(m, split=split) * 1024 / gpu, 1, delta=0.01)
                self.assertAlmostEqual(sizing.host_compute_gb(m, split) * 1024 / host, 1, delta=0.03)


class Eviction(unittest.TestCase):
    """ollama never offloads a model while it can unload another one."""
    HW = sizing.Hardware(gpus=[sizing.Gpu(i, "RTX 3090", 24.0, 0.6) for i in (0, 1)],
                         ram_total_gb=62.7, ram_used_gb=8.0)
    LLAMA = dict(weights_gb=4.58, layers=32, attn_layers=32, kv_heads=8, head_dim=128,
                 emb=4096, ff=14336, kv_type="q8_0")

    def test_two_long_contexts_evict_and_small_ones_coexist(self):
        big = sizing.ModelReq(name="big", ctx=131072, **{**self.LLAMA, "weights_gb": 16.0})
        long = sizing.ModelReq(name="long", ctx=131072, **self.LLAMA)
        plan = sizing.plan([big, long], self.HW)
        self.assertFalse(plan["fits"])
        self.assertIn("evicts", plan["verdict"])
        self.assertTrue(sizing.plan([long], self.HW)["fits"])
        small = [sizing.ModelReq(name=n, ctx=8192, **self.LLAMA) for n in "ab"]
        self.assertEqual(sizing.plan(small, self.HW)["verdict"], "fits on GPU")


if __name__ == "__main__":
    unittest.main()
