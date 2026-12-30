# Copyright (C) 2026 Krzysztof Suchcicki
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where ollama settings come from — no ollama, no systemd needed."""
from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from qfit import hw, ollama_config as oc

LOG = ('time=x level=INFO msg="server config" env="map[CUDA_VISIBLE_DEVICES:0,1 HTTP_PROXY: '
       'OLLAMA_CONTEXT_LENGTH:4096 OLLAMA_DEBUG:INFO OLLAMA_FLASH_ATTENTION:true '
       'OLLAMA_HOST:http://127.0.0.1:11434 OLLAMA_KEEP_ALIVE:5m0s OLLAMA_KV_CACHE_TYPE:q8_0 '
       'OLLAMA_ORIGINS:[http://localhost https://localhost:* app://*] OLLAMA_VULKAN:true]"')


class Parsing(unittest.TestCase):
    def test_env_file(self):
        got = oc.parse_env_file('# c\n; c\nA="x y"\n\n B = 1 \nbad line\nC=a\\\nb\nD=\'q\'\nE=\n')
        self.assertEqual(got, [("A", "x y", 3), ("B", "1", 5), ("C", "a b", 7), ("D", "q", 9), ("E", "", 10)])

    def test_unit_reads_only_the_service_section(self):
        got = oc.parse_unit("[Unit]\nEnvironment=X=1\n[Service]\n# no\nEnvironment=\"A=1 2\" B=3\nEnvironmentFile=-/e\n")
        self.assertEqual(got, [("Environment", '"A=1 2" B=3', 5), ("EnvironmentFile", "-/e", 6)])

    def test_startup_log(self):
        m = oc.parse_go_map(LOG)
        self.assertEqual(m["OLLAMA_ORIGINS"], "[http://localhost https://localhost:* app://*]")
        self.assertEqual((m["OLLAMA_HOST"], m["HTTP_PROXY"], m["OLLAMA_VULKAN"]), ("http://127.0.0.1:11434", "", "true"))
        self.assertNotIn("https", m)
        self.assertEqual(oc.parse_go_map("nothing"), {})

    def test_values(self):
        self.assertEqual([oc.seconds(x) for x in ("5m", "5m0s", "300", "1h30m", "0")], [300, 300, 300, 5400, 0])
        self.assertEqual([oc.seconds(x) for x in ("-1", "-1s", "2562047h47m16.854775807s")], [float("inf")] * 3)
        self.assertIsNone(oc.seconds("-1:"))
        self.assertTrue(oc._same("host", "127.0.0.1", "http://127.0.0.1:11434"))
        self.assertTrue(oc._same("host", ":11434", "http://0.0.0.0:11434"))
        self.assertFalse(oc._same("host", "0.0.0.0:11434", "http://127.0.0.1:11434"))
        self.assertTrue(oc._same("list", "app://*", "[http://localhost app://*]"))
        self.assertEqual([oc.truthy(x) for x in ("1", "true", "yes", "0", "false", "")], [True, True, True, False, False, False])
        self.assertEqual(oc.human("CUDA_CACHE_MAXSIZE", "4294967296"), "4 GiB")

    def test_who_can_reach_it(self):
        for v, local in (("127.0.0.1:11434", True), ("http://localhost:1", True), ("::1", True), ("http://[::1]:11434", True),
                         ("::ffff:127.0.0.1", True), ("127.0.0.1", True), ("0.0.0.0", False), (":11434", False), ("::", False),
                         ("192.168.1.10:11434", False), ("http://0.0.0.0:11434", False), ("omarchy.lan", False)):
            self.assertEqual(oc._loopback(v), local, v)
        with tempfile.TemporaryDirectory() as d:
            Path(d, "tcp").write_text("head\n 0: 0100007F:2CAA 00000000:0000 0A x\n 1: 0A01A8C0:2CAA 0:0 01 x\n")
            Path(d, "tcp6").write_text("head\n 0: 00000000000000000000000000000000:2CAA 0:0 0A x\n")
            self.assertEqual(oc.listeners(11434, d), ["127.0.0.1", "::"])
        self.assertIsNone(oc.listeners(11434, "/nope"))

    def test_secrets_are_masked(self):
        self.assertEqual(oc._mask("OLLAMA_API_KEY", "abc"), "•••")
        self.assertEqual(oc._mask("HTTPS_PROXY", "http://me:pw@proxy:1"), "http://•••@proxy:1")


class Machine(unittest.TestCase):
    """A fake systemd install in a temp folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(hw._memo.clear)
        self.log, self.props = LOG, {}
        self.write("unit", '[Service]\nEnvironment="HOME=/h"\nEnvironment="OLLAMA_MODELS=/vendor"\n'
                           f"EnvironmentFile=-{self.d}/main.conf\nEnvironmentFile=-{self.d}/cuda.conf\n")
        self.write("main.conf", "OLLAMA_KEEP_ALIVE=5m\nOLLAMA_KV_CACHE_TYPE=q8_0\n")
        self.write("cuda.conf", f"CUDA_CACHE_PATH={self.d}/cache\n")
        self.write("override.conf", "[Service]\nEnvironment=OLLAMA_MODELS=/mine\n")

    def write(self, name, text, age=100):
        p = self.d / name
        p.write_text(text)
        os.utime(p, (time.time() - age,) * 2)

    def fake_run(self, argv, timeout=10):
        if argv[0] == "journalctl":
            return self.log
        if argv[0] == "systemctl":
            return "".join(f"{k}={v}\n" for k, v in {
                "LoadState": "loaded", "ActiveState": "active", "FragmentPath": self.d / "unit",
                "DropInPaths": self.d / "override.conf", "MainPID": 1 << 30, "User": "",
                "ExecMainStartTimestamp": f"@{int(time.time()) - 50}", "InvocationID": "a" * 32,
                "NeedDaemonReload": "no", "RequiresMountsFor": "", **self.props}.items())

    def report(self, **kw):
        hw._memo.clear()
        with patch.object(oc, "_run", self.fake_run), patch.object(oc, "_lint", lambda: []), \
                patch.object(oc, "_serve_pid", lambda: 0):
            r = oc.report(str(self.d / "main.conf"), n_gpus=2, **kw)
        return r, {v["name"]: v for v in r["vars"]}, {c["id"] for c in r["checks"]}

    def test_every_definition_has_file_and_line(self):
        r, v, checks = self.report()
        m = v["OLLAMA_MODELS"]
        self.assertEqual((m["value"], Path(m["source"]).name), ("/mine", "override.conf"))
        self.assertEqual([(d["value"], d["line"], d["wins"]) for d in m["defs"]], [("/vendor", 3, False), ("/mine", 2, True)])
        self.assertEqual((v["OLLAMA_KEEP_ALIVE"]["state"], v["CUDA_CACHE_PATH"]["state"], v["OLLAMA_VULKAN"]["state"]),
                         ("confirmed", "loaded", "default"))
        self.assertEqual([s["label"] for s in r["sources"]], ["built-in", "unit", "override.conf", "main.conf", "cuda.conf"])
        self.assertIn("cache-missing", checks)
        self.assertGreater(r["cuda_cache"]["disk_free_bytes"], 0)

    def test_env_file_beats_drop_in(self):
        self.write("override.conf", "[Service]\nEnvironment=OLLAMA_KEEP_ALIVE=-1\n")
        _, v, checks = self.report()
        self.assertEqual(v["OLLAMA_KEEP_ALIVE"]["value"], "5m")
        self.assertIn("shadowed:OLLAMA_KEEP_ALIVE", checks)

    def test_hidden_network_address(self):
        self.write("override.conf", "[Service]\nEnvironment=OLLAMA_HOST=0.0.0.0:11434\n")
        self.write("main.conf", "OLLAMA_HOST=http://127.0.0.1:11434\n")
        with patch.object(oc, "listeners", lambda port: ["127.0.0.1"]):
            r, _, checks = self.report()
            self.assertIn("hidden-open", checks)
            self.assertFalse({"open", "shadowed:OLLAMA_HOST"} & checks)
            self.assertFalse(r["service"]["network_open"])
        with patch.object(oc, "listeners", lambda port: ["::"]):
            r, _, checks = self.report()
            self.assertIn("open", checks)
            self.assertTrue(r["service"]["network_open"])

    def test_last_env_file_wins_and_empty_assignment_resets(self):
        self.write("cuda.conf", "OLLAMA_KEEP_ALIVE=1h\n")
        self.write("override.conf", "[Service]\nEnvironment=\nEnvironment=OLLAMA_DEBUG=1\n")
        _, v, _ = self.report()
        self.assertEqual(Path(v["OLLAMA_KEEP_ALIVE"]["source"]).name, "cuda.conf")
        self.assertFalse(v["OLLAMA_MODELS"]["set"])
        self.write("override.conf", f"[Service]\nEnvironmentFile=\nEnvironmentFile={self.d}/cuda.conf\n")
        _, v, _ = self.report()
        self.assertFalse(v["OLLAMA_KV_CACHE_TYPE"]["set"] and Path(v["OLLAMA_KV_CACHE_TYPE"]["source"]).name == "cuda.conf")

    def test_edit_after_start_asks_for_restart_but_a_typo_is_rejected(self):
        self.write("main.conf", "OLLAMA_KEEP_ALIVE=1h\n", age=0)
        _, v, checks = self.report()
        self.assertEqual(v["OLLAMA_KEEP_ALIVE"]["state"], "restart")
        self.assertIn("restart", checks)
        self.write("main.conf", "OLLAMA_KEEP_ALIVE=-1:\nOLLAMA_KEEPALIVE=5m\nOLLAMA_API_KEY=x\n")
        _, v, checks = self.report()
        self.assertEqual(v["OLLAMA_KEEP_ALIVE"]["state"], "rejected")
        self.assertLessEqual({"rejected:OLLAMA_KEEP_ALIVE", "unknown:OLLAMA_KEEPALIVE"}, checks)
        self.assertNotIn("unknown:OLLAMA_API_KEY", checks)      # real, just never logged

    def test_cache(self):
        c = self.d / "cache"
        c.mkdir()
        (c / ".metadata").write_bytes((74944056).to_bytes(8, "little"))
        self.write("cuda.conf", f"CUDA_CACHE_PATH={c}\nCUDA_CACHE_MAXSIZE=107374182400\n")
        r, _, checks = self.report()
        cc = r["cuda_cache"]
        self.assertEqual((cc["exists"], cc["writable"], cc["used_bytes"], cc["effective_limit_bytes"]), (True, True, 74944056, 4 << 30))
        self.assertIn("cache-cap", checks)
        self.assertNotIn("cache-missing", checks)

    def test_unreadable_unit_and_plain_env(self):
        self.props = {"FragmentPath": "/nope/unit", "DropInPaths": "", "Environment": '"OLLAMA_ORIGINS=a b" OLLAMA_MODELS=/m'}
        with patch.object(oc, "_run", self.fake_run):
            hw._memo.clear()
            env = oc.server_env(str(self.d / "main.conf"))
        self.assertEqual(env, {"OLLAMA_ORIGINS": "a b", "OLLAMA_MODELS": "/m",
                               "OLLAMA_KEEP_ALIVE": "5m", "OLLAMA_KV_CACHE_TYPE": "q8_0"})

    def test_no_systemd(self):
        hw._memo.clear()
        with patch.object(oc, "_run", return_value=None), patch.object(oc, "_serve_pid", lambda: os.getpid()), \
                patch.object(oc, "_proc_env", lambda pid: {"OLLAMA_KEEP_ALIVE": "9m", "HOME": "/h"}):
            r = oc.report("/nope.conf")
            v = {x["name"]: x for x in r["vars"]}
            self.assertEqual((v["OLLAMA_KEEP_ALIVE"]["value"], v["OLLAMA_KEEP_ALIVE"]["source"]), ("9m", "process"))
            self.assertEqual(oc.server_env("/nope.conf"), {"OLLAMA_KEEP_ALIVE": "9m"})
        hw._memo.clear()


if __name__ == "__main__":
    unittest.main()
