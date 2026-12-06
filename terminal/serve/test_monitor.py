"""Request inspection through HTTP; no native model or GPU is required."""
import json
import threading
import time
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, serve


class ReloadableEngine(MockEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.running, self.unloaded = True, False

    def alive(self):
        return self.running

    def unload(self):
        self.running, self.unloaded = False, True

    def restart(self):
        self.running, self.unloaded = True, False


class MonitorOff(unittest.TestCase):
    """#332 is opt-in: by default no prompt or answer is kept, and the monitor's endpoints do not exist."""

    def test_off_by_default(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "Hello.", max_context=4096), tok,
                      ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "secret"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(r.status, 200)
            self.assertEqual(len(svc.api_requests), 0)
            for path in ("/api/requests", "/api-monitor"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(base + path, timeout=10)
                self.assertEqual(e.exception.code, 404, path)
                e.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


class Monitor(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = ReloadableEngine(self.tok, "Thought.</think>\nHello <script>alert(1)</script>.", max_context=16384)
        self.svc = Service(self.engine, self.tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        self.svc.api_monitor = True                       # opt-in ("api_monitor": true / --api-monitor)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=10)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read().decode()
            return response.status, json.loads(raw) if "application/json" in response.headers.get("Content-Type", "") else raw

    def chat(self, api="openai", **kwargs):
        # Anthropic thinks only when asked (#278): "thinking" there, reasoning_effort for OpenAI
        think = {"thinking": {"type": "enabled", "budget_tokens": 1024}} if api == "anthropic" else             {"reasoning_effort": "low"}
        return self.request("/v1/messages" if api == "anthropic" else "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": "Say hello."}],
                             "max_tokens": 256, **think, **kwargs})

    def settled(self, count=1, state="completed"):
        """The handler writes a request's final state in its `finally`, after the reply has gone out, so a client that reads the history the
        moment its reply arrives can see the request one step short of done. Wait (up to 5 s) until `count` records are in `state`."""
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            records = list(self.svc.api_requests)
            if len(records) >= count and all(r["state"] == state for r in records[-count:]):
                return
            time.sleep(0.005)

    def latest(self):
        summary = self.request("/api/requests")[1]["requests"][0]
        return self.request("/api/requests?id=" + summary["id"])[1]

    def test_a_request_is_completed_a_moment_after_its_reply(self):
        """The state is written in the handler's `finally`, after the reply has gone out. With that step held for 0.3 s the history
        read the moment the reply arrives still says the request is not done; `settled()` waits it out (the full suite's load did
        this by chance: test_queue_wait_and_loading_are_attributed_separately failed once in 1532 runs)."""
        real = self.svc.drop_embeddings

        def slow_drop():
            time.sleep(0.3)
            real()
        with mock.patch.object(self.svc, "drop_embeddings", side_effect=slow_drop):
            self.assertEqual(self.chat()[0], 200)
            self.assertNotEqual(self.latest()["state"], "completed")
            self.settled()
            self.assertEqual(self.latest()["state"], "completed")

    def test_output_and_reasoning_for_both_dialects_and_stream_modes(self):
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream):
                    code, reply = self.chat(api, stream=stream)
                    self.assertEqual(code, 200)
                    self.settled()
                    record = self.latest()
                    self.assertEqual(record["state"], "completed")
                    self.assertEqual(record["http_status"], 200)
                    self.assertIn("Say hello.", record["input"])
                    self.assertIn("<script>alert(1)</script>", record["output"])
                    self.assertIn("Thought.", record["reasoning"])
                    self.assertGreater(record["usage"].get("completion_tokens", record["usage"].get("output_tokens", 0)), 0)
                    self.assertGreaterEqual(record["wallclock_s"], record["first_token_s"])
                    self.assertNotIn("_clock", record)
                    if not stream:
                        self.assertEqual(json.loads(record["response"]), reply)
                    else:
                        self.assertNotIn("response", record)

    def test_error_and_engine_death_are_not_successes(self):
        # a request the server refuses is an error record: the strict mode (fit_max_tokens off) refuses a max_tokens
        # that overshoots the context, the default shortens it (serve/test_server.py MaxTokens)
        self.svc.fit_max_tokens = False
        self.assertEqual(self.chat(max_tokens=20000)[0], 400)
        self.svc.fit_max_tokens = True
        self.settled(state="error")
        self.assertEqual(self.latest()["state"], "error")
        for api in ("openai", "anthropic"):
            for stream in (False, True):
                with self.subTest(api=api, stream=stream), mock.patch.object(self.engine, "generate", side_effect=EngineDied("stopped")):
                    self.chat(api, stream=stream)
                    self.settled(state="error")
                    record = self.latest()
                    self.assertEqual(record["state"], "error")
                    self.assertIn("stopped", record["error"]["message"])
                    self.assertEqual(record["output"], "")
                    self.assertNotIn("timings", record)

    def test_history_is_authorized_and_does_not_capture_headers(self):
        self.svc.api_key = "secret"
        auth = {"Authorization": "Bearer secret"}
        self.assertEqual(self.request("/api/requests")[0], 401)
        self.assertEqual(self.request("/api/requests?id=missing")[0], 401)
        self.assertEqual(len(self.svc.api_requests), 0)
        self.assertEqual(self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, auth)[0], 200)
        summary = self.request("/api/requests", headers=auth)[1]["requests"][0]
        self.assertNotIn("input", summary)
        self.assertNotIn("output", summary)
        self.assertEqual(self.request("/api/requests?id=" + summary["id"])[0], 401)
        detail = self.request("/api/requests?id=" + summary["id"], headers=auth)[1]
        self.assertNotIn("secret", json.dumps(detail))

    def test_capture_is_bounded_and_eviction_returns_404(self):
        huge = "x" * 262200
        first = self.svc.begin_request("/v1/chat/completions", {"messages": [{"content": huge}]})
        self.assertEqual(len(first["input"]), 262144)
        self.assertTrue(first["input_truncated"])
        for _ in range(100):
            self.svc.begin_request("/v1/chat/completions", {"messages": []})
        self.assertEqual(len(self.request("/api/requests")[1]["requests"]), 100)
        self.assertEqual(self.request("/api/requests?id=" + first["id"])[0], 404)
        # Exercise output capture without making a mock engine emit 262K tokens.
        handler = object.__new__(self.httpd.RequestHandlerClass)
        handler.record = self.svc.api_requests[-1]
        chunk = {"choices": [{"delta": {"content": huge, "reasoning_content": huge}}]}
        list(handler._capture((item for item in [chunk]), "openai"))
        for field in ("output", "reasoning"):
            self.assertEqual(len(handler.record[field]), 262144)
            self.assertTrue(handler.record[field + "_truncated"])

    def test_queue_wait_and_loading_are_attributed_separately(self):
        self.engine.unload()
        entered, release = threading.Event(), threading.Event()
        original = self.engine.restart
        def restart():
            entered.set()
            self.assertTrue(release.wait(5))
            original()
        with mock.patch.object(self.engine, "restart", side_effect=restart), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.chat)
            self.assertTrue(entered.wait(5))
            second = pool.submit(self.chat)
            deadline = time.monotonic() + 5
            while len(self.svc.api_requests) < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(self.svc.api_requests), 2)
            history = self.request("/api/requests")[1]
            self.assertEqual({r["state"] for r in history["requests"]}, {"queued", "loading"})
            self.assertFalse(history["loaded"])
            self.assertTrue(history["auto_load"])
            time.sleep(0.03)
            release.set()
            self.assertEqual(first.result()[0], 200)
            self.assertEqual(second.result()[0], 200)
        self.settled(2)
        records = list(self.svc.api_requests)
        self.assertGreater(records[0]["load_s"], 0.02)
        self.assertGreater(records[1]["queue_s"], 0.02)
        self.assertLess(records[1]["load_s"], records[0]["load_s"])
        self.assertTrue(all(r["state"] == "completed" for r in records))

    def test_page_and_relative_assets_are_served(self):
        code, html = self.request("/api-monitor")
        self.assertEqual(code, 200)
        self.assertIn('src="/web/monitor.js"', html)
        code, script = self.request("/web/monitor.js")
        self.assertEqual(code, 200)
        self.assertIn("textContent", script)
        self.assertNotIn("innerHTML", script)
        self.assertEqual(self.request("/web/../server.py")[0], 404)


class ConversationCacheCard(unittest.TestCase):
    """#596: /metrics' "conversation_cache": the parked conversations from the engine's log lines, the budget and
    slots from its INFO line, and how much of the prompts the cache gave back."""

    PARK = ("strata serve: conversation cache: parked 5000 tokens in 12.0 ms; parked=1 bytes=104857600 evictions=0 "
            "snapshot_bytes=104857600 reused_kv_bytes=0\n")
    RESTORE = "strata serve: conversation cache: restored 4000 tokens (exact) in 30.0 ms; parked=2 bytes=209715200\n"

    def test_the_log(self):
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("an earlier run\n" + self.PARK, encoding="utf-8")
            start = log.stat().st_size                 # this run starts here: the earlier run's park is not counted
            c = ConvCacheLog()
            self.assertEqual(c.poll(str(log), start)["parked"], 0)
            with open(log, "a", encoding="utf-8") as f:
                f.write("strata serve: something else\n" + self.PARK + self.RESTORE + "strata serve: conversation ca")
            st = c.poll(str(log), start)
            self.assertEqual((st["parked"], st["bytes"], st["parks"], st["restores"]), (2, 209715200, 1, 1))
            self.assertEqual((st["last_event"], st["last_tokens"]), ("restored", 4000))
            with open(log, "a", encoding="utf-8") as f:   # the cut line is read once it is whole
                f.write("che: dropped 1 superseded copy of this conversation; parked=1\n")
            self.assertEqual(c.poll(str(log), start)["parked"], 1)
            self.assertEqual(c.poll(str(log), log.stat().st_size)["parked"], 0)   # the engine started again
            self.assertEqual(c.poll(None, None)["parked"], 0)

    SKIPS = [
        "strata serve: conversation cache: skip parking (12 tokens, below the 512 minimum ...)\n",
        "strata serve: conversation cache: skip parking (snapshot 9000 MiB exceeds available budget)\n",
        "strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
        "MemAvailable 5000 MiB; evicted 4, 0 still parked)\n",
        "strata serve: conversation cache: skip parking (physical RAM admission; need 4000 MiB plus 2560 MiB floor, "
        "MemAvailable 5000 MiB; evicted 1, 3 still parked; the last eviction gave no memory back, so the rest stay parked)\n",
        "strata serve: conversation cache: skip parking (RAM floor after capture: 2560 MiB needed, MemAvailable 2000 MiB)\n",
        "strata serve: conversation cache: allocation failed; skip parking\n",
        "strata serve: conversation cache: allocation failed; skip parking slot 2\n",
        "strata serve: conversation cache: skip parking (stage CUDA1: invalid session running-state targets)\n",
        "strata serve: conversation cache: skip parking (conversation snapshot: invalid live token/image metadata)\n",
        "strata serve: conversation cache: skipped 5000 tokens in 3.0 ms; parked=0 bytes=0 evictions=2 snapshot_bytes=1 "
        "reused_kv_bytes=0\n",
    ]

    def test_refused_parks_by_reason(self):
        """#6081: every refusal the engine logs is counted once, under a stable reason; a poll that reads nothing new
        counts nothing; another start of the engine starts at zero."""
        from serve.server import ConvCacheLog
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            self.assertEqual((c.poll(str(log), 0)["refused"], c.poll(str(log), 0)["refused_total"]), ({}, 0))
            with open(log, "a", encoding="utf-8") as f:
                f.write("".join(self.SKIPS) + self.PARK)
            st = c.poll(str(log), 0)
            self.assertEqual(st["refused"], {"short": 1, "budget": 1, "ram_floor": 1, "ram_no_progress": 1,
                                             "ram_after_capture": 1, "alloc": 2, "estimate": 2, "put": 1})
            self.assertEqual((st["refused_total"], st["parks"], st["last_refused"]), (10, 1, "put"))
            st["refused"]["budget"] = 99                    # the caller's copy
            again = c.poll(str(log), 0)
            self.assertEqual((again["refused"]["budget"], again["refused_total"]), (1, 10))   # nothing new: nothing counted
            start = log.stat().st_size
            with open(log, "a", encoding="utf-8") as f:
                f.write(self.SKIPS[1])
            self.assertEqual(c.poll(str(log), start)["refused"], {"budget": 1})   # the engine started again

    def test_prometheus_counts_the_cache(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Hello.", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(self.PARK + "".join(self.SKIPS[1:3]), encoding="utf-8")
            engine.log_path, engine.log_start = str(log), 0
            text = svc.prometheus()
        self.assertIn('strata:conversation_cache_refused_total{reason="budget"} 1\n', text)
        self.assertIn('strata:conversation_cache_refused_total{reason="ram_floor"} 1\n', text)
        self.assertIn("strata:conversation_cache_parks_total 1\n", text)
        self.assertIn("# TYPE strata:conversation_cache_refused_total counter\n", text)
        self.assertEqual(text.count("# TYPE strata:conversation_cache_refused_total"), 1)

    def test_the_kv_store_line(self):
        """tfyl: the disk tier's counters from its log line, last line wins; an error line is not counters."""
        from serve.server import ConvCacheLog
        from serve import prometheus
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text("", encoding="utf-8")
            c = ConvCacheLog()
            with open(log, "a", encoding="utf-8") as f:
                f.write("strata serve: kv store persisted; kv store: records=3 chunks=2 snapshots=1 disk_bytes=4096 "
                        "segments=1 chunk_writes=2 rewrite_differ=0 restore_ms=0.0 waiting=1\n")
                f.write("strata serve: kv store: cannot write /x: No space left on device\n")
                f.write("strata serve: kv store restored; kv store: records=3 chunks=2 snapshots=1 disk_bytes=4096 "
                        "segments=1 chunk_writes=2 rewrite_differ=1 restores=1 restore_ms=412.5 waiting=0\n")
            kv = c.poll(str(log), 0)["kv_store"]
            self.assertEqual((kv["chunks"], kv["restores"], kv["rewrite_differ"], kv["waiting"]), (2, 1, 1, 0))
            self.assertEqual(kv["restore_ms"], 412.5)
            out = []
            prometheus.strata({"conversation_cache": {"kv_store": kv}}, out, 'model="m"')
            text = "\n".join(out)
            self.assertIn('strata:kv_store_chunks{model="m"} 2', text)
            self.assertIn("# TYPE strata:kv_store_chunks gauge", text)
            self.assertIn('strata:kv_store_restores_total{model="m"} 1', text)
            self.assertIn("# TYPE strata:kv_store_rewrite_differ_total counter", text)

    def test_the_tfyl7_kv_store_line(self):
        """tfyl: the line v0.2.2-tfyl.7 logs (a key with digits, spent_24h, broke the parse); the budget's figures are gauges."""
        from serve.server import ConvCacheLog
        from serve import prometheus
        import tempfile
        line = ("strata serve: kv store: the session left the conversation; kv store: records=30504 chunks=29936 "
                "snapshots=568 disk_bytes=163873722368 segments=670 written_bytes=2886397952 chunk_writes=570 "
                "chunk_dedup=3807 snapshot_writes=9 snapshot_now=0 snapshot_deferred=15 snapshot_spilled=3 "
                "snapshot_skipped=123 snapshot_lost=0 waiting=0 restores=1 restored_tokens=39100 restore_failures=0 "
                "restore_ms=213.2 persist_ms=1540.4 rewrite_same=150 rewrite_differ=206 draft_lookahead_miss=0 "
                "read_errors=0 gc_segments=0 gc_copied=0 gc_dropped=0 torn=0 pool_entries=8 pool_bytes=962393464 "
                "pool_adopted=10 pool_restores=1 pool_spilled=0 pool_dropped=0 lineage_skipped=89 tip_taken=0 "
                "tip_skipped=12 written_chunk_bytes=1809408000 written_snapshot_bytes=1076989952 written_gc_bytes=0 "
                "spent_24h=2886397952 admit_min_tokens=15000 snapshot_superseded=42 snapshot_budget_dropped=0 "
                "budget_skipped=0\n")
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "strata.log"
            log.write_text(line, encoding="utf-8")
            kv = ConvCacheLog().poll(str(log), 0)["kv_store"]
            self.assertEqual(len(kv), 45)   # every pair of the line
            self.assertEqual((kv["spent_24h"], kv["admit_min_tokens"], kv["written_chunk_bytes"]),
                             (2886397952, 15000, 1809408000))
            self.assertEqual((kv["disk_bytes"], kv["budget_skipped"], kv["persist_ms"]), (163873722368, 0, 1540.4))
            out = []
            prometheus.strata({"conversation_cache": {"kv_store": kv}}, out, 'model="m"')
            text = "\n".join(out)
            self.assertIn('strata:kv_store_spent_24h{model="m"} 2886397952', text)
            self.assertIn("# TYPE strata:kv_store_spent_24h gauge", text)
            self.assertIn("# TYPE strata:kv_store_admit_min_tokens gauge", text)
            self.assertIn("# TYPE strata:kv_store_pool_bytes gauge", text)
            self.assertIn('strata:kv_store_written_chunk_bytes_total{model="m"} 1809408000', text)

    def test_metrics(self):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "Thought.</think>\nHello.", max_context=4096)
        engine.info = {"conversation_cache_mib": 8192, "conversation_cache_slots": 4}
        svc = Service(engine, tok, ChatTemplate(Path(__file__).parent / "chat_template.jinja"))
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual((c["enabled"], c["budget_mib"], c["slots"], c["parked"], c["requests"]),
                             (True, 8192, 4, 0, 0))
            req = urllib.request.Request(base + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
            with urllib.request.urlopen(req, timeout=10) as r:
                r.read()
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                c = json.loads(r.read())["conversation_cache"]
            self.assertEqual(c["requests"], 1)
            self.assertGreater(c["last_prompt"], 0)
            engine.info = {}
            with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
                self.assertFalse(json.loads(r.read())["conversation_cache"]["enabled"])   # off: the reuse lines only
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_the_card_is_on_the_page(self):
        web = Path(__file__).parent / "web"
        html, js = (web / "index.html").read_text(encoding="utf-8"), (web / "app.js").read_text(encoding="utf-8")
        for el in ("cc-card", "cc-slots-text", "cc-mem-text", "cc-facts", "cc-note"):
            self.assertIn(f'id="{el}"', html)
            self.assertIn(f'"{el}"', js)


if __name__ == "__main__":
    unittest.main()
