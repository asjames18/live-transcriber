"""Unit tests for Live Transcriber 2.2: notes (Ollama + OpenRouter, chunking, forgiving parsing), language, the request
header, and sending action items to Work To-Do. No model, no GPU, no audio, no network: mock servers on 127.0.0.1.
Run:  python -m unittest test/test_notes.py   (needs numpy only)"""
import os, sys, json, time, shutil, tempfile, threading, unittest, importlib.util, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="lt-test-")
os.environ.update(TX_DATA_DIR=TMP, TX_NO_WINDOW="1", TX_PORT="48299")
from importlib.machinery import SourceFileLoader
spec = importlib.util.spec_from_file_location("tx", os.path.join(APP, "transcriber.pyw"), loader=SourceFileLoader("tx", os.path.join(APP, "transcriber.pyw")))
tx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tx)

GOOD = {"title": "Student email notices", "summary": "The team will move notices to the new template.",
        "key_points": ["New template", "Spanish version"], "decisions": ["Send Monday"],
        "action_items": [{"who": "Maria", "what": "Draft the Spanish version", "due": "Friday 3pm"},
                         {"who": "Unassigned", "what": "Set up the mailing list", "due": ""}],
        "open_questions": ["Text reminders?"]}


class Mock:
    """A tiny Ollama / OpenRouter / Work To-Do look-alike. `script` decides each /api/chat answer."""
    def __init__(self):
        self.calls, self.models, self.script, self.tasks, self.projects = [], ["hermes3:8b", "qwen2.5:3b"], [], [], \
            [{"id": "p1", "name": "Work"}, {"id": "p2", "name": "Meetings"}]
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _j(self, o, code=200):
                b = json.dumps(o).encode(); self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
            def do_GET(self):
                if self.path == "/api/tags":
                    return self._j({"models": [{"name": m} for m in outer.models]})
                if self.path == "/api/data":
                    return self._j({"projects": outer.projects, "tasks": [], "settings": {"last_project": "p1"}})
                self._j({}, 404)
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0)); body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/api/tasks":
                    if self.headers.get("X-WorkTodo") != "1" or "json" not in self.headers.get("Content-Type", ""):
                        return self._j({}, 403)
                    if not body.get("title"):
                        return self._j({"error": "title is required"}, 400)
                    dup = any(x.get("external_id") == body.get("external_id") and x.get("source") == body.get("source") for x in outer.tasks)
                    if not dup:
                        outer.tasks.append(body)
                    return self._j({"task": {"id": "t%d" % len(outer.tasks), "project": body.get("project") or "Inbox", **body}, "duplicate": dup},
                                   200 if dup else 201)
                outer.calls.append((self.path, body))
                step = outer.script.pop(0) if outer.script else ("ok", GOOD)
                kind, val = step
                if kind == "sleep":
                    time.sleep(val)
                    try:
                        return self._j({"message": {"content": json.dumps(GOOD)}})
                    except OSError:
                        return
                if kind == "raw":
                    return self._j({"message": {"content": val}} if self.path == "/api/chat" else {"choices": [{"message": {"content": val}}]})
                if kind == "http":
                    return self._j({"error": "x"}, val)
                content = json.dumps(val)
                return self._j({"message": {"content": content}} if self.path == "/api/chat" else {"choices": [{"message": {"content": content}}], "model": "m"})
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


def lines(n, words=20):
    return [("09:%02d:%02d" % (i // 60, i % 60), "Mic" if i % 2 else "PC audio", " ".join(["word%d" % i] * words)) for i in range(n)]


class NotesTests(unittest.TestCase):
    def setUp(self):
        self.m = Mock()
        tx._ollama.update(t=0.0, models=None)
        tx._or_block.update(until=0.0, why="")
        tx.settings["notetaker"] = {**tx._NT_DEFAULT_SETTINGS, "ollama_url": f"http://127.0.0.1:{self.m.port}",
                                    "base_url": f"http://127.0.0.1:{self.m.port}", "timeout": 15, "ollama_autostart": False}
        tx.TODO_PORT = self.m.port

    def tearDown(self):
        self.m.close()

    # ---- defaults and migration
    def test_defaults_local_first(self):
        d = tx._NT_DEFAULT_SETTINGS
        self.assertEqual(d["provider"], "ollama"); self.assertEqual(d["ollama_model"], "hermes3:8b")
        self.assertEqual(d["ollama_url"], "http://127.0.0.1:11434"); self.assertFalse(d["openrouter_fallback"])
        self.assertLessEqual(d["timeout"], 60); self.assertEqual(tx.DEFAULT_SETTINGS["vocabulary"], "")

    def test_migration_keeps_vocabulary(self):
        p = os.path.join(TMP, "settings.json")
        json.dump({"vocabulary": "SightWork, Baseten", "notetaker": {"enabled": True, "timeout": 120, "model": "openrouter/free",
                   "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY", "interval_sec": 300}}, open(p, "w"))
        s = tx.load_settings()
        self.assertEqual(s["vocabulary"], "SightWork, Baseten"); self.assertEqual(s["notetaker"]["provider"], "ollama")
        self.assertEqual(s["notetaker"]["timeout"], 60); self.assertEqual(s["notetaker"]["interval_sec"], 300)
        self.assertEqual(s["language"], "auto")
        os.remove(p)

    def test_clean_cfg_local_only(self):
        c = tx.nt_clean_cfg({"ollama_url": "http://evil.example.com:11434", "provider": "ollama", "ollama_model": "a b;rm"})
        self.assertEqual(c["ollama_url"], self.m_url()); self.assertNotIn(";", c["ollama_model"])
        self.assertEqual(tx.nt_clean_cfg({"ollama_url": "http://localhost:11434"})["ollama_url"], "http://localhost:11434")

    def m_url(self):
        return f"http://127.0.0.1:{self.m.port}"

    # ---- ollama happy path / chunking / retry
    def test_single_call(self):
        notes, model, note = tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertEqual(model, "ollama:hermes3:8b"); self.assertEqual(len(self.m.calls), 1)
        self.assertEqual(notes["action_items"][0]["what"], "Draft the Spanish version")
        body = self.m.calls[0][1]
        self.assertEqual(body["format"], "json"); self.assertFalse(body["stream"]); self.assertEqual(body["model"], "hermes3:8b")

    def test_chunk_then_merge(self):
        ls = lines(120, 30)   # ~ 24k chars -> several chunks
        n = len(tx._chunk_lines(ls)); self.assertGreater(n, 2)
        cache = {}
        tx.ai_notes("t", ls, None, cache=cache)
        self.assertEqual(len(self.m.calls), n + 1)   # one per chunk + one merge
        self.assertTrue(all(len(json.dumps(c[1])) < 9000 for c in self.m.calls))
        before = len(self.m.calls)
        tx.ai_notes("t", ls + lines(3, 30), None, cache=cache)   # live refresh: finished chunks come from the cache
        self.assertLessEqual(len(self.m.calls) - before, 3)

    def test_timeout_then_retry_ok(self):
        tx.settings["notetaker"]["timeout"] = 10
        self.m.script = [("sleep", 12)]
        t0 = time.time()
        notes, model, _ = tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertEqual(len(self.m.calls), 2); self.assertLess(time.time() - t0, 40)
        self.assertEqual(notes["title"], "Student email notices")

    def test_unusable_then_retry(self):
        self.m.script = [("raw", "Sure! Here are your notes, they were great.")]
        notes, _, _ = tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertEqual(len(self.m.calls), 2); self.assertTrue(notes["summary"])
        self.assertIn(tx.NT_NUDGE.strip(), self.m.calls[1][1]["messages"][0]["content"])

    def test_two_failures_fall_to_small_model(self):
        self.m.script = [("raw", "nope"), ("raw", "nope")]
        _, model, note = tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertEqual(model, "ollama:qwen2.5:3b"); self.assertIn("smaller", note)

    def test_ollama_down_goes_local_outline_error(self):
        self.m.close()
        tx.settings["notetaker"]["ollama_url"] = "http://127.0.0.1:1"
        with self.assertRaises(RuntimeError) as cx:
            tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertIn("isn't running", str(cx.exception))

    def test_model_not_installed(self):
        self.m.models = ["llama3:8b"]
        with self.assertRaises(RuntimeError) as cx:
            tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
        self.assertIn("installed", str(cx.exception)); self.assertEqual(self.m.calls, [])

    def test_openrouter_fallback_only_when_enabled(self):
        tx.settings["notetaker"]["ollama_url"] = "http://127.0.0.1:1"
        os.environ["OPENROUTER_API_KEY"] = "sk-or-test-xxxxxxxxxxxx"
        try:
            with self.assertRaises(RuntimeError):
                tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
            self.assertEqual(self.m.calls, [])
            tx.settings["notetaker"]["openrouter_fallback"] = True
            _, model, note = tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
            self.assertTrue(model.startswith("openrouter:")); self.assertIn("OpenRouter was used", note)
        finally:
            os.environ.pop("OPENROUTER_API_KEY", None)

    def test_openrouter_401_is_remembered_and_key_not_leaked(self):
        tx.settings["notetaker"].update(provider="openrouter", ollama_url="http://127.0.0.1:1")
        os.environ["OPENROUTER_API_KEY"] = "sk-or-secret-1234567890"
        try:
            self.m.script = [("http", 401)]
            with self.assertRaises(RuntimeError) as cx:
                tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
            self.assertNotIn("secret", str(cx.exception)); self.assertIn("401", str(cx.exception))
            n = len(self.m.calls)
            with self.assertRaises(RuntimeError):
                tx.ai_notes("t", tx.SAMPLE_TRANSCRIPT, None)
            self.assertEqual(len(self.m.calls), n)   # blocked: no second request
        finally:
            os.environ.pop("OPENROUTER_API_KEY", None)

    # ---- parsing
    def test_parse_variants(self):
        j = json.dumps(GOOD)
        for txt in (j, "```json\n" + j + "\n```", "Here you go:\n" + j + "\nHope that helps", j[:-1].rstrip("}]") if False else j.replace('"]}', '"],}'),
                    j[:len(j) - 40], "<think>hmm</think>" + j,
                    json.dumps({"Meeting Notes": {"Title": "T", "Summary": "S", "Key Points": ["a"], "Action Items": [{"owner": "Bo", "task": "do x"}]}})):
            v = tx._parse_obj(txt)
            self.assertIsNotNone(v, txt[:60])
            n = tx.normalize_notes(v); self.assertTrue(n["summary"] or n["title"])
        n = tx.normalize_notes(tx._parse_obj(json.dumps({"Meeting Notes": {"Title": "T", "Summary": "S", "Action Items": [{"owner": "Bo", "task": "do x"}]}})))
        self.assertEqual(n["action_items"], [{"who": "Bo", "what": "do x", "due": ""}])

    def test_parse_markdown_sections(self):
        v = tx._parse_obj("## Summary\nWe met.\n\n## Key points\n- one\n- two\n\n## Action items\n- Bo to send the file\n")
        n = tx.normalize_notes(v)
        self.assertEqual(n["key_points"], ["one", "two"]); self.assertEqual(n["action_items"][0]["what"], "Bo to send the file")

    def test_parse_garbage(self):
        self.assertIsNone(tx._parse_obj("")); self.assertIsNone(tx._parse_obj("I cannot help with that."))

    # ---- language
    def test_detect_language(self):
        self.assertEqual(tx.detect_language("Necesitamos enviar el correo a los estudiantes mañana, gracias"), "es")
        self.assertEqual(tx.detect_language("We need to send the email to the students tomorrow"), "en")
        self.assertEqual(tx.detect_language(""), "en")

    def test_notes_language_prompt(self):
        es = [("09:00:01", "Mic", "Necesitamos enviar el correo a los estudiantes y la reunión es mañana por la tarde, gracias a todos.")]
        tx.ai_notes("t", es, None)
        self.assertIn("Spanish", self.m.calls[0][1]["messages"][0]["content"])
        tx.settings["notetaker"]["notes_language"] = "en"
        tx.ai_notes("t", es, None)
        self.assertIn("in English", self.m.calls[1][1]["messages"][0]["content"])

    # ---- Work To-Do
    def test_parse_due(self):
        import datetime as dt
        mon = dt.date(2026, 12, 7)   # a Monday
        self.assertEqual(tx.parse_due("Friday 3pm", mon), ("2026-12-11", "15:00"))
        self.assertEqual(tx.parse_due("tomorrow", mon), ("2026-12-08", ""))
        self.assertEqual(tx.parse_due("2026-12-18 9:30 am", mon), ("2026-12-18", "09:30"))
        self.assertEqual(tx.parse_due("viernes", mon), ("2026-12-11", ""))
        self.assertEqual(tx.parse_due("next quarter", mon), ("", ""))

    def _session(self):
        s = tx.nt_state("2026-12-10_090000.txt"); s.update(notes=tx.normalize_notes(GOOD), sent=[], source="ai", status="updated")
        return s

    def test_send_to_todo(self):
        self._session()
        r = tx.send_to_todo("2026-12-10_090000.txt")
        self.assertTrue(r["ok"]); self.assertEqual(r["sent"], 2); self.assertEqual(r["project"], "Inbox")
        t = self.m.tasks[0]
        self.assertEqual(t["title"], "Draft the Spanish version (Maria)"); self.assertEqual(t["source"], "live-transcriber")
        self.assertRegex(t["external_id"], r"^2026-12-10_090000#[0-9a-f]{8}$"); self.assertNotIn("project", t)
        self.assertIn("Student email notices", t["notes"]); self.assertIn("Friday 3pm", t["notes"])
        self.assertRegex(t["due"], r"^\d{4}-\d{2}-\d{2}$"); self.assertEqual(t["due_time"], "15:00")
        self.assertEqual(self.m.tasks[1]["title"], "Set up the mailing list"); self.assertNotIn("due", self.m.tasks[1])
        tx.nt_state("2026-12-10_090000.txt")["sent"] = []        # even with the local list lost, the server dedupes
        r2 = tx.send_to_todo("2026-12-10_090000.txt")
        self.assertEqual((r2["sent"], r2["skipped"]), (0, 2)); self.assertEqual(len(self.m.tasks), 2)  # no duplicates

    def test_send_to_todo_project_setting(self):
        self._session(); tx.settings["notetaker"]["todo_project"] = "Meetings"
        tx.send_to_todo("2026-12-10_090000.txt"); self.assertEqual(self.m.tasks[0]["project"], "Meetings")

    def test_send_to_todo_not_running(self):
        self._session(); tx.TODO_PORT = 1
        r = tx.send_to_todo("2026-12-10_090000.txt")
        self.assertFalse(r["ok"]); self.assertIn("isn't running", r["error"])

    def test_send_to_todo_no_actions(self):
        s = self._session(); s["notes"]["action_items"] = []
        self.assertFalse(tx.send_to_todo("2026-12-10_090000.txt")["ok"])


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Srv(tx.AppServer):
            allow_reuse_address = os.name != "nt"   # Linux keeps the port in TIME_WAIT; on Windows the app already binds exclusively
        cls.srv = Srv(("127.0.0.1", 48299), tx.Handler); cls.srv.daemon_threads = True
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def post(self, path, hdr=None, body=b"{}", host="127.0.0.1:48299"):
        h = {"Content-Type": "application/json", "Host": host, **(hdr or {})}
        try:
            with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:48299" + path, data=body, headers=h, method="POST"), timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    def test_post_needs_header(self):
        for path in ("/api/start", "/api/stop", "/api/settings", "/api/export", "/api/open-folder", "/api/notes/generate",
                     "/api/notes/export", "/api/notes/to-todo"):
            self.assertEqual(self.post(path), 403, path)
        self.assertEqual(self.post("/api/settings", {"X-WorkTodo": "1"}), 403)   # wrong app's header is not enough
        self.assertEqual(self.post("/api/settings", {"X-LiveTranscriber": "1"}, host="evil.test"), 403)
        self.assertEqual(self.post("/api/settings", {"X-LiveTranscriber": "1"}), 200)
        self.assertEqual(self.post("/api/notes/to-todo", {"X-LiveTranscriber": "1"}), 200)

    def test_get_and_page(self):
        with urllib.request.urlopen("http://127.0.0.1:48299/", timeout=5) as r:
            html = r.read().decode()
        self.assertIn("X-LiveTranscriber", html)
        import re
        for m in re.finditer(r'method:"POST"(.{0,40})', html):   # every POST in the page sends the header
            self.assertIn("POST_H", m.group(0), m.group(0))
        self.assertIn('id="nTodo"', html); self.assertIn('id="lang"', html)

    def test_language_setting_saved(self):
        self.assertEqual(self.post("/api/settings", {"X-LiveTranscriber": "1"}, body=b'{"language":"es"}'), 200)
        self.assertEqual(tx.settings["language"], "es")
        self.post("/api/settings", {"X-LiveTranscriber": "1"}, body=b'{"language":"auto"}')
        self.assertEqual(tx.settings["language"], "auto")


class FakeInfo:
    def __init__(self, lang, prob): self.language, self.language_probability = lang, prob


class FakeSeg:
    def __init__(self, t): self.text, self.no_speech_prob = t, 0.0


class FakeModel:
    def __init__(self, detect): self.detect, self.calls = detect, []
    def transcribe(self, audio, language=None, **kw):
        self.calls.append(language)
        lg = language or self.detect[0]
        return iter([FakeSeg("hola" if lg == "es" else "hello")]), FakeInfo(lg, self.detect[1])


class SpeechLanguageTests(unittest.TestCase):
    def setUp(self):
        self.old = (tx._model[0], dict(tx.settings), dict(tx.state)); tx._sticky_lang.clear()
        tx.state["model_name"] = "large-v3-turbo"

    def tearDown(self):
        tx._model[0] = self.old[0]; tx.settings.clear(); tx.settings.update(self.old[1]); tx.state.update(self.old[2])

    def test_modes(self):
        m = FakeModel(("es", 0.9)); tx._model[0] = m
        tx.settings["language"] = "auto"; self.assertEqual(tx.transcribe(b"", 1, "mic", True), "hola")
        self.assertEqual(m.calls, [None]); self.assertEqual(tx._sticky_lang["mic"], "es")
        tx.transcribe(b"", 1, "mic", False); self.assertEqual(m.calls[-1], "es")          # partial reuses the language
        tx.settings["language"] = "en"; tx.transcribe(b"", 1, "mic", True); self.assertEqual(m.calls[-1], "en")
        tx.settings["language"] = "es"; tx.transcribe(b"", 1, "mic", True); self.assertEqual(m.calls[-1], "es")

    def test_other_language_redone(self):
        m = FakeModel(("fr", 0.9)); tx._model[0] = m; tx.settings["language"] = "auto"
        tx.transcribe(b"", 1, "mic", True); self.assertEqual(m.calls, [None, "en"])

    def test_english_only_model(self):
        m = FakeModel(("es", 0.9)); tx._model[0] = m; tx.state["model_name"] = "small.en"; tx.settings["language"] = "auto"
        tx.transcribe(b"", 1, "mic", True); self.assertEqual(m.calls, ["en"])


def tearDownModule():
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
