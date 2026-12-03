import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import token_analytics as ta  # noqa: E402


class TestSchemaAndGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp, "db.sqlite3")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_fresh_db_stamped_and_constraints_enforced(self):
        conn = ta.init_db(self.db_path)
        self.assertEqual(conn.execute("PRAGMA user_version;").fetchone()[0], 1)

        with conn:
            conn.execute(
                "INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at) "
                "VALUES ('agy', '/a.jsonl', 'discovered', 1.0, 10, '2026-01-01T00:00:00Z');"
            )
            conn.execute(
                "INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, "
                "input_tokens, cache_read_tokens, output_tokens, turns) "
                "VALUES ('agy', '/a.jsonl', '2026-01-01', 10, 'Gemini', 'default', 100, 20, 30, 2);"
            )

        total = conn.execute("SELECT total_tokens FROM file_aggregates;").fetchone()[0]
        self.assertEqual(total, 150)

        with self.assertRaises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    "INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, "
                    "input_tokens, cache_read_tokens, output_tokens, turns) "
                    "VALUES ('agy', '/a.jsonl', '2026-01-01', 10, 'Gemini', 'default', 1, 0, 0, 1);"
                )

        with self.assertRaises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    "INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at) "
                    "VALUES ('agy', '/b.jsonl', 'bogus', 1.0, 10, '2026-01-01T00:00:00Z');"
                )

        with self.assertRaises(sqlite3.IntegrityError):
            with conn:
                conn.execute(
                    "INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, "
                    "input_tokens, cache_read_tokens, output_tokens, turns) "
                    "VALUES ('agy', '/a.jsonl', '2026-01-01', 24, 'Gemini', 'default', 1, 0, 0, 1);"
                )
        conn.close()

    def test_legacy_db_and_wrong_version_refused(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE file_meta (file_path TEXT PRIMARY KEY, mtime REAL, size INTEGER, processed_at TEXT);")
        conn.execute("CREATE TABLE file_aggregates (file_path TEXT);")
        conn.close()

        with self.assertRaises(RuntimeError):
            ta.init_db(self.db_path)

        db2 = os.path.join(self.tmp, "v2.sqlite3")
        c2 = ta.init_db(db2)
        c2.execute("PRAGMA user_version = 99;")
        c2.commit()
        c2.close()
        with self.assertRaises(RuntimeError):
            ta.init_db(db2)


class TestParsersAndD12Invariants(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp, "db.sqlite3")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_agy_parser_fidelity(self):
        p = os.path.join(self.tmp, "transcript.jsonl")
        with open(p, "w", encoding="utf-8") as fp:
            fp.write('{"source":"MODEL","status":"DONE","model":"gemini-2.5-pro-high","input_tokens":10,"cache_read_tokens":5,"output_tokens":3,"created_at":"2026-01-02T10:00:00Z"}\n')
            fp.write('{"source":"USER","status":"DONE"}\n')
            fp.write('not-json\n')
        recs = ta.parse_transcript_file(p)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["cli_name"], "agy")
        self.assertEqual(recs[0]["reasoning_tier"], "high")
        self.assertEqual(recs[0]["total_tokens"], 18)
        self.assertEqual(recs[0]["turns"], 1)

    def test_d12_imported_history_invariants(self):
        conn = ta.init_db(self.db_path)
        reappear_file = os.path.join(self.tmp, "reappear.jsonl")
        with open(reappear_file, "w", encoding="utf-8") as fp:
            fp.write('{"source":"MODEL","status":"DONE","model":"gpt-4o","input_tokens":50,"cache_read_tokens":0,"output_tokens":10,"created_at":"2026-01-02T10:00:00Z"}\n')
        st = os.stat(reappear_file)

        deleted_file = os.path.join(self.tmp, "deleted.jsonl")
        with conn:
            for fpath, m, s in [(reappear_file, st.st_mtime, st.st_size), (deleted_file, 1.0, 10)]:
                conn.execute(
                    "INSERT INTO file_meta (cli_name, file_path, origin, mtime, size, processed_at) "
                    "VALUES ('agy', ?, 'imported', ?, ?, '2026-01-01T00:00:00Z');",
                    (fpath, m, s),
                )
                conn.execute(
                    "INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, "
                    "input_tokens, cache_read_tokens, output_tokens, turns) "
                    "VALUES ('agy', ?, '2026-01-01', 10, 'GPT', 'default', 100, 0, 20, 2);",
                    (fpath,),
                )

        # Unchanged reappeared file flips to discovered before stat gate; deleted imported file survives rebuild
        ta._sync_files_to_db(conn, [reappear_file], ta.parse_transcript_file, cli_name="agy", rebuild=False)
        orig_reappear = conn.execute(
            "SELECT origin FROM file_meta WHERE cli_name='agy' AND file_path=?;", (reappear_file,)
        ).fetchone()[0]
        self.assertEqual(orig_reappear, "discovered")

        # Modified file with prior aggregates parsing to 0 records preserves aggregates & mtime/size
        with open(reappear_file, "w", encoding="utf-8") as fp:
            fp.write("")
        ta._sync_files_to_db(conn, [reappear_file], ta.parse_transcript_file, cli_name="agy", rebuild=False)
        tot_deleted = conn.execute(
            "SELECT total_tokens FROM file_aggregates WHERE cli_name='agy' AND file_path=?;", (deleted_file,)
        ).fetchone()[0]
        self.assertEqual(tot_deleted, 120)
        tot_reappear = conn.execute(
            "SELECT total_tokens FROM file_aggregates WHERE cli_name='agy' AND file_path=?;", (reappear_file,)
        ).fetchone()[0]
        self.assertEqual(tot_reappear, 120)

        # Incomplete discovery skips pruning
        ta._sync_files_to_db(conn, [], ta.parse_transcript_file, cli_name="agy", discovery_complete=False)
        cnt = conn.execute("SELECT COUNT(*) FROM file_meta WHERE cli_name='agy';").fetchone()[0]
        self.assertEqual(cnt, 2)

        # rebuild=True preserves origin='imported' (deleted_file) while purging discovered rows
        ta._sync_files_to_db(conn, [], ta.parse_transcript_file, cli_name="agy", rebuild=True)
        origins = conn.execute("SELECT file_path, origin FROM file_meta WHERE cli_name='agy';").fetchall()
        self.assertEqual(origins, [(deleted_file, "imported")])
        conn.close()

    def test_qwen_parser_discovery_and_os_walk_onerror(self):
        qwen_root = os.path.join(self.tmp, "qwen_proj")
        chats_dir = os.path.join(qwen_root, "p1", "chats")
        usage_dir = os.path.join(qwen_root, "p1", "usage")
        unreadable_dir = os.path.join(qwen_root, "p1", "locked")
        os.makedirs(chats_dir)
        os.makedirs(usage_dir)
        os.makedirs(unreadable_dir)

        chat_file = os.path.join(chats_dir, "s1.jsonl")
        with open(chat_file, "w", encoding="utf-8") as fp:
            fp.write(json.dumps({
                "type": "assistant",
                "model": "qwen/qwen3-coder:free",
                "timestamp": "2026-01-02T10:00:00Z",
                "usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 20, "candidatesTokenCount": 10},
                "message": {"parts": [{"text": "Done."}]},
            }) + "\n")
            fp.write(json.dumps({
                "type": "assistant",
                "model": "qwen/qwen3-coder:free",
                "timestamp": "2026-01-02T10:01:00Z",
                "usageMetadata": {"promptTokenCount": 50, "cachedContentTokenCount": 0, "candidatesTokenCount": 5},
                "message": {"parts": [{"functionCall": {"name": "ls"}}]},
            }) + "\n")

        # usage/ should be excluded
        with open(os.path.join(usage_dir, "ledger.jsonl"), "w", encoding="utf-8") as fp:
            fp.write("{}\n")

        os.chmod(unreadable_dir, 0o000)
        try:
            errs: list[str] = []
            found = ta.discover_qwen_chat_files(qwen_root, errors=errs)
            self.assertEqual(found, [chat_file])
            self.assertGreaterEqual(len(errs), 1)
        finally:
            os.chmod(unreadable_dir, 0o755)

        recs = ta.parse_qwen_chat_file(chat_file)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]["cli_name"], "qwen")
        self.assertEqual(recs[0]["turns"], 1)  # only final answer counts as a turn
        self.assertEqual(recs[0]["total_tokens"], 165)

        # AGY os.walk onerror
        agy_root = os.path.join(self.tmp, "agy_brain")
        agy_locked = os.path.join(agy_root, "locked")
        os.makedirs(agy_locked)
        os.chmod(agy_locked, 0o000)
        try:
            agy_errs: list[str] = []
            ta.discover_transcript_files(agy_root, errors=agy_errs)
            self.assertGreaterEqual(len(agy_errs), 1)
        finally:
            os.chmod(agy_locked, 0o755)


class TestMigrationAndCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.db_path = os.path.join(self.tmp, "db.sqlite3")
        self.legacy_db = os.path.join(self.tmp, ".token_cache.sqlite3")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _create_legacy_db(self):
        c = sqlite3.connect(self.legacy_db)
        c.execute("CREATE TABLE file_meta (file_path TEXT PRIMARY KEY, mtime REAL, size INTEGER, processed_at TEXT);")
        c.execute(
            "CREATE TABLE file_aggregates (file_path TEXT, date TEXT, hour INTEGER, model TEXT, "
            "reasoning_tier TEXT, input_tokens INTEGER, cache_read_tokens INTEGER, output_tokens INTEGER, "
            "total_tokens INTEGER, turns INTEGER);"
        )
        c.execute("INSERT INTO file_meta VALUES ('/old/a.jsonl', 1.0, 10, '2026-01-01T00:00:00Z');")
        c.execute("INSERT INTO file_aggregates VALUES ('/old/a.jsonl', '2026-01-01', 9, 'Gemini', 'default', 10, 2, 3, 15, 1);")
        c.execute("INSERT INTO file_aggregates VALUES ('/old/a.jsonl', '2026-01-01', 9, 'Gemini', 'default', 20, 0, 5, 25, 1);")
        c.execute("INSERT INTO file_aggregates VALUES ('/orphan.jsonl', '2026-01-01', 9, 'Gemini', 'default', 5, 0, 0, 5, 1);")
        c.commit()
        c.close()

    def test_migration_groups_duplicates_preserves_source_and_guards_rerun(self):
        self._create_legacy_db()
        before_sha = hashlib.sha256(open(self.legacy_db, "rb").read()).hexdigest()

        conn = ta.init_db(self.db_path)
        ta.migrate_from_legacy_agy(conn, self.legacy_db, force=False)
        rows = conn.execute("SELECT total_tokens, turns FROM file_aggregates WHERE cli_name='agy';").fetchall()
        self.assertEqual(rows, [(40, 2)])
        after_sha = hashlib.sha256(open(self.legacy_db, "rb").read()).hexdigest()
        self.assertEqual(before_sha, after_sha)

        # Simulate discovered row -> rerun refused without force
        with conn:
            conn.execute("UPDATE file_meta SET origin='discovered' WHERE cli_name='agy';")
        with self.assertRaises(RuntimeError):
            ta.migrate_from_legacy_agy(conn, self.legacy_db, force=False)

        # Simulate newer processed_at on imported row -> rerun refused without force, allowed with force=True
        with conn:
            conn.execute("UPDATE file_meta SET origin='imported', processed_at='2099-01-01T00:00:00Z' WHERE cli_name='agy';")
        with self.assertRaises(RuntimeError):
            ta.migrate_from_legacy_agy(conn, self.legacy_db, force=False)
        ta.migrate_from_legacy_agy(conn, self.legacy_db, force=True)
        conn.close()

        # Invalid hour in legacy DB fails loudly
        bad_db = os.path.join(self.tmp, "bad_hour.sqlite3")
        bc = sqlite3.connect(bad_db)
        bc.execute("CREATE TABLE file_meta (file_path TEXT PRIMARY KEY, mtime REAL, size INTEGER, processed_at TEXT);")
        bc.execute("CREATE TABLE file_aggregates (file_path TEXT, date TEXT, hour INTEGER, model TEXT, reasoning_tier TEXT, input_tokens INTEGER, cache_read_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER, turns INTEGER);")
        bc.execute("INSERT INTO file_meta VALUES ('/old/a.jsonl', 1.0, 10, '2026-01-01T00:00:00Z');")
        bc.execute("INSERT INTO file_aggregates VALUES ('/old/a.jsonl', '2026-01-01', 25, 'Gemini', 'default', 10, 0, 0, 10, 1);")
        bc.commit()
        bc.close()
        tconn = ta.init_db(os.path.join(self.tmp, "t2.sqlite3"))
        with self.assertRaises(RuntimeError):
            ta.migrate_from_legacy_agy(tconn, bad_db, force=False)
        tconn.close()

        # NULL PK column in legacy DB fails loudly
        null_db = os.path.join(self.tmp, "null_pk.sqlite3")
        nc = sqlite3.connect(null_db)
        nc.execute("CREATE TABLE file_meta (file_path TEXT PRIMARY KEY, mtime REAL, size INTEGER, processed_at TEXT);")
        nc.execute("CREATE TABLE file_aggregates (file_path TEXT, date TEXT, hour INTEGER, model TEXT, reasoning_tier TEXT, input_tokens INTEGER, cache_read_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER, turns INTEGER);")
        nc.execute("INSERT INTO file_meta VALUES ('/old/a.jsonl', 1.0, 10, '2026-01-01T00:00:00Z');")
        nc.execute("INSERT INTO file_aggregates VALUES ('/old/a.jsonl', NULL, 10, 'Gemini', 'default', 10, 0, 0, 10, 1);")
        nc.commit()
        nc.close()
        tconn2 = ta.init_db(os.path.join(self.tmp, "t3.sqlite3"))
        with self.assertRaises(RuntimeError):
            ta.migrate_from_legacy_agy(tconn2, null_db, force=False)
        tconn2.close()

    def test_cli_sync_none_write_free_and_validation(self):
        out_html = os.path.join(self.tmp, "out.html")
        # Missing DB under --sync=none -> hard error
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)

        # Populate DB with a DB-only provider 'codex'
        conn = ta.init_db(self.db_path)
        with conn:
            conn.execute("INSERT INTO file_meta VALUES ('codex', '/c.jsonl', 'discovered', 1.0, 10, '2026-01-01T00:00:00Z');")
            conn.execute("INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, input_tokens, cache_read_tokens, output_tokens, turns) VALUES ('codex', '/c.jsonl', '2026-01-01', 8, 'Codex', 'default', 100, 0, 20, 1);")
        conn.close()

        sha_before = hashlib.sha256(open(self.db_path, "rb").read()).hexdigest()
        mtime_before = os.stat(self.db_path).st_mtime_ns

        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("Network called in --offline")):
            with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--mode=codex", "--output", out_html, "--no-open", "--offline"]):
                self.assertEqual(ta.main(), 0)

        sha_after = hashlib.sha256(open(self.db_path, "rb").read()).hexdigest()
        mtime_after = os.stat(self.db_path).st_mtime_ns
        self.assertEqual(sha_before, sha_after)
        self.assertEqual(mtime_before, mtime_after)
        self.assertTrue(os.path.isfile(out_html))

        # Unknown provider rejected
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=bogus", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)

        # --sync=none combined with --rebuild or --migrate-from rejected
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--rebuild=agy", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--migrate-from", self.legacy_db, "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)

        # Nonexistent explicit --agy-dir / --qwen-dir rejected
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--agy-dir", "/nonexistent/agy/path", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)

        # --force-migrate without --migrate-from or without agy in --sync rejected
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--force-migrate", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--migrate-from", self.legacy_db, "--force-migrate", "--sync=qwen", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)

        # --exclude-tabs and unknown --mode rejection
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--mode=unknown_cli", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 1)
        with mock.patch.object(sys, "argv", ["prog", "--db", self.db_path, "--sync=none", "--exclude-tabs=codex", "--output", out_html, "--no-open", "--offline"]):
            self.assertEqual(ta.main(), 0)

        # Tab ordering: registry order first (agy, qwen), DB-only sorted last (codex)
        conn = ta.init_db(self.db_path)
        with conn:
            conn.execute("INSERT INTO file_meta VALUES ('agy', '/a.jsonl', 'discovered', 1.0, 10, '2026-01-01T00:00:00Z');")
            conn.execute("INSERT INTO file_aggregates (cli_name, file_path, date, hour, model, reasoning_tier, input_tokens, cache_read_tokens, output_tokens, turns) VALUES ('agy', '/a.jsonl', '2026-01-01', 8, 'Gemini', 'default', 10, 0, 5, 1);")
        ordered = list(ta.query_analytics_data_with_providers(conn).get("providers", {}).keys())
        self.assertEqual(ordered, ["agy", "codex"])
        conn.close()


class TestNodeDOMHarness(unittest.TestCase):
    def test_js_boot_and_switch_provider_under_node(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.fail("node binary not found on PATH (required for D13 JS runtime harness)")

        with tempfile.TemporaryDirectory() as tmp:
            html_path = os.path.join(tmp, "report.html")
            payload = {
                "providers": {
                    "agy": {
                        "display_name": "Antigravity",
                        "badge": "AGY // METRICS",
                        "empty_state": "NO AGY",
                        "color": "#3498db",
                        "daily": {"2026-01-01": {"Gemini": {"input_tokens": 10, "cache_read_tokens": 0, "output_tokens": 5, "total_tokens": 15, "turns": 1}}},
                        "hourly": {"2026-01-01": {"10": {"Gemini": {"input_tokens": 10, "cache_read_tokens": 0, "output_tokens": 5, "total_tokens": 15, "turns": 1}}}},
                        "models": [{"key": "Gemini", "model": "Gemini", "tier": "default", "color": "#38bdf8"}],
                    },
                    "codex": {
                        "display_name": "Codex",
                        "badge": "CODEX // METRICS",
                        "empty_state": "NO CODEX",
                        "color": "#888",
                        "daily": {},
                        "hourly": {},
                        "models": [],
                    },
                },
                "openrouter_models": [],
                "fx_rates": {"USD": 1.0, "AUD": None},
            }
            ta.generate_html_report(payload, html_path)
            html = open(html_path, "r", encoding="utf-8").read()
            scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
            self.assertEqual(len(scripts), 1)

            harness = os.path.join(tmp, "harness.js")
            with open(harness, "w", encoding="utf-8") as fp:
                fp.write(
                    """
const elements = {};
function makeEl(id) {
  return {
    id,
    innerHTML: '',
    textContent: '',
    value: '',
    dataset: {},
    style: {},
    children: [],
    classList: { toggle() {}, add() {}, remove() {} },
    appendChild(c) { this.children.push(c); return c; },
    insertBefore(c) { this.children.push(c); return c; },
    querySelector() { return null; },
    querySelectorAll() { return []; },
    addEventListener() {},
  };
}
global.document = {
  getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
  createElement(tag) { return makeEl(tag); },
  querySelectorAll() { return []; },
};
global.window = { addEventListener() {} };
global.echarts = {
  init() { return { setOption() {}, on() {}, dispose() {}, resize() {} }; },
};
"""
                    + scripts[0]
                    + "\nswitchProvider('codex');\n"
                    + "if (elements['logo-tag'].textContent !== 'CODEX // METRICS') throw new Error('logo-tag mismatch: ' + elements['logo-tag'].textContent);\n"
                )

            res = subprocess.run([node_bin, harness], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            # Single-provider, zero-tab, and missing-echarts banner cases
            for name, p_payload, with_echarts, extra_assert in [
                ("single", {"providers": {"agy": payload["providers"]["agy"]}, "openrouter_models": [], "fx_rates": {"USD": 1.0, "AUD": None}}, True,
                 "if (elements['logo-tag'].textContent !== 'AGY // METRICS') throw new Error('single logo-tag mismatch');\n"),
                ("zero_tab", {"providers": {}, "openrouter_models": [], "fx_rates": {"USD": 1.0, "AUD": None}}, True,
                 "if (elements['logo-tag'].textContent !== 'NO DATA // METRICS') throw new Error('zero_tab logo-tag mismatch');\n"
                 "if (!elements['weekly-chart'].innerHTML.includes('NO PROVIDER DATA AVAILABLE')) throw new Error('zero_tab banner missing');\n"),
                ("no_echarts", {"providers": {"agy": payload["providers"]["agy"]}, "openrouter_models": [], "fx_rates": {"USD": 1.0, "AUD": None}}, False,
                 "if (!elements['weekly-chart'].innerHTML.includes('CHARTS UNAVAILABLE (ECHARTS CDN NOT LOADED)')) throw new Error('no_echarts banner missing');\n"),
            ]:
                p_html = os.path.join(tmp, f"{name}.html")
                ta.generate_html_report(p_payload, p_html)
                with open(p_html, "r", encoding="utf-8") as fp:
                    s_blocks = re.findall(r"<script>(.*?)</script>", fp.read(), flags=re.DOTALL)
                h_path = os.path.join(tmp, f"{name}.js")
                echarts_stub = "global.echarts = { init() { return { setOption() {}, on() {}, dispose() {}, resize() {} }; } };\n" if with_echarts else "delete global.echarts;\n"
                with open(h_path, "w", encoding="utf-8") as fp:
                    fp.write(
                        """
const elements = {};
function makeEl(id) {
  return {
    id, innerHTML: '', textContent: '', value: '', dataset: {}, style: {}, children: [],
    classList: { toggle() {}, add() {}, remove() {} },
    appendChild(c) { this.children.push(c); return c; },
    insertBefore(c) { this.children.push(c); return c; },
    querySelector() { return null; }, querySelectorAll() { return []; }, addEventListener() {},
  };
}
global.document = {
  getElementById(id) { if (!elements[id]) elements[id] = makeEl(id); return elements[id]; },
  createElement(tag) { return makeEl(tag); }, querySelectorAll() { return []; },
};
global.window = { addEventListener() {} };
"""
                        + echarts_stub
                        + s_blocks[0]
                        + extra_assert
                    )
                r = subprocess.run([node_bin, h_path], capture_output=True, text=True, check=False)
                self.assertEqual(r.returncode, 0, msg=f"{name}: {r.stderr}")


if __name__ == "__main__":
    unittest.main()
