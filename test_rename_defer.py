#!/usr/bin/env python3
"""T517 延迟改名（DeferredConvRenamer + 低优锁 + 轮询退避重试）单元测试。

全程使用 tempfile.TemporaryDirectory() 与 mock / 隔离 fake helper，
绝不触碰宿主机真实 /tmp/gemini-app-run-state 或 Gemini.app。
"""

from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

WT_DIR = Path(__file__).resolve().parent
CLI_BIN = WT_DIR / "gemini-app-run"


def _load_cli_module():
    loader = importlib.machinery.SourceFileLoader("gemini_app_run_mod", str(CLI_BIN))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


FAKE_HELPER_PY = r'''#!/usr/bin/env python3
import json
import os
import sys
import threading
import time
from pathlib import Path

log_file = Path(os.environ["FAKE_LOG_FILE"])
counter_file = Path(os.environ["FAKE_RENAME_COUNTER_FILE"])
cmd = sys.argv[1] if len(sys.argv) > 1 else ""


def arg_val(flag: str, default: str = "") -> str:
    if flag in sys.argv:
        i = sys.argv.index(flag)
        if i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def append_log(entry: dict) -> None:
    entry["t"] = time.time()
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


if cmd == "resolve-mount":
    d = arg_val("--dir")
    print(json.dumps({"ok": True, "code": 0, "mounted": True, "mount_dir": d, "connected_folders": [d]}, ensure_ascii=False))
    sys.exit(0)

if cmd == "dispatch":
    cid = os.environ.get("FAKE_CONV_ID", "sidebar.conversation.c_defer01")
    d = arg_val("--dir")
    prompt = arg_val("--prompt")
    append_log({"cmd": "dispatch", "conv_id": cid})
    # 从 prompt 中提取 brief.md 路径并在同目录延迟写出 result.md DONE，让轮询循环运行一段时间
    result_path = None
    for tok in prompt.replace("`", " ").replace("，", " ").replace("。", " ").split():
        if tok.endswith("brief.md"):
            brief_p = Path(d) / tok if not Path(tok).is_absolute() else Path(tok)
            result_path = brief_p.parent / "result.md"
            break
    delay_sec = float(os.environ.get("FAKE_DONE_DELAY_SEC", "0.35"))
    if result_path is not None:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess_code = (
            f"import time, pathlib; time.sleep({delay_sec!r}); "
            f"pathlib.Path({str(result_path)!r}).write_text('ok\\nDONE\\n', encoding='utf-8')"
        )
        import subprocess
        subprocess.Popen(
            [sys.executable, "-c", subprocess_code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
    print(json.dumps({
        "ok": True,
        "code": 0,
        "conv_id": cid,
        "mount_dir": d,
        "dispatch_mode": "new_menu",
        "foreground_sec": 0.1,
    }, ensure_ascii=False))
    sys.exit(0)

if cmd == "rename-conv":
    cid = arg_val("--conv-id")
    title = arg_val("--title")
    prev = int(counter_file.read_text(encoding="utf-8").strip()) if counter_file.is_file() else 0
    cur = prev + 1
    counter_file.write_text(str(cur), encoding="utf-8")
    append_log({"cmd": "rename-conv", "conv_id": cid, "title": title, "attempt": cur})
    fail_until = int(os.environ.get("FAKE_RENAME_FAIL_UNTIL", "0"))
    if cur <= fail_until:
        print(json.dumps({
            "ok": False,
            "code": 14,
            "error": "点击重命名后未找到标题输入框(AXTextField)，已自动尝试关闭残留弹窗",
            "conv_id": cid,
            "conv_found": True,
            "renamed": False,
        }, ensure_ascii=False))
        sys.exit(14)
    print(json.dumps({
        "ok": True,
        "code": 0,
        "conv_id": cid,
        "conv_found": True,
        "renamed": True,
        "conv_title": title,
    }, ensure_ascii=False))
    sys.exit(0)

if cmd == "conv-status":
    cid = arg_val("--conv-id")
    print(json.dumps({"ok": True, "code": 0, "conv_id": cid, "conv_found": True, "in_progress": True}, ensure_ascii=False))
    sys.exit(0)

if cmd == "dismiss-backup-prompt":
    print(json.dumps({"ok": True, "code": 0, "dismissed": False}, ensure_ascii=False))
    sys.exit(0)

if cmd == "read-model":
    print(json.dumps({"ok": True, "code": 0, "model_readable": False, "model_tier": ""}, ensure_ascii=False))
    sys.exit(0)

print(json.dumps({"ok": True, "code": 0}, ensure_ascii=False))
sys.exit(0)
'''


class TestDeferredConvRenamerUnit(unittest.TestCase):
    """直接 mock run_helper_json 测试延迟改名控制器与锁机制。"""

    @classmethod
    def setUpClass(cls):
        cls.mod = _load_cli_module()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="t517-rename-unit-")
        self.state_dir = Path(self.tmp.name) / "state"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._orig_state_dir = self.mod.STATE_DIR
        self._orig_lock_dir = self.mod.LOCK_QUEUE_DIR
        self._orig_lock_file = self.mod.LOCK_FILE
        self.mod.STATE_DIR = self.state_dir
        self.mod.LOCK_QUEUE_DIR = self.state_dir / "lock-queue"
        self.mod.LOCK_FILE = self.state_dir / "dispatch.lock"

    def tearDown(self):
        self.mod.STATE_DIR = self._orig_state_dir
        self.mod.LOCK_QUEUE_DIR = self._orig_lock_dir
        self.mod.LOCK_FILE = self._orig_lock_file
        self.tmp.cleanup()

    def test_retry_code14_then_succeeds_stops_retrying(self):
        """helper 首次返回 code=14、第二次成功 -> 重试至成功即停止，不打告警。"""
        calls = []
        responses = [
            (14, {"ok": False, "code": 14, "error": "点击重命名后未找到标题输入框(AXTextField)"}),
            (0, {"ok": True, "code": 0, "renamed": True}),
        ]

        def fake_run_helper(args, timeout_sec=None):
            calls.append((list(args), timeout_sec))
            return responses[len(calls) - 1]

        t0 = 1000.0
        renamer = self.mod.DeferredConvRenamer(
            "T517·测试标题",
            "sidebar.conversation.c_01",
            dispatched_at=t0,
            delays=(20.0, 60.0, 150.0),
        )
        stderr_buf = io.StringIO()
        with mock.patch.object(self.mod, "run_helper_json", side_effect=fake_run_helper), contextlib.redirect_stderr(stderr_buf):
            # 20s 前不触发
            self.assertFalse(renamer.maybe_try(t0 + 0.0))
            self.assertFalse(renamer.maybe_try(t0 + 19.9))
            self.assertEqual(len(calls), 0)

            # 第 1 次（20s）：返回 code=14，不刷告警
            self.assertTrue(renamer.maybe_try(t0 + 20.0))
            self.assertEqual(len(calls), 1)
            self.assertFalse(renamer.done)
            self.assertEqual(stderr_buf.getvalue(), "")

            # 60s 前不触发第 2 次
            self.assertFalse(renamer.maybe_try(t0 + 59.9))
            self.assertEqual(len(calls), 1)

            # 第 2 次（60s）：成功
            self.assertTrue(renamer.maybe_try(t0 + 60.0))
            self.assertEqual(len(calls), 2)
            self.assertTrue(renamer.done)
            self.assertEqual(renamer.last_error, "")

            # 后续轮询和任务结束都不再重试
            self.assertFalse(renamer.maybe_try(t0 + 150.0))
            self.assertFalse(renamer.finalize(conv_alive=True))
            self.assertEqual(len(calls), 2)
            self.assertEqual(stderr_buf.getvalue(), "")

    def test_all_attempts_fail_emits_single_warning_only(self):
        """全部重试（轮询 3 次 + 任务结束补试 1 次）均失败 -> 只打 1 行告警。"""
        calls = []

        def fake_run_helper(args, timeout_sec=None):
            calls.append(list(args))
            return (14, {"ok": False, "code": 14, "error": "点击重命名后未找到标题输入框(AXTextField)"})

        t0 = 2000.0
        renamer = self.mod.DeferredConvRenamer(
            "T517·全败测试",
            "sidebar.conversation.c_02",
            dispatched_at=t0,
            delays=(20.0, 60.0, 150.0),
        )
        stderr_buf = io.StringIO()
        with mock.patch.object(self.mod, "run_helper_json", side_effect=fake_run_helper), contextlib.redirect_stderr(stderr_buf):
            self.assertTrue(renamer.maybe_try(t0 + 20.0))
            self.assertTrue(renamer.maybe_try(t0 + 60.0))
            self.assertTrue(renamer.maybe_try(t0 + 150.0))
            # 轮询期超过 3 次后不再尝试，且中途未打告警
            self.assertFalse(renamer.maybe_try(t0 + 300.0))
            self.assertEqual(len(calls), 3)
            self.assertEqual(stderr_buf.getvalue(), "")

            # 任务结束会话仍在 -> 补试 1 次，仍失败则只输出 1 行告警
            self.assertTrue(renamer.finalize(conv_alive=True))
            self.assertEqual(len(calls), 4)
            # 重复调用 finalize 幂等
            self.assertFalse(renamer.finalize(conv_alive=True))
            self.assertEqual(len(calls), 4)

        warn_lines = [ln for ln in stderr_buf.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(warn_lines), 1, warn_lines)
        self.assertIn("重命名会话", warn_lines[0])
        self.assertIn("不影响任务继续", warn_lines[0])
        self.assertIn("已尝试 4 次", warn_lines[0])
        self.assertFalse(renamer.done)

    def test_no_conv_title_never_calls_rename(self):
        """未传 --conv-title -> 从不调用 rename-conv，不打告警。"""
        t0 = 3000.0
        renamer = self.mod.DeferredConvRenamer("", "sidebar.conversation.c_03", dispatched_at=t0)
        stderr_buf = io.StringIO()
        with mock.patch.object(self.mod, "run_helper_json") as m_helper, contextlib.redirect_stderr(stderr_buf):
            self.assertFalse(renamer.maybe_try(t0 + 20.0))
            self.assertFalse(renamer.maybe_try(t0 + 60.0))
            self.assertFalse(renamer.maybe_try(t0 + 150.0))
            self.assertFalse(renamer.finalize(conv_alive=True))
            m_helper.assert_not_called()
        self.assertEqual(stderr_buf.getvalue(), "")

    def test_rename_acquires_low_priority_fair_lock(self):
        """延迟改名必须持 fair_lock('rename-conv', LOCK_PRIORITY_LOW, ...)。"""
        lock_calls = []

        @contextlib.contextmanager
        def fake_fair_lock(action, priority=None, **kwargs):
            lock_calls.append((action, priority, kwargs))
            yield True

        t0 = 4000.0
        renamer = self.mod.DeferredConvRenamer(
            "T517·锁检查",
            "sidebar.conversation.c_04",
            dispatched_at=t0,
            delays=(20.0,),
        )
        with (
            mock.patch.object(self.mod, "fair_lock", side_effect=fake_fair_lock),
            mock.patch.object(self.mod, "run_helper_json", return_value=(0, {"ok": True, "code": 0, "renamed": True})),
        ):
            self.assertTrue(renamer.maybe_try(t0 + 20.0))
            self.assertTrue(renamer.done)

        self.assertEqual(len(lock_calls), 1)
        self.assertEqual(lock_calls[0][0], "rename-conv")
        self.assertEqual(lock_calls[0][1], self.mod.LOCK_PRIORITY_LOW)

    def test_reset_on_redispatch_restarts_schedule(self):
        """重派切新会话后 reset 重置退避计时，新会话走同一套延迟逻辑。"""
        calls = []

        def fake_run_helper(args, timeout_sec=None):
            calls.append(list(args))
            cid = args[args.index("--conv-id") + 1]
            if cid == "sidebar.conversation.c_old":
                return (14, {"ok": False, "code": 14, "error": "not ready"})
            return (0, {"ok": True, "code": 0, "renamed": True})

        t0 = 5000.0
        renamer = self.mod.DeferredConvRenamer("T517·重派测试", "sidebar.conversation.c_old", dispatched_at=t0, delays=(20.0, 60.0))
        with mock.patch.object(self.mod, "run_helper_json", side_effect=fake_run_helper):
            self.assertTrue(renamer.maybe_try(t0 + 20.0))
            self.assertFalse(renamer.done)
            renamer.reset("sidebar.conversation.c_new", now=t0 + 30.0)
            # 新会话 20s 未到不触发
            self.assertFalse(renamer.maybe_try(t0 + 49.0))
            self.assertEqual(len(calls), 1)
            # 新会话满 20s 触发并成功
            self.assertTrue(renamer.maybe_try(t0 + 50.0))
            self.assertTrue(renamer.done)
            self.assertEqual(len(calls), 2)
            self.assertIn("sidebar.conversation.c_new", calls[1])


class TestDeferredConvRenamerE2E(unittest.TestCase):
    """通过隔离的 fake helper 验证 cmd_run 端到端延迟改名行为。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="t517-rename-e2e-")
        self.root = Path(self.tmp.name)
        self.proj = self.root / "proj"
        self.proj.mkdir()
        self.brief = self.root / "brief.md"
        self.brief.write_text("# test brief\n", encoding="utf-8")
        self.state_dir = self.root / "state"
        self.state_dir.mkdir()
        self.helper = self.root / "fake_helper.py"
        self.helper.write_text(FAKE_HELPER_PY, encoding="utf-8")
        self.helper.chmod(self.helper.stat().st_mode | stat.S_IXUSR)
        self.log_file = self.root / "helper.jsonl"
        self.counter_file = self.root / "rename_count.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def _run_cli(self, extra_args: list[str], extra_env: dict[str, str]) -> subprocess.CompletedProcess:
        if self.log_file.exists():
            self.log_file.unlink()
        if self.counter_file.exists():
            self.counter_file.unlink()
        env = os.environ.copy()
        env.update({
            "GEMINI_APP_RUN_STATE_DIR": str(self.state_dir),
            "GEMINI_APP_RUN_HELPER_BIN": str(self.helper),
            "GEMINI_APP_RUN_AUTO_DELETE_CONVS": "0",
            "GEMINI_APP_RUN_CONTINUE_CHECK_SEC": "60",
            "GEMINI_APP_RUN_BACKUP_CHECK_SEC": "60",
            "FAKE_LOG_FILE": str(self.log_file),
            "FAKE_RENAME_COUNTER_FILE": str(self.counter_file),
        })
        env.update(extra_env)
        return subprocess.run(
            [str(CLI_BIN), "--dir", str(self.proj), "--brief", str(self.brief), "--timeout", "1", "--poll", "0.05", *extra_args],
            env=env,
            capture_output=True,
            text=True,
        )

    def _read_logs(self) -> list[dict]:
        if not self.log_file.is_file():
            return []
        return [json.loads(ln) for ln in self.log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def test_e2e_retry_code14_then_success_and_no_title_skip(self):
        """端到端：首次 code=14 第二次成功即停；不传 --conv-title 不调重命名。"""
        # 1) 不传 --conv-title 与 --line
        p0 = self._run_cli([], {"FAKE_CONV_ID": "sidebar.conversation.c_notitle", "FAKE_DONE_DELAY_SEC": "0.15"})
        self.assertEqual(p0.returncode, 0, (p0.stdout, p0.stderr))
        self.assertEqual([r for r in self._read_logs() if r["cmd"] == "rename-conv"], [])

        # 2) 传 --conv-title：首次 code=14、第二次成功即停
        p1 = self._run_cli(
            ["--conv-title", "T517·端到端重试"],
            {
                "FAKE_CONV_ID": "sidebar.conversation.c_retry2",
                "FAKE_RENAME_FAIL_UNTIL": "1",
                "FAKE_DONE_DELAY_SEC": "1.2",
                "GEMINI_APP_RUN_RENAME_DELAYS_SEC": "0.1,0.4,0.7",
            },
        )
        self.assertEqual(p1.returncode, 0, (p1.stdout, p1.stderr))
        logs = self._read_logs()
        dispatch_ts = next(r["t"] for r in logs if r["cmd"] == "dispatch")
        rename_logs = [r for r in logs if r["cmd"] == "rename-conv"]
        self.assertEqual(len(rename_logs), 2, rename_logs)
        self.assertGreaterEqual(rename_logs[0]["t"] - dispatch_ts, 0.08)
        self.assertNotIn("重命名会话", p1.stderr)

    def test_e2e_all_retries_fail_warns_once_task_succeeds(self):
        """端到端：全部重试失败只打 1 行告警，任务仍正常退出 0 且产出结果。"""
        p = self._run_cli(
            ["--conv-title", "T517·全败告警一次"],
            {
                "FAKE_CONV_ID": "sidebar.conversation.c_allfail",
                "FAKE_RENAME_FAIL_UNTIL": "99",
                "FAKE_DONE_DELAY_SEC": "2.2",
                "GEMINI_APP_RUN_RENAME_DELAYS_SEC": "0.1,0.4,0.7",
            },
        )
        self.assertEqual(p.returncode, 0, (p.stdout, p.stderr))
        self.assertTrue(Path(p.stdout.strip()).is_file())
        rename_logs = [r for r in self._read_logs() if r["cmd"] == "rename-conv"]
        self.assertEqual(len(rename_logs), 4, rename_logs)
        warn_lines = [ln for ln in p.stderr.splitlines() if "警告：重命名会话" in ln]
        self.assertEqual(len(warn_lines), 1, warn_lines)


if __name__ == "__main__":
    unittest.main(verbosity=2)
