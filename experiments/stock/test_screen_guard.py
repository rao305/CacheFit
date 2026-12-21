"""Offline regression tests. No model, tokenizer, or macOS utilities required."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, call, patch

import run


class GuardTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.counter = stack.enter_context(patch.object(run, 'swapouts', return_value=17))
        self.free = stack.enter_context(patch.object(run, 'free_memory_percent', return_value=50))
        self.pids = stack.enter_context(patch.object(run, 'running_pids', return_value={}))
        # Mocked children have no real group; never let a Mock PID reach the kernel.
        self.killpg = stack.enter_context(patch.object(run.os, 'killpg', side_effect=ProcessLookupError))

    def check_aborted(self, pattern):
        dest = self.root / 'out'
        with patch.object(sys, 'argv', ['run.py', '--model', 'fake', '--output', str(dest)]), \
                patch.object(sys, 'platform', 'darwin'), \
                patch.object(run, 'sha256', return_value=run.MODEL_SHA256), \
                patch.object(run.shutil, 'which', return_value='cli'), \
                patch.object(run.subprocess, 'check_output', side_effect=[
                    'commit ' + run.RUNTIME_COMMIT, 'chip', '42', 'OS']), \
                patch.object(run, 'swap_used_mib', return_value=0), \
                self.assertRaisesRegex(RuntimeError, pattern):
            run.main()
        meta = json.loads((dest / 'metadata.json').read_text())
        self.assertEqual(meta['status'], 'aborted')
        self.assertEqual(meta['swapouts_at_start'], 17)
        self.assertRegex(meta['abort_reason'], pattern)

    def test_final_swapout_and_counter_failure_abort(self):
        with patch.object(run, 'inspect_runtime', return_value={}), patch.object(run, 'run_cases'):
            self.counter.side_effect = [17, 18]
            self.check_aborted('17 to 18')

    def test_final_counter_unavailable(self):
        with patch.object(run, 'inspect_runtime', return_value={}), patch.object(run, 'run_cases'):
            self.counter.side_effect = [17, RuntimeError('missing counter')]
            self.check_aborted('missing counter')

    def test_startup_probe_swapout_stops_before_next_probe(self):
        self.counter.side_effect = [17, 17, 18]
        with patch.object(run.subprocess, 'Popen') as launch, patch.object(run, 'run_cases') as cases:
            proc = launch.return_value
            proc.pid, proc.returncode = 4242, 0
            proc.communicate.return_value = ('', None)
            self.check_aborted('17 to 18')
            launch.assert_called_once()
            self.assertIn('-v', launch.call_args.args[0])
            self.assertTrue(launch.call_args.kwargs['start_new_session'])
            cases.assert_not_called()

    def test_tokenizer_swapout_during_execution(self):
        logs = self.root / 'prompt-logs' / 'example'
        logs.mkdir(parents=True)
        (logs / 'one.txt').write_text('test')
        self.counter.side_effect = [17, 17, 18]
        with patch.object(run.subprocess, 'Popen') as launch, patch.object(run, 'stop_group') as stop:
            proc = launch.return_value
            proc.pid = 4242
            proc.communicate.side_effect = subprocess.TimeoutExpired('tokenizer', 2)
            with self.assertRaisesRegex(RuntimeError, '17 to 18'):
                run.count_logged_prompt(logs, 'tokenizer', 'model', run.ScreenGuard())
            self.assertTrue(launch.call_args.kwargs['start_new_session'])
            stop.assert_called_once_with(proc)

    def test_pressure_across_short_children(self):
        self.free.return_value = 9
        guard = run.ScreenGuard()
        with patch.object(run.subprocess, 'Popen') as launch, patch.object(run.time, 'monotonic') as clock:
            launch.return_value.communicate.return_value = ('ok', '')
            launch.return_value.pid, launch.return_value.returncode = 4242, 0
            for now in (0, 2):
                clock.return_value = now
                self.assertEqual(guard.run(['child'], 120), 'ok')
            clock.return_value = 4
            with self.assertRaisesRegex(RuntimeError, 'sustained'):
                guard.run(['child'], 120)
            self.assertEqual(launch.call_count, 2)
            self.assertEqual(self.free.call_count, 3)

    def test_final_leftover_runtime_aborts_and_is_recorded(self):
        with patch.object(run, 'inspect_runtime', return_value={}), patch.object(run, 'run_cases'):
            self.pids.side_effect = [{'cli': [999]}, {'cli': [999]}]
            self.check_aborted('already running')
        meta = json.loads((self.root / 'out' / 'metadata.json').read_text())
        self.assertEqual(meta['runtime_processes_at_finish'], {'cli': [999]})
        self.assertEqual(meta['unconfirmed_process_groups'], [])
        self.pids.assert_called_with(['cli'])

    def test_leftover_runtime_blocks_launch_without_signaling_it(self):
        self.pids.return_value = {'llama-cli': [4321]}
        guard = run.ScreenGuard(['llama-cli'])
        kill = self.killpg
        with patch.object(run.subprocess, 'Popen') as launch, patch.object(run.os, 'kill') as single:
            with self.assertRaisesRegex(RuntimeError, '4321'):
                guard.run(['llama-cli'], 120)
            launch.assert_not_called()
            kill.assert_not_called()
            single.assert_not_called()

    def test_unconfirmed_cleanup_is_recorded_without_masking_abort(self):
        self.counter.side_effect = [17, 17, 18]
        guard = run.ScreenGuard()
        with patch.object(run.subprocess, 'Popen') as launch, \
                patch.object(run, 'stop_group', return_value=False):
            launch.return_value.pid = 55
            launch.return_value.communicate.side_effect = subprocess.TimeoutExpired('cli', 2)
            with self.assertRaisesRegex(RuntimeError, '17 to 18'):
                guard.run(['cli'], 120)
        self.assertEqual(guard.unconfirmed_groups, [55])

    def test_unconfirmed_cleanup_fails_an_otherwise_successful_child(self):
        guard = run.ScreenGuard()
        with patch.object(run.subprocess, 'Popen') as launch, \
                patch.object(run, 'group_empty', return_value=True), \
                patch.object(run, 'stop_group', return_value=False):
            launch.return_value.pid = 56
            launch.return_value.returncode = 0
            launch.return_value.communicate.return_value = ('ok', None)
            with self.assertRaisesRegex(RuntimeError, 'not confirmed empty'):
                guard.run(['cli'], 120)
        self.assertEqual(guard.unconfirmed_groups, [56])


class StopGroupTests(unittest.TestCase):
    def fake_group(self, alive_checks):
        """killpg(pgid, 0) succeeds `alive_checks` times, then the group is gone."""
        state = {'left': alive_checks}

        def killpg(pgid, sig):
            if sig == 0:
                if state['left'] <= 0:
                    raise ProcessLookupError
                state['left'] -= 1
        return killpg

    def run_stop(self, killpg, clock_step=0.05):
        proc = Mock(pid=123)
        now = [0.0]

        def tick():
            now[0] += clock_step
            return now[0]
        with patch.object(run.os, 'killpg', side_effect=killpg) as kill, \
                patch.object(run.time, 'monotonic', side_effect=tick), \
                patch.object(run.time, 'sleep'):
            result = run.stop_group(proc)
        return result, [c.args[1] for c in kill.call_args_list if c.args[1] != 0], proc

    def test_empty_group_is_never_signaled(self):
        result, sent, proc = self.run_stop(self.fake_group(0))
        self.assertTrue(result)
        self.assertEqual(sent, [])
        proc.poll.assert_called()

    def test_term_suffices_when_group_exits(self):
        result, sent, _ = self.run_stop(self.fake_group(2))
        self.assertTrue(result)
        self.assertEqual(sent, [signal.SIGTERM])

    def test_escalates_to_kill_after_bounded_grace(self):
        # Survives the whole TERM grace period, then exits after KILL.
        checks = int(run.STOP_GRACE_SECONDS / 0.05) + 5
        result, sent, _ = self.run_stop(self.fake_group(checks))
        self.assertTrue(result)
        self.assertEqual(sent, [signal.SIGTERM, signal.SIGKILL])

    def test_reports_failure_when_group_survives_kill(self):
        result, sent, _ = self.run_stop(self.fake_group(10 ** 6))
        self.assertFalse(result)
        self.assertEqual(sent, [signal.SIGTERM, signal.SIGKILL])

    def test_group_vanishing_before_signal_is_success(self):
        def killpg(pgid, sig):
            if sig != 0:
                raise ProcessLookupError
        result, sent, _ = self.run_stop(killpg)
        self.assertTrue(result)
        self.assertEqual(sent, [signal.SIGTERM])


@unittest.skipUnless(hasattr(os, 'fork'), 'requires POSIX process groups')
class RealProcessGroupTests(unittest.TestCase):
    """Short-lived sleeping Python children only; no model or runtime binaries."""

    # The wrapper forks a descendant that ignores TERM and keeps running, like
    # llama-cli under /usr/bin/time during prefill.
    WRAPPER = """
import os, signal, sys, time
if not os.fork():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print(os.getpgrp(), flush=True)
    time.sleep(30)
    os._exit(0)
time.sleep(float(sys.argv[1]))
"""

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(run, 'STOP_GRACE_SECONDS', 0.3))
        stack.enter_context(patch.object(run, 'swapouts', return_value=0))
        stack.enter_context(patch.object(run, 'free_memory_percent', return_value=50))
        stack.enter_context(patch.object(run, 'running_pids', return_value={}))

    def assert_gone(self, pgid):
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)

    def test_kills_term_ignoring_descendant_after_wrapper_dies(self):
        with subprocess.Popen([sys.executable, '-c', self.WRAPPER, '30'], start_new_session=True,
                              stdout=subprocess.PIPE) as proc:
            self.assertTrue(select.select([proc.stdout], [], [], 5)[0])
            self.assertEqual(int(proc.stdout.readline()), proc.pid)
            self.assertTrue(run.stop_group(proc))
            self.assertEqual(proc.returncode, -signal.SIGTERM)
            self.assert_gone(proc.pid)

    def test_guard_rejects_wrapper_that_exits_before_its_descendant(self):
        with tempfile.TemporaryFile('w+') as out:
            guard = run.ScreenGuard()
            # Output goes to a file, as for timed llama-cli runs, so the wrapper's
            # own exit ends communicate() while the descendant is still running.
            with self.assertRaisesRegex(RuntimeError, 'left processes'):
                guard.run([sys.executable, '-c', self.WRAPPER, '0.5'], 20, stdout=out, stderr=out)
            self.assertEqual(guard.unconfirmed_groups, [])
            out.seek(0)
            self.assert_gone(int(out.read().split()[0]))


class ProbeTests(unittest.TestCase):
    def test_contradictions_and_incomplete_placement(self):
        base = ('offloaded 0/29 layers to GPU\nflash_attn = disabled\n'
                'CPU KV buffer size = 224.00 MiB\n'
                'K (f16): 112.00 MiB, V (f16): 112.00 MiB\n')
        for extra in ['offloaded 2/29 layers to GPU', 'offloading output layer to GPU',
                      'layer 0 assigned to device CPU', 'flash_attn = enabled',
                      'Metal KV buffer size = 1 MiB', 'K (q8_0): 59.5 MiB, V (f16): 112 MiB']:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run.parse_probe(base + extra, 'f16')
        for before, after in [('224.00', '1'), ('112.00', '111'), ('0/29', '0/0'), ('CPU', 'Metal')]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                run.parse_probe(base.replace(before, after), 'f16')
