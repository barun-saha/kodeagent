"""Unit tests for HostCodeRunnerEnv and E2BCodeRunnerEnv classes."""

import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from kodeagent.code_runner import E2BCodeRunnerEnv, HostCodeRunnerEnv


class TestCodeRunnerEnv(unittest.IsolatedAsyncioTestCase):
    """Test cases for HostCodeRunnerEnv and E2BCodeRunnerEnv."""

    def setUp(self):
        """Set up a temporary directory for tests."""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up the temporary directory after tests."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_host_env_effective_work_dir(self):
        """Test that HostCodeRunnerEnv uses the provided work directory."""
        env = HostCodeRunnerEnv(work_dir=self.temp_dir)
        self.assertEqual(env.effective_work_dir, self.temp_dir)

    @patch('subprocess.run')
    async def test_host_env_run_with_generated_files(self, mock_run):
        """Test HostCodeRunnerEnv when it generates files."""
        dummy_file = os.path.join(self.temp_dir, 'output.txt')

        def mock_run_side_effect(*_args, **_kwargs):
            with open(dummy_file, 'w') as f:
                f.write('new content')
            return MagicMock(stdout='hello', stderr='', returncode=0)

        mock_run.side_effect = mock_run_side_effect
        env = HostCodeRunnerEnv(work_dir=self.temp_dir)

        stdout, _stderr, exit_code, generated_files = await env.run('print("hello")', 'task1', 30)
        self.assertEqual(stdout, 'hello')
        self.assertIn(dummy_file, generated_files)

    async def test_host_env_download(self):
        """Test HostCodeRunnerEnv.download_files_from_remote."""
        env = HostCodeRunnerEnv(work_dir=self.temp_dir)
        paths = ['/a/b/c.txt']
        result = await env.download_files_from_remote(paths)
        self.assertEqual(result, paths)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_run(self, mock_cls):
        """Test running code in E2BCodeRunnerEnv."""
        mock_sbx = MagicMock()
        mock_sbx.files.list.side_effect = [[], [MagicMock(path='/home/user/new.txt')]]
        mock_sbx.run_code.return_value = MagicMock(
            logs=MagicMock(stdout=['out'], stderr=['err']), error=None
        )
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        stdout, _stderr, _exit_code, generated_files = await env.run('print("ok")', 'task2', 30)

        mock_sbx.get_info.assert_not_called()
        self.assertEqual(stdout, 'out')
        self.assertEqual(generated_files, ['/home/user/new.txt'])

        # Test download
        # Mock E2B files.read() to return bytes (as it does with format='bytes')
        mock_sbx.files.read.return_value = b'file content'
        local_files = await env.download_files_from_remote(['/home/user/new.txt'])

        self.assertEqual(len(local_files), 1)
        self.assertEqual(os.path.basename(local_files[0]), 'new.txt')
        # File is written in binary mode, so read it in binary mode
        with open(local_files[0], 'rb') as f:
            self.assertEqual(f.read(), b'file content')

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_get_sandbox_reuse(self, mock_cls):
        """Test that E2BCodeRunnerEnv reuses the sandbox."""
        mock_sbx = MagicMock()
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        sbx1 = await env._get_sandbox('t1', 30)
        sbx2 = await env._get_sandbox('t1', 30)

        self.assertIs(sbx1, sbx2)
        self.assertEqual(mock_cls.create.call_count, 1)

    async def test_e2b_env_download_edge_cases(self):
        """Test E2BCodeRunnerEnv.download_files_from_remote edge cases."""
        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        # 1. No paths
        self.assertEqual(await env.download_files_from_remote([]), [])
        # 2. No sandbox
        self.assertEqual(await env.download_files_from_remote(['/p']), [])

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_configurable_sandbox_timeout_and_refresh(self, mock_cls):
        """Test configurable sandbox_timeout, minimum TTL floor, and set_timeout on reuse."""
        mock_sbx = MagicMock()
        mock_sbx.is_running.return_value = True
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir, sandbox_timeout=600)
        sbx1 = await env._get_sandbox('t1', 30)
        self.assertIs(sbx1, mock_sbx)
        mock_cls.create.assert_called_once_with(
            timeout=600, envs={}, metadata={'task_id': 't1'}
        )

        # Reuse refreshes TTL; when timeout + 15 > sandbox_timeout, floor applies
        sbx2 = await env._get_sandbox('t1', 600)
        self.assertIs(sbx2, mock_sbx)
        mock_sbx.set_timeout.assert_called_once_with(615)
        self.assertEqual(mock_cls.create.call_count, 1)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_recreates_when_not_running(self, mock_cls):
        """Test that _get_sandbox creates a new sandbox when is_running() returns False."""
        mock_sbx1 = MagicMock(sandbox_id='sbx-1')
        mock_sbx1.is_running.return_value = False
        mock_sbx2 = MagicMock(sandbox_id='sbx-2')
        mock_cls.create.side_effect = [mock_sbx1, mock_sbx2]

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        self.assertIs(await env._get_sandbox('t1', 30), mock_sbx1)
        self.assertIs(await env._get_sandbox('t2', 30), mock_sbx2)
        self.assertEqual(mock_cls.create.call_count, 2)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_recreates_when_is_running_raises(self, mock_cls):
        """Test that _get_sandbox recreates the sandbox if is_running() raises."""
        from e2b.exceptions import SandboxNotRunningException

        mock_sbx1 = MagicMock(sandbox_id='sbx-1')
        mock_sbx1.is_running.side_effect = SandboxNotRunningException('dead')
        mock_sbx2 = MagicMock(sandbox_id='sbx-2')
        mock_cls.create.side_effect = [mock_sbx1, mock_sbx2]

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        self.assertIs(await env._get_sandbox('t1', 30), mock_sbx1)
        self.assertIs(await env._get_sandbox('t2', 30), mock_sbx2)
        self.assertEqual(mock_cls.create.call_count, 2)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_run_retries_on_sandbox_not_running(self, mock_cls):
        """Test that run() recreates the sandbox and retries once on SandboxNotRunningException."""
        from e2b.exceptions import SandboxNotRunningException

        mock_sbx1 = MagicMock(sandbox_id='sbx-1')
        mock_sbx1.files.list.return_value = []
        mock_sbx1.run_code.side_effect = SandboxNotRunningException('expired')

        mock_sbx2 = MagicMock(sandbox_id='sbx-2')
        mock_sbx2.files.list.side_effect = [[], []]
        mock_sbx2.run_code.return_value = MagicMock(
            logs=MagicMock(stdout=['recovered'], stderr=[]), error=None
        )
        mock_cls.create.side_effect = [mock_sbx1, mock_sbx2]

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        result = await env.run('print("hi")', 't1', 30)

        self.assertEqual(result.stdout, 'recovered')
        self.assertEqual(mock_cls.create.call_count, 2)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_run_reraises_non_retryable_or_exhausted(self, mock_cls):
        """Test that run() re-raises non-sandbox errors and exhausted retries."""
        from e2b.exceptions import SandboxNotRunningException

        mock_sbx = MagicMock(sandbox_id='sbx-dead')
        mock_sbx.files.list.return_value = []
        mock_sbx.run_code.side_effect = SandboxNotRunningException('still dead')
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        with self.assertRaises(SandboxNotRunningException):
            await env.run('print("hi")', 't1', 30)
        self.assertEqual(mock_cls.create.call_count, 2)

        # Non-SandboxNotRunningException should raise immediately without retry
        mock_cls.create.reset_mock()
        mock_sbx.run_code.side_effect = RuntimeError('boom')
        with self.assertRaises(RuntimeError):
            await env.run('print("hi")', 't2', 30)
        self.assertEqual(mock_cls.create.call_count, 0)  # reused existing mock_sbx (is_running=True)

    def test_code_runner_passes_sandbox_timeout(self):
        """Test that CodeRunner forwards sandbox_timeout to E2BCodeRunnerEnv."""
        from kodeagent.code_runner import CodeRunner

        runner = CodeRunner(
            env='e2b', allowed_imports=[], model_name='test-model', sandbox_timeout=450
        )
        self.assertEqual(runner.env_impl.sandbox_timeout, 450)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_retains_sandbox_on_transient_refresh_error(
        self, mock_cls: MagicMock
    ) -> None:
        """Test that _get_sandbox propagates unexpected errors without clearing _sbx."""
        mock_sbx = MagicMock(sandbox_id='sbx-live')
        mock_sbx.is_running.return_value = True
        mock_sbx.set_timeout.side_effect = TimeoutError('transient network timeout')
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        self.assertIs(await env._get_sandbox('t1', 30), mock_sbx)

        with self.assertRaises(TimeoutError):
            await env._get_sandbox('t2', 30)

        self.assertIs(env._sbx, mock_sbx)
        self.assertEqual(mock_cls.create.call_count, 1)

    @patch('e2b_code_interpreter.Sandbox')
    async def test_e2b_env_run_does_not_replay_on_post_exec_listing_error(
        self, mock_cls: MagicMock
    ) -> None:
        """Test that run() retries discovery transiently and exposes failure without replaying."""
        from e2b.exceptions import SandboxNotRunningException

        mock_sbx = MagicMock(sandbox_id='sbx-1')
        # Case 1: Transient TimeoutError on files_after recovers on retry without replaying code
        mock_sbx.files.list.side_effect = [
            [],
            TimeoutError('transient list timeout'),
            [MagicMock(path='/home/user/report.csv')],
        ]
        mock_sbx.run_code.return_value = MagicMock(
            logs=MagicMock(stdout=['ran once'], stderr=[]), error=None
        )
        mock_cls.create.return_value = mock_sbx

        env = E2BCodeRunnerEnv(work_dir=self.temp_dir)
        result = await env.run('print("side_effect")', 't1', 30)

        self.assertEqual(result.stdout, 'ran once')
        self.assertEqual(result.stderr, '')
        self.assertEqual(result.return_code, 0)
        self.assertEqual(result.generated_files, ['/home/user/report.csv'])
        self.assertEqual(mock_sbx.run_code.call_count, 1)
        self.assertEqual(mock_cls.create.call_count, 1)

        # Case 2: SandboxNotRunningException on files_after exposes error without replaying code
        mock_sbx.files.list.side_effect = [[], SandboxNotRunningException('stopped after run')]
        result2 = await env.run('print("side_effect")', 't2', 30)

        self.assertEqual(result2.stdout, 'ran once')
        self.assertIn('Failed to list output files in E2B sandbox', result2.stderr)
        self.assertEqual(result2.return_code, -1)
        self.assertEqual(result2.generated_files, [])
        self.assertEqual(mock_sbx.run_code.call_count, 2)
        self.assertEqual(mock_cls.create.call_count, 1)
