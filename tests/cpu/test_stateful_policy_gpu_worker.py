"""Check that the deferred worker cannot import tensor runtimes or write output."""

from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory


def test_gpu_worker_cli_refuses_before_loading_tensor_runtime() -> None:
    source = Path(__file__).resolve().parents[2] / "src"
    script = """
import importlib.abc
import runpy
import sys

class NoTensorRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0] in {'torch', 'transformers', 'numpy', 'safetensors'}:
            raise AssertionError(f'tensor runtime imported: {fullname}')

sys.meta_path.insert(0, NoTensorRuntime())
sys.path.insert(0, sys.argv.pop(1))
runpy.run_module('illm.stateful_policy_gpu_worker', run_name='__main__', alter_sys=True)
"""
    with TemporaryDirectory() as temp:
        output = Path(temp) / "worker"
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", script, str(source),
             "--slot", "bf16-primary-native", "--output", str(output)],
            capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 77, result.stderr
        assert json.loads(result.stderr)["code"] == "GPU_NOT_AUTHORIZED"
        assert result.stdout == ""
        assert not output.exists()
