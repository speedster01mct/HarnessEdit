"""Exercise migrated service entry points without the added format packages."""
import os
import subprocess
import sys

from tests.helpers import ROOT


def test_serve_dry_run_never_imports_added_format_packages(tmp_path):
    (tmp_path/'sitecustomize.py').write_text("""import sys
class BlockAddedPackages:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lmformatenforcer', 'jsonschema'}:
            raise ModuleNotFoundError('blocked added dependency: ' + fullname)
sys.meta_path.insert(0, BlockAddedPackages())
""")
    result = subprocess.run(['bash', str(ROOT/'scripts/serve.sh'), '--generator', 'flux',
        '--visible-devices', '0,1,2,3,4,5,6,7', '--include-busy', '--dry-run'],
        cwd=tmp_path, capture_output=True, text=True, timeout=15,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join((str(tmp_path), str(ROOT/'src'))),
             'PYTHONWARNINGS': 'error::RuntimeWarning', 'PYTHON_BIN': sys.executable})
    assert result.returncode == 0, result.stderr
    assert 'VLM=4 Judge=2 Generator=2' in result.stdout


def test_extract_and_merge_work_when_both_added_packages_are_unavailable():
    source = """import sys
class BlockAddedPackages:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lmformatenforcer', 'jsonschema'}:
            raise ModuleNotFoundError('blocked added dependency: ' + fullname)
sys.meta_path.insert(0, BlockAddedPackages())
import json
from pathlib import Path
import tempfile
from harnessedit.memory.distillation import distill
from harnessedit.testing import FakeVLMBackend
from tests.test_memory_retrieval import record
class Client(FakeVLMBackend):
    def think_json_messages(self, messages):
        result = super().think_json_messages(messages)
        payload = json.loads(messages[1]['content'])
        if 'evidence' in payload:
            for rule in result['principles']:
                rule['conditions'] += payload['evidence'][0]['instruction']
        return result
rows = [record('a', 'clock state', 'ReasonedPE'), record('b', 'background state', 'ReasonedPE')]
with tempfile.TemporaryDirectory() as folder:
    knowledge, meta = distill(rows, Client(), Path(folder), {'chunk_bytes': 1})
    assert knowledge['rules'] and not meta['deferred_groups'] and not meta['merge_fallbacks']
    assert meta['merge_groups']['merged'] >= 1
    assert meta['costs']['vlm_calls'] >= 4
assert 'jsonschema' not in sys.modules and 'lmformatenforcer' not in sys.modules
"""
    result = subprocess.run([sys.executable, '-c', source], cwd=ROOT,
        env={**os.environ, 'PYTHONPATH': str(ROOT/'src')}, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
