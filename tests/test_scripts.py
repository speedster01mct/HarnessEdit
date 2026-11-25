from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import subprocess
import tempfile
import unittest
import venv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_harnessedit.sh"
SERVE_SCRIPT = ROOT / "src/harnessedit/serving/launch.sh"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import harnessedit.edit as edit_cli
from tests.helpers import image_bytes
from harnessedit.schemas import validate_task_id


def serve_function(name):
    source = SERVE_SCRIPT.read_text()
    start = source.index(name + "() {")
    return source[start:source.index("\n}\n", start) + 3]


class ScriptTests(unittest.TestCase):



    def test_service_child_is_its_own_group_and_does_not_inherit_pool_lock(self) -> None:
        definition = serve_function("start_service")
        worker = (
            "import json,os,pathlib,sys; "
            "links=[os.readlink(p) for p in pathlib.Path('/proc/self/fd').iterdir() if p.exists()]; "
            "print(json.dumps(dict(pid=os.getpid(),pgid=os.getpgrp(),inherited=sys.argv[1] in links)))"
        )
        script = ('exec {pool_lock_fd}>"$1"\n' + definition
                  + '\nstart_service "$2" -c "$3" "$1" &\n'
                  + 'tracked=$!\nwait "$tracked"\nprintf "%s\\n" "$tracked"\n')
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run(["bash", "-c", script, "_", str(Path(temp) / "pool.lock"),
                                     sys.executable, worker], capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        child, tracked = result.stdout.splitlines()
        child = json.loads(child)
        self.assertEqual(child["pid"], int(tracked))
        self.assertEqual(child["pgid"], int(tracked))
        self.assertFalse(child["inherited"])

    def test_generator_env_resolves_conda_executable_before_setsid(self) -> None:
        definitions = "\n".join(serve_function(name) for name in ("die", "configure_generator_python", "start_service"))
        script = ('set -euo pipefail\n' + definitions
                  + '\npython_bin="$1"\ngenerator_env=bagel\nconda() { return 99; }\n'
                  + 'configure_generator_python\nexec {pool_lock_fd}>"$2"\n'
                  + 'start_service "${generator_python[@]}" -c "print(\'generator started\')" &\nwait "$!"\n')
        with tempfile.TemporaryDirectory(prefix="bagel launch ") as temp:
            (Path(temp) / "torch.py").write_text(
                'from types import SimpleNamespace\n__version__="2.5.1"\nversion=SimpleNamespace(cuda="12.4")\n')
            fake = Path(temp) / "conda"
            fake.write_text('#!/bin/bash\n'
                '[[ "$1" == run && "$2" == --no-capture-output && "$3" == -n && "$4" == bagel && "$5" == python ]] || exit 91\n'
                'shift 5\nexec "$TASK_TEST_PYTHON" "$@"\n')
            fake.chmod(0o755)
            for mode in ("CONDA_EXE", "PATH"):
                with self.subTest(discovery=mode):
                    env = {**os.environ, "TASK_TEST_PYTHON": sys.executable, "PATH": "/usr/bin:/bin", "PYTHONPATH": temp}
                    env.pop("CONDA_EXE", None)
                    if mode == "CONDA_EXE":
                        env["CONDA_EXE"] = str(fake)
                    else:
                        env["PATH"] = temp + ":" + env["PATH"]
                    result = subprocess.run(["bash", "-c", script, "_", sys.executable, str(Path(temp) / "lock")],
                        env=env, text=True, capture_output=True, timeout=5)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn("Generator Python:", result.stdout)
                    self.assertIn("Generator Torch: 2.5.1 CUDA: 12.4", result.stdout)
                    self.assertIn("generator started", result.stdout)

    def test_generator_env_uses_matching_nvjitlink_without_changing_parent(self) -> None:
        compiler = shutil.which("cc")
        if not compiler:
            self.skipTest("C compiler is required for the dynamic-library conflict fixture")
        definitions = "\n".join(serve_function(name) for name in ("die", "configure_generator_python"))
        script = ('set -euo pipefail\n' + definitions
                  + '\npython_bin="$1"\ngenerator_env=bagel\nconfigure_generator_python\n'
                  + '"${generator_python[@]}" -c "import torch; print(\'generator ready\')"\n'
                  + 'printf "parent_library_path=%s\\n" "$LD_LIBRARY_PATH"\n')
        with tempfile.TemporaryDirectory(prefix="bagel cuda ") as temp:
            folder = Path(temp)
            target = folder / "bagel"
            venv.EnvBuilder(symlinks=True).create(target)
            python = target / "bin" / "python"
            site = Path(subprocess.check_output([str(python), "-c",
                'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
            good = site / "nvidia" / "nvjitlink" / "lib"
            old = folder / "old_cuda"
            for library_dir in (good, old):
                library_dir.mkdir(parents=True)
                code = ('int __nvJitLinkComplete_12_4(void) { return 1; }' if library_dir == good
                        else 'int older_cuda_symbol(void) { return 0; }')
                subprocess.run([compiler, "-shared", "-fPIC", "-x", "c", "-",
                    "-Wl,-soname,libnvJitLink.so.12", "-o", str(library_dir / "libnvJitLink.so.12")],
                    input=code, text=True, capture_output=True, check=True)
            subprocess.run([compiler, "-shared", "-fPIC", "-x", "c", "-", "-L" + str(good),
                "-l:libnvJitLink.so.12", "-o", str(site / "libcusparse.so.12")],
                input='extern int __nvJitLinkComplete_12_4(void); int check(void) { return __nvJitLinkComplete_12_4(); }',
                text=True, capture_output=True, check=True)
            (site / "torch.py").write_text(
                'import ctypes\nfrom pathlib import Path\nfrom types import SimpleNamespace\n'
                'ctypes.CDLL(str(Path(__file__).with_name("libcusparse.so.12")))\n'
                '__version__="2.5.1"\nversion=SimpleNamespace(cuda="12.4")\n')
            conda = folder / "conda"
            conda.write_text('#!/bin/bash\nshift 5\nexec "$TASK_TEST_PYTHON" "$@"\n')
            conda.chmod(0o755)
            env = {**os.environ, "TASK_TEST_PYTHON": str(python), "CONDA_EXE": str(conda),
                   "LD_LIBRARY_PATH": str(old), "PYTHONPATH": ""}
            broken = subprocess.run([str(python), "-c", "import torch"],
                env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(broken.returncode, 0)
            self.assertIn("undefined symbol: __nvJitLinkComplete_12_4", broken.stderr)
            fixed = subprocess.run(["bash", "-c", script, "_", sys.executable],
                env=env, capture_output=True, text=True, timeout=10)
            self.assertEqual(fixed.returncode, 0, fixed.stderr)
            self.assertIn("Generator nvJitLink: " + str(good), fixed.stdout)
            self.assertIn("generator ready", fixed.stdout)
            self.assertIn("parent_library_path=" + str(old), fixed.stdout)

    def test_generator_env_import_failure_stops_before_models_start(self) -> None:
        definitions = "\n".join(serve_function(name) for name in ("die", "configure_generator_python"))
        script = ('set -euo pipefail\n' + definitions
                  + '\npython_bin="$1"\ngenerator_env=bagel\nconfigure_generator_python\n'
                  + 'printf "models would start\\n"\n')
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "torch.py").write_text('raise ImportError("broken CUDA dependency")\n')
            conda = folder / "conda"
            conda.write_text('#!/bin/bash\nshift 5\nexec "$TASK_TEST_PYTHON" "$@"\n')
            conda.chmod(0o755)
            env = {**os.environ, "TASK_TEST_PYTHON": sys.executable, "CONDA_EXE": str(conda), "PYTHONPATH": temp}
            result = subprocess.run(["bash", "-c", script, "_", sys.executable],
                env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("broken CUDA dependency", result.stderr)
        self.assertIn("PyTorch/CUDA import failed", result.stderr)
        self.assertNotIn("models would start", result.stdout)

    def test_generator_env_rejects_missing_executable_and_broken_environment_before_launch(self) -> None:
        definitions = "\n".join(serve_function(name) for name in ("die", "configure_generator_python"))
        script = ('set -euo pipefail\n' + definitions
                  + '\npython_bin="$1"\ngenerator_env=bagel\nconda() { return 0; }\n'
                  + 'configure_generator_python\nprintf "models would start\\n"\n')
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / "conda"
            env = {**os.environ, "CONDA_EXE": str(fake), "PATH": "/usr/bin:/bin"}
            for exists, error in ((False, "Cannot find a Conda executable"), (True, "Cannot run Python in Conda environment 'bagel'")):
                with self.subTest(executable_exists=exists):
                    if exists:
                        fake.write_text('#!/bin/bash\nprintf "EnvironmentNameNotFound: bagel\\n" >&2\nexit 7\n')
                        fake.chmod(0o755)
                    result = subprocess.run(["bash", "-c", script, "_", sys.executable],
                        env=env, text=True, capture_output=True, timeout=5)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(error, result.stderr)
                    self.assertNotIn("models would start", result.stdout)

    def test_exited_service_reports_its_label_and_log_tail(self) -> None:
        script = (serve_function("report_exited_services")
                  + '\n"$1" -c "pass" &\ntracked=$!\nwait "$tracked"\n'
                  + 'pids=("$tracked")\nservice_labels=("generator 0")\nservice_logs=("$2")\n'
                  + 'report_exited_services\n')
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "generator_0.log"
            log.write_text("failed to execute conda: No such file or directory\n")
            result = subprocess.run(["bash", "-c", script, "_", sys.executable, str(log)],
                text=True, capture_output=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("generator 0 exited; log:", result.stderr)
        self.assertIn("failed to execute conda", result.stderr)



    def test_task_ids_cannot_escape_artifact_root(self) -> None:
        for value in ("../other", ".", "..", "/absolute", "a/b", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_task_id(value)

    def test_help_works_outside_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            completed = subprocess.run(
                ["bash", str(SCRIPT), "--help"],
                cwd=temp,
                check=False,
                text=True,
                capture_output=True,
            )
        self.assertEqual(completed.returncode, 0)
        self.assertIn("--instruction", completed.stdout)
        self.assertIn("--workflow", completed.stdout)
        self.assertIn("--task-id", completed.stdout)
        self.assertIn("--service-group", completed.stdout)
        self.assertIn("repeat for multi-image", completed.stdout)

    def serve_dry(self, *flags, environment=None):
        return subprocess.run(["bash", str(SERVE_SCRIPT), "--visible-devices", "0,1,2,3,4,5,6,7",
                               "--dry-run", *flags], cwd=ROOT, env=environment,
                              capture_output=True, text=True, timeout=10)

    def test_service_pool_dry_run_builds_four_vlm_two_judge_two_generator_replicas(self):
        result = self.serve_dry("--include-busy")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Independent pools: VLM=4 Judge=2 Generator=2", result.stdout)
        self.assertIn("task entrances=4", result.stdout)
        for value in ("Framework: Qwen3.5-9B", "Judge: Qwen3.8-27B", "VLM 3: GPU=3",
                      "Judge 0: GPU=4", "Judge 1: GPU=5", "Generator 0: GPU=6", "Generator 1: GPU=7",
                      ":8011/v1", ":8041/v1", ":8051/v1", ":8061/v1", ":8008/v1", ":8018/v1"):
            self.assertIn(value, result.stdout)

    def test_baselines_preserve_primary_layout_and_cohost_specialist_replicas(self):
        for method in ("qwen-edit-pe", "editthinker", "hunyuan-promptenhancer-edit"):
            for generator in ("qwen_image2.1", "flux2_klein_9b"):
                with self.subTest(method=method, generator=generator):
                    result = self.serve_dry("--include-busy", "--prompt-enhancer", method, "--generator", generator)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    for value in ("VLM=4 Judge=2 Generator=2", "PE=2", "PE 0: GPU=0", "PE 1: GPU=1",
                                  "Generator 0: GPU=6", "VLM 0: GPU=0", "Judge 0: GPU=4", ":8079/v1", ":8089/v1"):
                        self.assertIn(value, result.stdout)

    def test_busy_cards_cannot_silently_reduce_the_eight_card_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / "nvidia-smi"
            fake.write_text("#!/usr/bin/env python3\nprint('0, 0\\n1, 32000\\n2, 0\\n3, 0\\n4, 2000\\n5, 0\\n6, 0\\n7, 0')\n")
            fake.chmod(0o755)
            result = self.serve_dry(environment={**os.environ, "PATH": f"{temp}:{os.environ['PATH']}"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("eight available GPUs; found 6", result.stderr)

    def test_automatic_placement_requires_eight_cards(self):
        for devices in ("0,1,2,3,4,5,6", "0,1,2", "0"):
            result = subprocess.run(["bash", str(SERVE_SCRIPT), "--visible-devices", devices,
                                    "--include-busy", "--dry-run"], capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("eight available GPUs", result.stderr)

    def test_manual_replica_pools_and_model_spanning_placement(self):
        cases = [
            (["--vlm-gpus", "0,2", "--judge-gpus", "4,5", "--generator-gpus", "6,7"],
             ["VLM=2 Judge=2 Generator=2", "VLM 1: GPU=2", "Judge 1: GPU=5", "Generator 0: GPU=6"]),
            (["--vlm-device", "0,1", "--judge-device", "2,3", "--generator-device", "6,7"],
             ["VLM=1 Judge=1 Generator=1", "VLM 0: GPU=0,1", "Judge 0: GPU=2,3", "Generator 0: GPU=6,7"])]
        for flags, expected in cases:
            result = self.serve_dry("--include-busy", *flags)
            self.assertEqual(result.returncode, 0, result.stderr)
            for value in expected:
                self.assertIn(value, result.stdout)
        invalid = (["--vlm-gpus", "0"], ["--vlm-gpus", "0", "--generator-gpus", "7"],
                   ["--vlm-gpus", "0,1", "--judge-gpus", "1", "--generator-gpus", "7"],
                   ["--vlm-device", "0,1", "--judge-device", "1,2", "--generator-device", "7"],
                   ["--vlm-gpus", "0", "--judge-gpus", "4", "--generator-gpus", "7", "--groups", "2"],
                   ["--vlm-gpus", "0,0", "--judge-gpus", "4", "--generator-gpus", "7"])
        for flags in invalid:
            result = self.serve_dry(*flags)
            self.assertNotEqual(result.returncode, 0, flags)

    def test_judge_ports_cannot_collide_with_framework_ports(self):
        result = self.serve_dry("--include-busy", "--judge-base-port", "8011")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("port collision", result.stderr)

    def test_missing_required_argument_is_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            completed = subprocess.run(
                ["bash", str(SCRIPT), "--instruction", "edit it"],
                cwd=temp,
                check=False,
                text=True,
                capture_output=True,
            )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("Missing required --image", completed.stderr)

    def test_python_entry_preserves_repeated_image_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = root / "first.png"
            second = root / "second.png"
            first.write_bytes(image_bytes())
            second.write_bytes(image_bytes())
            value = edit_cli._load_request(
                argparse.Namespace(
                    image=[str(first), str(second)],
                    instruction="Use the second image as an appearance reference.",
                    task_id="repeat-images",
                    preserve_image_bytes=False,
                )
            )
        self.assertEqual([item.image_id for item in value.images], ["img_0", "img_1"])
        self.assertEqual(
            [Path(item.source_path).name for item in value.images],
            ["first.png", "second.png"],
        )

    def test_python_entry_can_preserve_benchmark_image_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "benchmark.png"
            original = image_bytes()
            source.write_bytes(original)
            value = edit_cli._load_request(
                argparse.Namespace(
                    image=[str(source)],
                    instruction="Edit the benchmark image.",
                    task_id="source-faithful",
                    preserve_image_bytes=True,
                )
            )
        self.assertEqual(value.images[0].data, original)


if __name__ == "__main__":
    unittest.main()
