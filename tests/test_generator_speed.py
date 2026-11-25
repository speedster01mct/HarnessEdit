"""Offline checks for paired timing and the standalone speed-test service."""
import base64
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PIL import Image

from harnessedit.common.paths import atomic_json, read_json
from tools import test_generator_speed as speed


def image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(stream, format="PNG")
    return stream.getvalue()


class GeneratorSpeedTests(unittest.TestCase):
    def test_ratios_use_only_common_successes_and_never_warmup_or_fast_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks = [{"sample_id": name} for name in ("a", "b", "c")]
            for name, multiplier in zip(speed.GENERATORS, (1, 11, 23)):
                atomic_json(root / name / "warmup-1.json", {"status": "completed", "seconds": 9999})
                for task, seconds in zip(tasks, (2, 4, 1000)):
                    folder = root / name / task["sample_id"]
                    atomic_json(folder / "timing.json", {"status": "completed", "seconds": seconds * multiplier})
                    (folder / "output.png").write_bytes(image_bytes())
            atomic_json(root / speed.GENERATORS[-1] / "c/timing.json", {"status": "failed", "seconds": .001})
            with redirect_stdout(io.StringIO()) as terminal:
                speed.summarize(root, tasks)
            result = read_json(root / "summary.json")
            self.assertEqual(result["common_sample_ids"], ["a", "b"])
            self.assertEqual([row["mean_seconds"] for row in result["models"]], [3, 33, 69])
            self.assertEqual([row["ratio_to_flux"] for row in result["models"]], [1, 11, 23])
            self.assertIn("23.000 : 1.000 : 11.000", terminal.getvalue())

    def test_edit_uses_server_seconds_not_network_or_queue_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.png"
            source.write_bytes(image_bytes())
            task = {"instruction": "Make the car red", "images": [str(source)]}
            spec = {"model": "model", "default_params": {"steps": 28, "timeout": 60, "seed": 0}}
            response = {"execution": {"service_seconds": 3.25, "queue_seconds": 40},
                        "data": [{"b64_json": base64.b64encode(image_bytes()).decode()}]}
            with patch.object(speed, "http_json", return_value=response) as http:
                _, result = speed.edit("http://127.0.0.1:9000", task, spec, 17)
            self.assertEqual(result["seconds"], 3.25)
            payload = http.call_args.kwargs["payload"]
            self.assertEqual(payload["prompt"], task["instruction"])
            self.assertEqual(payload["steps"], 28)
            self.assertEqual(payload["seed"], 17)
            self.assertNotIn("timeout", payload)

    def test_timeout_stops_current_model_without_queuing_more_tasks(self):
        from contextlib import nullcontext
        tasks = [{"sample_id": "a"}, {"sample_id": "b"}]
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(speed, "model_service", return_value=nullcontext("http://local")), \
                patch.object(speed, "edit", side_effect=TimeoutError("deadline")) as edit, \
                redirect_stdout(io.StringIO()):
            root = Path(directory)
            speed.collect(root, "model", {}, SimpleNamespace(warmup=0, seed=0), "0", [], tasks)
            self.assertEqual(edit.call_count, 1)
            self.assertEqual(read_json(root / "model/a/timing.json")["status"], "failed")
            self.assertFalse((root / "model/b/timing.json").exists())

    def test_resume_skips_completed_edits_and_preheats_only_when_model_is_loaded(self):
        from contextlib import nullcontext
        tasks = [{"sample_id": "a"}, {"sample_id": "b"}]
        args = SimpleNamespace(warmup=1, seed=0)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(speed, "model_service", return_value=nullcontext("http://local")) as service, \
                patch.object(speed, "edit", return_value=(image_bytes(), {"status": "completed", "seconds": 3})) as edit, \
                redirect_stdout(io.StringIO()):
            root = Path(directory)
            atomic_json(root / "model/a/timing.json", {"status": "completed", "seconds": 2})
            (root / "model/a/output.png").write_bytes(image_bytes())
            speed.collect(root, "model", {}, args, "0", [], tasks)
            self.assertEqual([call.args[1]["sample_id"] for call in edit.call_args_list], ["a", "b"])
            self.assertEqual(read_json(root / "model/a/timing.json")["seconds"], 2)
            self.assertEqual(read_json(root / "model/b/timing.json")["seconds"], 3)
            edit.reset_mock()
            service.reset_mock()
            speed.collect(root, "model", {}, args, "0", [], tasks)
            service.assert_not_called()
            edit.assert_not_called()

    def test_auto_gpu_honors_visible_devices_and_avoids_busy_cards(self):
        result = SimpleNamespace(stdout="0, GPU-0, 0, 0\n1, GPU-1, 50000, 50\n2, GPU-2, 0, 0\n")
        with patch.object(speed.subprocess, "run", return_value=result), \
                patch.dict(speed.os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}):
            self.assertEqual(speed.select_gpu("auto"), "2")

    def test_standalone_service_does_not_publish_or_use_framework_pool_and_cleans_up(self):
        process = Mock(pid=12345)
        process.poll.return_value = None
        args = SimpleNamespace(config_dir="configs", dtype="bfloat16", load_timeout=30)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(speed.subprocess, "Popen", return_value=process) as launch, \
                patch.object(speed, "http_json", return_value={"generator_id": "model"}), \
                patch.object(speed, "stop_service_groups") as stop, \
                patch.object(speed.socket, "socket") as socket_factory:
            socket_factory.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 9000)
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with speed.model_service("model", {"model_path": "weights"}, args, "6", root, ["python"]):
                    raise RuntimeError("interrupted")
            command = launch.call_args.args[0]
            self.assertEqual(command[command.index("--visible-devices") + 1], "6")
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            self.assertEqual(launch.call_args.kwargs["env"]["EDITROUTER_SERVICE_MANIFEST"],
                             str(root / ".private_service_pool.json"))
            self.assertFalse((root / ".private_service_pool.json").exists())
            stop.assert_called_once_with([12345])


if __name__ == "__main__":
    unittest.main()
