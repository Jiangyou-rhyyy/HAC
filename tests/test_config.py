import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from config import load_config


class TestExperimentConfig(unittest.TestCase):
    def test_experiment_script_and_name_load_same_settings(self):
        script = Path(__file__).resolve().parents[1] / "scripts/train_la_5.sh"
        overrides = dict(
            data_root=Path("la_data"), data_dir=None, list_dir=None, gpu=-1
        )
        from_script = load_config(SimpleNamespace(cfg=str(script), **overrides))
        from_name = load_config(SimpleNamespace(cfg="la_5", **overrides))
        self.assertEqual(from_script, from_name)
        self.assertEqual(from_script["experiment"], "la_5")
        self.assertEqual(from_script["labeled_num"], 4)
        self.assertEqual(from_script["base_lr"], 0.01)
        self.assertEqual(from_script["gpu"], -1)

    def test_custom_yaml_overrides_shared_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "quick.yaml"
            source.write_text("max_iterations: 4\nbase_lr: 0.001\n", encoding="utf-8")
            cli = SimpleNamespace(
                cfg=str(source),
                data_root=Path("data"),
                data_dir=None,
                list_dir=None,
                gpu=None,
            )
            settings = load_config(cli)

        self.assertEqual(settings["experiment"], "quick")
        self.assertEqual(settings["max_iterations"], 4)
        self.assertEqual(settings["base_lr"], 0.001)
        self.assertEqual(settings["batch_size"], 4)
