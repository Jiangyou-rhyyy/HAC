import tempfile
import unittest
from pathlib import Path

from datasets.volumes import case_paths


class TestCaseSplits(unittest.TestCase):
    def test_pancreas_case_cannot_appear_in_both_training_streams_under_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data").mkdir()
            (root / "data/0001.h5").touch()
            (root / "train_lab.txt").write_text("0001\n", encoding="utf8")
            (root / "train_unlab.txt").write_text("0001.h5\n", encoding="utf8")
            args = {
                "root_path": root,
                "dataset": "pancreas",
                "labeled_num": 1,
                "max_samples": 2,
                "list_dir": ".",
                "data_dir": "data",
            }
            with self.assertRaisesRegex(ValueError, "Duplicate case file"):
                case_paths(args, "train")


if __name__ == "__main__":
    unittest.main()
