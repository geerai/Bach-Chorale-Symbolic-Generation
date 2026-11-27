import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class RepositoryArtifactTests(unittest.TestCase):
    def test_recorded_dataset_split(self):
        metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
        dataset = metrics["dataset"]
        self.assertEqual(dataset["usable_chorales"], 368)
        self.assertEqual(
            dataset["train_chorales"]
            + dataset["validation_chorales"]
            + dataset["test_chorales"],
            368,
        )
        self.assertEqual(dataset["vocabulary_size"], 48)

    def test_model_beats_recorded_baselines(self):
        metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
        task_1 = metrics["task_1_unconditional_soprano"]
        self.assertLess(task_1["test_perplexity"], task_1["unigram_baseline_perplexity"])
        task_2 = metrics["task_2_soprano_conditioned_harmonization"]
        for scores in task_2["frame_accuracy"].values():
            self.assertGreater(scores["lstm"], scores["majority_vote"])

    def test_demo_assets_are_present(self):
        images = list((ROOT / "docs" / "assets" / "images").glob("*.png"))
        audio = list((ROOT / "docs" / "assets" / "audio").glob("*.wav"))
        self.assertEqual(len(images), 8)
        self.assertEqual(len(audio), 6)
        self.assertTrue((ROOT / "docs" / "assets" / "bach-chorale-case-study.pdf").exists())

    def test_site_has_no_missing_local_assets(self):
        html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
        for marker in ('src="', 'href="'):
            for fragment in html.split(marker)[1:]:
                target = fragment.split('"', 1)[0]
                if target.startswith(("http", "#", "mailto:")):
                    continue
                self.assertTrue((ROOT / "docs" / target).exists(), target)


if __name__ == "__main__":
    unittest.main()
