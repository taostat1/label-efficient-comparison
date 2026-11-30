"""The manuscript audit distinguishes interval coverage, choice and label cost."""

import csv
import importlib.util
import json
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "reproduction" / "audit.py"
SPEC = importlib.util.spec_from_file_location("manuscript_audit", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class ManuscriptAuditTest(unittest.TestCase):
    def test_interval_and_choice_counts(self):
        rows = audit.two_rule_summary()
        for target, counts in (("fixed", [840, 824, 838]), ("population", [108, 108, 108])):
            selected = [row for row in rows if row["target"] == target]
            self.assertEqual([sum(row[k] for row in selected) for k in ("paths", "inside", "within_g")], counts)
        v4 = [row for row in rows if row["target"] == "population" and row["plan"] == "V4"]
        self.assertEqual({row["representation"]: row["paths"] for row in v4}, {"native": 12, "projected": 12})

    def test_multi_rule_matched_costs(self):
        rows = audit.multi_rule_summary()
        self.assertEqual(sum(row["within_g"] for row in rows), 96)
        by_plan = {row["design"]: row for row in rows if row["g"] == .0025}
        self.assertEqual(by_plan["ADE20K 8 splits"]["saving_pct"], -10.4)
        self.assertEqual(by_plan["ADE20K 32 splits"]["saving_pct"], 31.6)

    def test_readme_replay_matches_the_projected_image_path(self):
        replay = json.loads((SCRIPT.parents[1] / "docs/label-replay/path.json").read_text(encoding="utf-8"))
        with (SCRIPT.parent / "records/two_rule_intervals.csv").open(encoding="utf-8-sig", newline="") as handle:
            record, = (row for row in csv.DictReader(handle)
                       if row["target"] == "fixed" and row["plan"] == "coverage"
                       and row["dataset"] == replay["dataset"] and row["representation"] == replay["representation"]
                       and int(row["seed"]) == replay["seed"] and float(row["g"]) == replay["tolerance"])
        last = replay["inspections"][-1]
        for end in ("lower", "upper"):
            self.assertAlmostEqual(last[end], float(record[end]), places=10)
        self.assertEqual(last["choice"], record["choice"])
        self.assertEqual(replay["comparison_labels"] + replay["final_new"], int(record["labels"]))
        bought = {item["key"]: item["first_draw"] for item in replay["labels"]}
        self.assertEqual([sum(bought[k] == draw["n"] for k in draw["pair"]) for draw in replay["draws"]],
                         [2, 1, 0])
