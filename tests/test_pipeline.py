"""Protocol tests without training, GPU or model downloads."""
import json
from pathlib import Path
import unittest

import pandas as pd

from price_model.candidates import make_candidates
from price_model.pipeline import Settings, validate_answer
from price_model.scoring import choose_prices, evaluate, top_prices, tune_thresholds


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.payload = json.dumps([
            {"side": True, "text": "Могу за 14000"},
            {"side": False, "text": "За 12,5к заберу"},
        ])
        self.frame = pd.DataFrame({"chat_id": ["007", "008", "009"],
                                   "vertical": "Services", "payload": self.payload,
                                   "target": ["12,5к", "NONE", "12,5к"]})

    def test_candidate_coverage_is_independent_of_labels(self):
        gold = make_candidates(self.frame)
        blank = make_candidates(self.frame.drop(columns="target"))
        pd.testing.assert_frame_equal(gold.drop(columns="label"), blank.drop(columns="label"))
        self.assertEqual(set(gold.price), {"12,5", "12,5к"})

    def test_threshold_uses_winners_and_keeps_ties_together(self):
        rows = pd.DataFrame({"chat_id": ["007", "007", "008"], "vertical": "Services",
                             "prob": [.9, .8, .9], "amount": [12500, 20000, 12500],
                             "price": ["12,5к", "20000", "12,5к"], "price_len": [5, 5, 5]})
        top = top_prices(rows)
        cut = tune_thresholds(self.frame, top)
        self.assertAlmostEqual(cut["Services"], .9)
        actual = choose_prices(self.frame, top, cut)
        self.assertEqual(list(actual.target_price), ["12,5к", "12,5к", "NONE"])
        self.assertEqual(evaluate(actual)["Services"], dict(P=2, T=2, C=1, f1=.5))
        with self.assertRaises(ValueError):
            tune_thresholds(self.frame, rows)

    def test_reject_seller_price_missing_id_and_reformatted_amount(self):
        output = self.frame[["chat_id", "target"]].rename(columns={"target": "target_price"})
        validate_answer(self.frame, output)
        for text in ["14000", "12500", ""]:
            with self.assertRaises(ValueError):
                validate_answer(self.frame, output.assign(target_price=text))
        with self.assertRaises(ValueError):
            validate_answer(self.frame, output.iloc[1:])

    def test_no_training_by_default(self):
        self.assertEqual(Settings(Path(".")).mode, "replay")
        with self.assertRaises(ValueError):
            Settings(Path("."), mode="unexpected")


if __name__ == "__main__":
    unittest.main()
