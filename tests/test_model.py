"""Synthetic features, logits and saved scores only. No model download or fitting."""

import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from pathlib import Path
from price_model.rubert import (make_examples, optimizer_groups, OfferPriceBert,
                                multitask_losses, multitask_probabilities, span_vectors)
from price_model.training import batch_loss, cross_fit
from price_model.scoring import diagnostics
from price_model.pipeline import Settings
from price_model.candidates import VERTICALS, make_candidates
from price_model.features import offer_inputs, CATEGORIES, numeric_inputs


class Tokens:
    cls_token_id, sep_token_id = 101, 102

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(len(text))),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}

    def pad(self, rows, **kwargs):
        return {"input_ids": torch.tensor([row["input_ids"] for row in rows])}


class DialogueHeadsTests(unittest.TestCase):
    def test_two_heads_and_optimizer_shapes_without_weights(self):
        class ShapeEncoder(torch.nn.Module):
            config = SimpleNamespace(hidden_size=768)

            def forward(self, input_ids):
                shape = (*input_ids.shape, self.config.hidden_size)
                return SimpleNamespace(last_hidden_state=torch.empty(shape, device="meta"))

        # Meta tensors hold only shape information, with no model weights or data.
        with torch.device("meta"):
            model = OfferPriceBert(ShapeEncoder(), 70 + len(VERTICALS))
            outputs = model({"input_ids": torch.empty(2, 256, dtype=torch.long)},
                            torch.empty(5, dtype=torch.long), torch.empty(5, 2, dtype=torch.long),
                            torch.empty(5, 70 + len(VERTICALS)))
        self.assertEqual(outputs.shape, (5, 2))
        groups = optimizer_groups(model, 2e-5, 1e-4)
        trained = [id(p) for g in groups if g["lr"] == 1e-4 for p in g["params"]]
        self.assertCountEqual(trained, [id(p) for p in model.head.parameters()])

    def test_structured_features_and_boundary_labels_are_aligned(self):
        payload = json.dumps([{"side": False, "text": "Сначала 3, но хотелось бы в тысяч 5 уложиться."}])
        chats = pd.DataFrame([dict(chat_id="007", vertical="Services", payload=payload, target="тысяч 5")])
        spans = make_candidates(chats)
        spans.index = [11, 17, 19, 23]
        features = offer_inputs(chats, spans)
        numeric = numeric_inputs(features)
        self.assertEqual(set(numeric), set(features) - set(CATEGORIES))
        self.assertEqual(len(numeric.columns), 70)
        self.assertTrue({"missing_unit", "preceded_by_scale", "seller_counter"} <= set(numeric))
        self.assertFalse({"label", "target", "chat_id"} & set(numeric))
        scaler = StandardScaler().fit(numeric)
        examples = make_examples(chats, spans, Tokens(), scaler, numeric_features=numeric)
        self.assertEqual(len(examples), 1)
        window = examples[0]
        self.assertEqual(window["features"].shape, (4, len(numeric.columns) + len(VERTICALS)))
        labels = dict(zip(spans.iloc[window["rows"]].price, window["labels"]))
        self.assertEqual(labels["тысяч 5"], 1.)
        self.assertEqual(labels["5"], 0.)
        self.assertEqual(labels["тысяч"], 0.)
        self.assertTrue(np.isnan(labels["3"]))
        with self.assertRaisesRegex(ValueError, "row order"):
            make_examples(chats, spans, Tokens(), scaler, numeric_features=numeric.iloc[::-1])

    def test_boundaries_use_first_and_last_included_tokens(self):
        hidden = torch.arange(12.).reshape(2, 6, 1)
        actual = span_vectors(hidden, torch.tensor([1, 0]), torch.tensor([[1, 4], [2, 3]]))
        torch.testing.assert_close(actual, torch.tensor([[6., 7., 9., 8.], [0., 2., 2., 2.]]))

    def test_hard_negatives_compete_twice_and_repeated_gold_is_marginalized(self):
        logits = torch.zeros(5, 2, requires_grad=True)
        labels = torch.tensor([1., 1., 0., torch.nan, 0.])
        offer, rank = multitask_losses(logits, labels, [4, 1])
        self.assertAlmostEqual(offer.item(), math.log(2), places=6)
        # Two copies of the correct spelling, one overlapping error and one other price.
        self.assertAlmostEqual(rank.item(), math.log((2 + 2 + 1) / 2) / 2, places=6)
        (offer + rank).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad[0, 1].item(), 0.)
        self.assertGreater(logits.grad[3, 1].item(), 0.)
        torch.testing.assert_close(logits.grad[2, 1], 2 * logits.grad[3, 1])
        self.assertEqual(logits.grad[4, 1].item(), 0.)
        self.assertGreater(logits.grad[4, 0].item(), 0.)

    def test_all_none_chats_have_finite_detection_and_zero_price_gradient(self):
        logits = torch.tensor([[-20., 1000.], [3., -1000.], [-1., 7.]], requires_grad=True)
        offer, rank = multitask_losses(logits, torch.zeros(3), [2, 1])
        self.assertEqual(rank.item(), 0.)
        (offer + rank).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(logits.grad[:, 1], torch.zeros(3))
        self.assertGreater(logits.grad[1, 0].item(), 0.)

    def test_separate_windows_share_detection_and_ranking(self):
        windows = [{"tokens": {"input_ids": [1, 2, 3]}, "rows": [i], "spans": [(1, 2)],
                    "labels": np.array([label], dtype=np.float32),
                    "features": np.array([[i, -i]], dtype=np.float32)}
                   for i, label in enumerate([0., np.nan, 1.])]
        def fake_encoder(tokens, owners, spans, features):
            return features
        actual = batch_loss(fake_encoder, Tokens(), [windows], 2, torch.device("cpu"),
                            torch.float32, components=True)
        expected = multitask_losses(torch.tensor([[0., 0.], [1., -1.], [2., -2.]]),
                                    torch.tensor([0., torch.nan, 1.]), [3])
        torch.testing.assert_close(actual, torch.stack(expected))

    def test_score_factorization_uses_text_not_numeric_equality_or_row_order(self):
        spans = pd.DataFrame({"chat_id": ["007", "009", "007", "007"],
                              "price": ["5 тыс", "100", "5000", "5 тыс"]}, index=[4, 8, 1, 17])
        logits = np.array([[-8., 1000.], [1000., -1000.], [0., 1000.], [-2., 1000.]])
        joint, offer = multitask_probabilities(spans, logits)
        np.testing.assert_allclose(offer, [.5, 1., .5, .5])
        np.testing.assert_allclose(joint, [1/3, 1., 1/6, 1/3])
        self.assertAlmostEqual(joint[0] + joint[2], offer[0])

    def test_folds_average_joint_probabilities_and_exclude_missing_targets(self):
        train = pd.DataFrame({"chat_id": list("abcd"), "target": ["30", "NONE", "40", "500"]})
        spans = pd.DataFrame({"chat_id": list("abcdee"), "label": [1., 0., 1., np.nan, np.nan, np.nan],
                              "price": ["30", "70", "40", "80", "50", "10"], "amount": 10.,
                              "vertical": "Services", "price_len": 2, "message_id": 0, "start": 0, "end": 2})
        folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
        def fake_fold(chats, candidates, fit, score, *args, numeric_features):
            self.assertFalse((fit & score).any())
            self.assertFalse(fit[3:].any())
            self.assertEqual(list(numeric_features), ["digits"])
            p, conditional = (.2, .9) if fit[0] else (.8, .1)
            presence = np.full(score.sum(), p)
            joint = presence.copy()
            joint[-2:] *= [conditional, 1 - conditional]
            return (joint, presence), {"loss": []}
        features = pd.DataFrame({**dict.fromkeys(CATEGORIES, "-"), "digits": [2] * len(spans)})
        with patch("price_model.training.make_folds", return_value=folds), \
             patch("price_model.training.likely_identifiers", return_value=False), \
             patch("price_model.training.write_json"), patch("price_model.training.bert_fold", side_effect=fake_fold), \
             patch("price_model.training.tree_scores", return_value=np.zeros(4)):
            scored = cross_fit(train, None, spans, features, None, Settings(root=Path("."), folds=2),
                               torch.device("cpu"), torch.float32)
        np.testing.assert_allclose(scored.bert_offer, [.8, .8, .2, .2, .5, .5])
        np.testing.assert_allclose(scored.bert, [.8, .8, .2, .2, .13, .37])
        np.testing.assert_allclose(scored.bert_price_given_offer, [1., 1., 1., 1., .26, .74])

    def test_diagnostics_distinguish_partial_spans_from_unrelated_amounts(self):
        rows = pd.DataFrame({"chat_id": list("abcd"), "vertical": "Services",
                             "target": ["тысяч 5", "тысяч 5", "NONE", "100"],
                             "target_price": ["5", "5", "8", "NONE"]})
        spans = pd.DataFrame({"chat_id": list("abcab"), "message_id": [0, 1, 0, 0, 0],
                              "price": ["5", "5", "8", "тысяч 5", "тысяч 5"],
                              "start": [6, 6, 0, 0, 0], "end": [7, 7, 1, 7, 7],
                              "bert_offer": [.7, .8, .2, .7, .8]})
        stats = diagnostics(rows, spans.iloc[:3], spans, offer_head=True)["Services"]
        self.assertEqual(stats["wrong_price"], 2)
        self.assertEqual(stats["truncated_top1"], 1)
        self.assertEqual(stats["extra"], 1)
        self.assertEqual(stats["miss"], 1)
        self.assertAlmostEqual(stats["presence_f1"], 4/6)
        self.assertAlmostEqual(stats["offer_head_f1_at_0_5"], 4/5)


if __name__ == "__main__":
    unittest.main()
