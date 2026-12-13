"""Synthetic tests for the Services-only ranker and its threshold."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from price_model.ranker import dialogue_loss, price_probabilities, score_ranker_folds
from price_model.votes import ranker_votes, combine_scores


class RankerTest(unittest.TestCase):
    def setUp(self):
        self.train = pd.DataFrame({"chat_id": ["a", "b"], "vertical": "Services", "target": ["20", "NONE"]})
        self.test = pd.DataFrame({"chat_id": ["d", "e"], "vertical": "Services"})
        self.scores = pd.DataFrame({"chat_id": ["a", "b", "c", "c", "d", "f"],
                                    "vertical": ["Services"] * 5 + ["Goods"],
                                    "price": ["20", "15", "тысяч 5", "5", "10к", "100"],
                                    "likely_identifier": False, "catboost": .5, "bert": .5})
        self.top = pd.DataFrame({"chat_id": ["a", "b", "c"], "price": ["20", "15", "тысяч 5"],
                                 "prob": [.75, .5, .76]})
        for column in ("ranker", "exact", "offer"):
            self.top[column] = self.top.prob
        self.saved = pd.Series(["NONE", "10к"], index=["e", "d"])

    def test_vote_is_for_the_exact_string_and_services_only(self):
        votes, cut = ranker_votes(self.train, self.test, self.scores, self.top, self.saved)
        self.assertAlmostEqual(cut, .75)
        self.assertEqual(votes.at["b"], "NONE")
        votes.loc["f"] = "100"
        result = combine_scores(self.scores, votes)
        self.assertEqual(list(result.ranker_vote), [1, 0, 1, 0, 1, 0])
        np.testing.assert_allclose(result.blend, [.6, .4, .6, .4, .6, .5])

    def test_train_and_replay_votes_agree_and_eval_cannot_set_threshold(self):
        live = pd.concat([self.top, self.top.iloc[[0]].assign(chat_id="d", price="10к")], ignore_index=True)
        a, t1 = ranker_votes(self.train, self.test, self.scores, live)
        b, t2 = ranker_votes(self.train, self.test, self.scores, self.top, self.saved)
        self.assertEqual(t1, t2)
        np.testing.assert_allclose(combine_scores(self.scores, a).blend, combine_scores(self.scores, b).blend)

    def test_votes_must_be_valid_candidates(self):
        for bad in [pd.Series(["10", "NONE"], index=["d", "e"]), self.saved.iloc[:1]]:
            with self.assertRaises(ValueError):
                ranker_votes(self.train, self.test, self.scores, self.top, bad)
        with self.assertRaises(ValueError):
            ranker_votes(self.train, self.test, self.scores, self.top.assign(prob=.99), self.saved)

    def test_ranker_handles_repeated_prices_and_none(self):
        frame = pd.DataFrame({"chat_id": ["a", "a", "a", "b"], "price": ["5", "5", "5к", "1"]})
        np.testing.assert_allclose(price_probabilities(frame, np.zeros(4)), [.5, .5, .25, .5])
        loss = dialogue_loss(torch.zeros(4), torch.tensor([True, True, False, False]), [3, 1])
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)

    def test_fold_exclusion_and_external_average_without_fitting(self):
        spans = self.scores.iloc[[0, 1, 4]].copy().reset_index(drop=True)
        spans["label"] = [1., 0., np.nan]
        spans["amount"] = 1.
        spans["price_len"] = spans.price.str.len()
        parts = [(np.array([0]), np.array([1])), (np.array([1]), np.array([0]))]

        def fake_tree(features, candidates, fit, predict, *, exact, device):
            self.assertFalse((fit & predict).any())
            self.assertFalse(fit[2])
            return np.full(predict.sum(), .9 if exact else .3)

        def fake_net(inputs, candidates, fit, predict, seed):
            self.assertFalse((fit & predict).any())
            return np.full(predict.sum(), .2 if fit[0] else .6)

        with patch("price_model.ranker.ranker_inputs", return_value=None), \
             patch("price_model.ranker.train_ranker", side_effect=fake_net), \
             patch("price_model.ranker.tree_scores", side_effect=fake_tree):
            out = score_ranker_folds(self.train, spans, None, None, parts, "cpu")
        np.testing.assert_allclose(out.ranker, [.6, .2, .4])
        np.testing.assert_allclose(out.prob, (np.array([.6, .2, .4]) + 1.2) / 3)
