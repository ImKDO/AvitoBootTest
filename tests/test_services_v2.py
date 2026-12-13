"""Synthetic texts and logits only. No pretrained weights or model fitting."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from price_model.candidates import make_candidates
from price_model.hierarchy import grouped_logits
from price_model.inputs import pack_context, ruble_tokenizer
from price_model.mentions import buyer_mentions, mention_amount
from price_model.pipeline import Settings
from price_model.rubert import context_turns, mention_ids, multitask_losses, multitask_probabilities
from price_model.training import batch_loss, predict


class Tokens:
    sep_token_id = 102

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text)}

    def pad(self, rows, **kwargs):
        return {"input_ids": torch.tensor([row["input_ids"] for row in rows])}


class ServicesTest(unittest.TestCase):
    def test_profile(self):
        self.assertEqual(Settings(Path(".")).profile, "classic")
        self.assertEqual(Settings(Path("."), mode="train").profile, "services_v2")
        with self.assertRaises(ValueError):
            Settings(Path("."), profile="oops")

    def test_money_normalizer_preserves_original_offsets(self):
        vocab = {"[UNK]": 0, "3500": 1, "руб": 2}
        backend = Tokenizer(models.WordPiece(vocab=vocab, unk_token="[UNK]"))
        backend.normalizer = normalizers.BertNormalizer()
        backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        token = ruble_tokenizer(SimpleNamespace(backend_tokenizer=backend))
        self.assertEqual(backend.encode("3500₽").tokens, ["[UNK]"])
        for text, expected in [("3500₽", [(0, 4), (4, 5)]), ("₽3500", [(0, 1), (1, 5)])]:
            result = token.backend_tokenizer.encode(text)
            self.assertNotIn("[UNK]", result.tokens)
            self.assertEqual(result.offsets, expected)

    def test_opening_and_budget(self):
        messages = [{"side": False, "text": "Я хочу продать ноутбук"},
                    {"side": True, "text": "Подробности " * 7},
                    {"side": False, "text": "Есть документы"},
                    {"side": False, "text": "За 7000"},
                    {"side": True, "text": "Спасибо"}]
        lines = context_turns(messages, 3)
        ids, stats = pack_context(messages, 3, lines, Tokens(), 3)
        self.assertLessEqual(len(ids), 250)
        self.assertTrue(stats["old_cut"])
        self.assertFalse(stats["neighbor_cut"])
        self.assertTrue(stats["opener_complete"])
        self.assertIn("продать", "".join(c for c in ids if isinstance(c, str)))
        ids, _ = pack_context(messages, 3, lines, Tokens(), 157)
        self.assertLessEqual(len(ids), 96)
        self.assertFalse(pack_context(messages, 2, context_turns(messages, 2), Tokens(), 5)[1]["opener_added"])

    def test_groups_and_rates(self):
        for text, expected in [("пару т", 2000), ("1500 за 1 кв. м", 1500),
                               ("15000  за человека", 15000), ("7000 дирхам", 7000)]:
            candidates = buyer_mentions(text, True)
            rule = next(rule for a, b, _, _, rule, _ in candidates if text[a:b] == text)
            self.assertEqual(mention_amount(text, rule)[0], expected)
        text = "10–12 тысяч"
        keys = {text[a:b]: key for a, b, _, key, *_ in buyer_mentions(text, True)}
        self.assertNotEqual(keys["10"], keys["12"])
        self.assertEqual(keys["12"], keys["12 тысяч"])
        self.assertEqual(keys["12"], keys["10–12 тысяч"])
        self.assertEqual(keys["12"], keys["тысяч"])

    def test_no_target_leakage_and_no_cross_chat_groups(self):
        payload = json.dumps([{"side": False, "text": "3 метра, готов за 1500 за 1 кв. м"},
                              {"side": True, "text": "9000 руб"},
                              {"side": False, "text": "3500₽"}])
        raw = pd.DataFrame(dict(chat_id=["001", "002", "003"], vertical=["Services", "Services", "Goods"],
                                payload=payload, target=["1500 за 1 кв. м", "NONE", "NONE"]))
        c = make_candidates(raw, enhanced=True)
        other = make_candidates(raw.drop(columns="target"), enhanced=True)
        pd.testing.assert_frame_equal(c.drop(columns="label"), other.drop(columns="label"))
        self.assertNotIn("9000", c.price.values)
        self.assertNotIn("1500 за 1 кв. м", c[c.vertical.eq("Goods")].price.values)
        ids = mention_ids(c)
        self.assertTrue((ids[c.vertical.eq("Goods")] == -1).all())
        self.assertFalse(set(ids[c.chat_id.eq("001")]) & set(ids[c.chat_id.eq("002")]))
        self.assertEqual(set(c[c.price.eq("3") & c.vertical.eq("Services")].weak_money), {0.})
        self.assertEqual(set(c[c.price.eq("3500₽") & c.vertical.eq("Services")].weak_money), {1.})

    def test_group_mass_and_other_vertical(self):
        logits = torch.zeros(4, 3, requires_grad=True)
        adjusted, _, money = grouped_logits(logits, np.array([4, 4, 7, -1]))
        self.assertTrue(torch.isnan(money[-1]))
        torch.testing.assert_close(adjusted[-1], logits[-1, :2])
        frame = pd.DataFrame(dict(chat_id=["a", "a", "a", "b"], price=["5", "5к", "7", "8"]))
        scores, offer = multitask_probabilities(frame, adjusted.detach().numpy())
        np.testing.assert_allclose(offer, [.25, .25, .25, .5], atol=1e-6)
        np.testing.assert_allclose(scores, [.0625, .0625, .125, .5], atol=1e-6)

    def test_auxiliary_signal_and_gradients(self):
        logits = torch.zeros(5, 3, requires_grad=True)
        labels = torch.tensor([1., 0., torch.nan, 0., 0.])
        groups = np.array([1, 1, 2, 3, 4])
        hints = np.array([0., 0., 0., np.nan, 1.])
        out, aux, _ = grouped_logits(logits, groups, labels, hints)
        grads = torch.autograd.grad(aux, logits, retain_graph=True)[0][:, 2]
        self.assertLess(grads[0], 0)  # gold overrides a wrong hint
        self.assertGreater(grads[2], 0)
        self.assertEqual(grads[3], 0)  # NONE is not a negative money label
        self.assertLess(grads[4], 0)
        (sum(multitask_losses(out, labels, [3, 2])) + aux).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        for ids in [np.array([-1]*5), groups]:
            out, loss, _ = grouped_logits(torch.full((5, 3), -1000.), ids,
                                           torch.zeros(5), np.full(5, np.nan))
            self.assertTrue(torch.isfinite(out).all())
            self.assertEqual(loss, 0.)

    def test_groups_across_windows_and_inference_order(self):
        windows = [dict(tokens={"input_ids": [1, 2, 3]}, rows=[i], spans=[(1, 2)],
                        labels=np.array([float(i == 1)], np.float32), groups=np.array([0 if i < 2 else 1]),
                        weak_money=np.array([np.nan]), features=np.zeros((1, 3), np.float32))
                   for i in [2, 1, 0]]
        class Stub(torch.nn.Module):
            def forward(self, tokens, owners, spans, features):
                return features
        stub = Stub()
        cpu = torch.device("cpu")
        components = batch_loss(stub, Tokens(), [windows], 2, cpu, torch.float32, components=True)
        self.assertEqual(len(components), 3)
        self.assertTrue(torch.isfinite(components).all())
        frame = pd.DataFrame(dict(chat_id="a", price=["5", "5к", "7"], message_id=1, anchor=[1, 1, 7]))
        args = SimpleNamespace(profile="services_v2", batch_size=1)
        p, o, m = predict(stub, Tokens(), windows, frame, args, cpu, torch.float32)
        np.testing.assert_allclose(p, [.0625, .0625, .125], atol=1e-6)
        np.testing.assert_allclose(o, .25, atol=1e-6)
        np.testing.assert_allclose(m, .5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
