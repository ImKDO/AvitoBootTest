"""Text preparation and source offsets only; no classifier is run."""

import unittest

from price_model.text import amount, preprocess_text, preprocess_turn, price_spans, tokenize


class TextPreparationTests(unittest.TestCase):
    def test_lemmatization_and_stopwords(self):
        self.assertEqual(preprocess_text("Здравствуйте! Покупатели предлагают цены."),
                         "покупатель предлагать глагол_pres цена")

    def test_negation_and_price_prepositions_survive(self):
        words = preprocess_text("Я не куплю за 12 тысяч, бюджет от 10 до 11.").split()
        self.assertTrue({"я", "не", "за", "от", "до", "купить"}.issubset(words))
        self.assertNotEqual(preprocess_text("Куплю за 12 тысяч"),
                            preprocess_text("Не куплю за 12 тысяч"))

    def test_historical_purchase_remains_distinct(self):
        past = preprocess_text("Купил за 12000")
        future = preprocess_text("Куплю за 12000")
        self.assertIn("купить", past)
        self.assertIn("купить", future)
        self.assertIn("глагол_past", past)
        self.assertIn("глагол_futr", future)

    def test_speaker_survives_lemmatization_on_every_token(self):
        seller = preprocess_turn("С таким бюджетом не работаю", True)
        buyer = preprocess_turn("С таким бюджетом не работаю", False)
        self.assertIn("продавец_бюджет", seller.split())
        self.assertIn("продавец_не", seller.split())
        self.assertIn("покупатель_бюджет", buyer.split())
        self.assertNotIn("продавец_бюджет", buyer.split())
        self.assertEqual(preprocess_turn("<IMAGE> ?", True), "")

    def test_prices_keep_original_spelling_and_offsets(self):
        for raw in ("12,5К", "1\u202f250\u202f000 ₽", "$12,5к", "тыс. 5 рублей", "два миллиона"):
            text = "За " + raw + " готов забрать!"
            self.assertIn(raw, [text[a:b] for a, b in price_spans(text)], raw)
            self.assertTrue(all(text[t.start:t.end] == t.text for t in tokenize(text)))

    def test_filtering_measurements_dates_and_placeholders(self):
        text = "<PHONE-#123> <IMAGE> iPhone12 128гб, 50м2, 20см, 12.12.2026 в 12:30"
        self.assertEqual(price_spans(text), [])
        cleaned = preprocess_text(text)
        self.assertNotIn("123", cleaned)
        self.assertIn("дата", cleaned)
        self.assertIn("время", cleaned)

    def test_budget_not_filtered_as_minutes(self):
        text = "За 5000 минимум, к 12 приеду"
        prices = [text[a:b] for a, b in price_spans(text)]
        self.assertIn("5000", prices)
        self.assertNotIn("к 12", prices)
        self.assertEqual(amount("5000")[0], 5000)

    def test_money_does_not_cross_redaction_or_newline(self):
        for text in ("12<PHONE-#0>тысяч", "$<PHONE-#0>12", "12\nтысяч"):
            self.assertFalse(any("<" in text[a:b] or "\n" in text[a:b]
                                 for a, b in price_spans(text)))


if __name__ == "__main__":
    unittest.main()
