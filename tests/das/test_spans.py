from __future__ import annotations

import unittest

from interference_suite.das.spans import (
    add_span_columns,
    build_prompt_with_spans,
    last_non_whitespace_token_in_char_span,
    resolve_token_site,
)
from interference_suite.common.base import Event, VERBS
from interference_suite.forms.negation_forms import TIER1_FORM_KEYS, render_polarity


class OffsetTokenizer:
    """Minimal tokenizer stub exposing offsets for a single fixed string."""

    def __init__(self, text: str, offsets: list[tuple[int, int]]):
        self.text = text
        self.offsets = offsets

    def __call__(self, text: str, **kwargs):
        if text != self.text:
            raise AssertionError(f"Unexpected text: {text!r}")
        return {"offset_mapping": self.offsets}


class CharacterTokenizer:
    """Offset tokenizer with one token per non-whitespace character."""

    def __call__(self, text: str, **kwargs):
        return {
            "offset_mapping": [
                (idx, idx + 1)
                for idx, char in enumerate(text)
                if not char.isspace()
            ]
        }


class TokenSiteTests(unittest.TestCase):
    def test_final_site_includes_a_merged_period_newline_token(self):
        text = "ObjectB.\n\n"
        tokenizer = OffsetTokenizer(text, [(0, 7), (7, 10)])
        self.assertEqual(last_non_whitespace_token_in_char_span(tokenizer, text, (0, 8)), 1)

    def test_resolves_matched_assumption_final(self):
        text = "First.\nSecond.\nThird.\n\n"
        tokenizer = OffsetTokenizer(
            text,
            [(0, 5), (5, 7), (7, 13), (13, 15), (15, 20), (20, 23)],
        )
        row = {
            "matched_idx": 2,
            "base_a3_span_start": 15,
            "base_a3_span_end": 21,
        }
        position = resolve_token_site(tokenizer, text, row, "base", "matched_assumption_final")
        self.assertEqual(position, 5)

    def test_rejects_unknown_site(self):
        with self.assertRaisesRegex(ValueError, "Unknown DAS token site"):
            resolve_token_site(CharacterTokenizer(), "x", {}, "base", "row")


class Tier1NegationSpanTests(unittest.TestCase):
    def test_all_six_forms_resolve_assumption_claim_and_answer_sites(self):
        event = Event("Jack", VERBS[0], "PlaceA")
        tokenizer = CharacterTokenizer()
        self.assertEqual(len(TIER1_FORM_KEYS), 6)
        for form in TIER1_FORM_KEYS:
            with self.subTest(form=form):
                sentence = render_polarity(event, -1, form)
                built = build_prompt_with_spans([sentence], sentence)
                row = {"matched_idx": 0}
                add_span_columns(row, "base", built.spans)
                offsets = tokenizer(built.prompt)["offset_mapping"]
                positions = {
                    site: offsets[resolve_token_site(tokenizer, built.prompt, row, "base", site)]
                    for site in ("matched_assumption_final", "claim_final", "answer_token")
                }
                for site, span in (("matched_assumption_final", "a1"), ("claim_final", "claim"), ("answer_token", "answer")):
                    self.assertTrue(built.spans[span][0] <= positions[site][0] < built.spans[span][1])
                self.assertEqual(built.prompt[slice(*positions["matched_assumption_final"])], ".")
                self.assertEqual(built.prompt[slice(*positions["claim_final"])], ".")
                self.assertEqual(built.prompt[slice(*positions["answer_token"])], ":")
