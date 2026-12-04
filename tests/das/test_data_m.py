from __future__ import annotations

import unittest
from collections import Counter

from interference_suite.das.data import M_VERBS, allowed_mismatch_verbs, generate_das_pairs


class EventMatchingDataTests(unittest.TestCase):
    def test_same_match_label_copy_trap(self):
        n_base_events = 4
        rows = generate_das_pairs(n_base_events=n_base_events, seed=0, target="m")
        traps = [row for row in rows if row["control_type"] == "label_copy_trap_same_m1"]
        self.assertEqual(len(traps), n_base_events * 3 * 2 * 2)
        for row in traps:
            self.assertEqual((row["m_base"], row["m_src"]), (1, 1))
            self.assertEqual(row["p_i_src"], -row["p_i_base"])
            self.assertEqual(row["p_c_src"], row["p_c_base"])
            self.assertNotEqual(row["source_label"], row["base_label"])
            self.assertEqual(row["target_label"], row["base_label"])
            self.assertEqual(row["m_label_copy_trap_type"], "same_m1")

    def test_validation_and_test_are_balanced_across_controls(self):
        rows = generate_das_pairs(n_base_events=10, seed=0, target="m")
        controls = {
            "nomatch_to_match",
            "match_to_nomatch",
            "label_copy_trap",
            "label_copy_trap_same_m1",
        }
        for split in ("val", "test"):
            counts = Counter(row["control_type"] for row in rows if row["split"] == split)
            self.assertEqual(set(counts), controls)
            self.assertEqual(len(set(counts.values())), 1)

    def test_verb_mismatches_cross_semantic_groups(self):
        physical = {"visit", "reach", "explore", "enter"}
        discourse = {"like", "mention", "recommend", "describe"}
        original_objects = {"open", "create", "clean", "collect", "close"}
        control_objects = {"inspect", "paint", "move"}
        group_pairs = (
            (physical, discourse),
            (original_objects, control_objects),
        )
        for claim_verb in M_VERBS:
            candidates = allowed_mismatch_verbs(claim_verb)
            self.assertTrue(candidates)
            left, right = next(pair for pair in group_pairs if claim_verb.base in pair[0] | pair[1])
            for mismatch_verb in candidates:
                self.assertEqual(claim_verb.arg_type, mismatch_verb.arg_type)
                self.assertTrue(
                    (claim_verb.base in left and mismatch_verb.base in right)
                    or (claim_verb.base in right and mismatch_verb.base in left)
                )

        verb_by_base = {verb.base: verb for verb in M_VERBS}
        rows = generate_das_pairs(n_base_events=20, seed=0, target="m")
        verb_rows = [
            row for row in rows
            if row["control_type"] == "match_to_nomatch" and row["mismatch_type"] == "verb"
        ]
        self.assertTrue(verb_rows)
        for row in verb_rows:
            slot = int(row["matched_idx"]) + 1
            allowed = {verb.base for verb in allowed_mismatch_verbs(verb_by_base[row["claim_verb_base"]])}
            self.assertIn(row[f"source_source{slot}_verb_base"], allowed)
