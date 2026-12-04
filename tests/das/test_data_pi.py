from __future__ import annotations

import unittest
from collections import Counter

from interference_suite.das.core import summarize_scored
from interference_suite.das.data import generate_das_pairs, high_level_label


class AssumptionPolarityDataTests(unittest.TestCase):
    def test_controls_are_balanced(self):
        n_base_events = 4
        rows = generate_das_pairs(n_base_events=n_base_events, seed=0, target="pi")
        expected_per_control = n_base_events * 3 * 2 * 2
        self.assertEqual(
            Counter(row["control_type"] for row in rows),
            Counter({
                "main": expected_per_control,
                "active_source_m0": expected_per_control,
                "probe_flip_both": expected_per_control,
                "probe_flip_pc": expected_per_control,
                "gate_m0": expected_per_control,
                "label_copy_trap": expected_per_control,
                "distractor": expected_per_control,
            }),
        )

    def test_causal_controls_follow_source_polarity_and_base_gate(self):
        rows = generate_das_pairs(n_base_events=4, seed=0, target="pi")
        causal_rows = [row for row in rows if row["control_type"] != "distractor"]
        self.assertEqual(
            {(row["m_base"], row["m_src"]) for row in causal_rows},
            {(1, 1), (1, 0), (0, 0), (0, 1)},
        )
        for row in causal_rows:
            self.assertEqual(
                row["target_label"],
                high_level_label(row["m_base"], row["p_i_src"], row["p_c_base"]),
            )

    def test_locality_rows_keep_base_output(self):
        rows = generate_das_pairs(n_base_events=2, seed=1, target="pi")
        locality_rows = [row for row in rows if row["pi_regime"] == "locality"]
        self.assertTrue(locality_rows)
        for row in locality_rows:
            self.assertEqual(row["control_type"], "distractor")
            self.assertEqual(row["target_label"], row["base_label"])

    def test_probes_separate_raw_pi_from_relation(self):
        rows = generate_das_pairs(n_base_events=3, seed=1, target="pi")
        probes = [row for row in rows if row["control_type"].startswith("probe_")]
        self.assertTrue(probes)
        for row in probes:
            rel_base = row["p_i_base"] * row["p_c_base"]
            rel_source = row["p_i_src"] * row["p_c_src"]
            if row["control_type"] == "probe_flip_both":
                self.assertNotEqual(row["p_i_base"], row["p_i_src"])
                self.assertEqual(rel_base, rel_source)
                self.assertNotEqual(row["target_label"], row["base_label"])
            else:
                self.assertEqual(row["p_i_base"], row["p_i_src"])
                self.assertNotEqual(rel_base, rel_source)
                self.assertEqual(row["target_label"], row["base_label"])

    def test_regime_macro_weights_active_inactive_and_locality_equally(self):
        controls = [
            ("main", "active", 1.0),
            ("active_source_m0", "active", 0.0),
            ("gate_m0", "inactive", 1.0),
            ("label_copy_trap", "inactive", 1.0),
            ("distractor", "locality", 0.0),
        ]
        rows = [
            {
                "control_type": control,
                "pi_regime": regime,
                "is_correct": correct,
                "pred_label": "T",
                "R": 0.0,
                "U_gap": 0.0,
                "global_top_in_TFU": 1.0,
            }
            for control, regime, correct in controls
        ]
        summary = summarize_scored(rows)
        self.assertAlmostEqual(summary["IIA"], 0.6)
        self.assertAlmostEqual(summary["by_pi_regime"]["active"]["IIA"], 0.5)
        self.assertAlmostEqual(summary["by_pi_regime"]["inactive"]["IIA"], 1.0)
        self.assertAlmostEqual(summary["by_pi_regime"]["locality"]["IIA"], 0.0)
        self.assertAlmostEqual(summary["pi_regime_macro_IIA"], 0.5)
