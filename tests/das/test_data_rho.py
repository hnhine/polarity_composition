from __future__ import annotations

import unittest
from collections import Counter

from interference_suite.das.data import generate_das_pairs, high_level_label


class RelativePolarityDataTests(unittest.TestCase):
    def test_six_balanced_controls_at_claim_final(self):
        n_base_events = 4
        rows = generate_das_pairs(n_base_events=n_base_events, seed=0, target="rho")
        expected_per_control = n_base_events * 3 * 2 * 2
        self.assertEqual(
            Counter(row["control_type"] for row in rows),
            Counter({
                "flip_pi": expected_per_control,
                "flip_pc": expected_per_control,
                "hold_both": expected_per_control,
                "source_m0": expected_per_control,
                "gate_m0": expected_per_control,
                "label_copy_trap": expected_per_control,
            }),
        )
        self.assertEqual({row["target_var"] for row in rows}, {"rho"})
        self.assertEqual({row["base_site"] for row in rows}, {"claim_final"})
        self.assertEqual({row["source_site"] for row in rows}, {"claim_final"})

    def test_each_control_obeys_the_pre_gate_rho_rule(self):
        rows = generate_das_pairs(n_base_events=3, seed=1, target="rho")
        for row in rows:
            rho_base = int(row["p_i_base"]) * int(row["p_c_base"])
            rho_src = int(row["p_i_src"]) * int(row["p_c_src"])
            self.assertEqual(row["rho_base"], rho_base)
            self.assertEqual(row["rho_src"], rho_src)

            control = row["control_type"]
            if control in {"flip_pi", "flip_pc", "source_m0"}:
                self.assertEqual(rho_src, -rho_base)
                self.assertEqual(
                    row["target_label"],
                    high_level_label(row["m_base"], row["p_i_src"], row["p_c_src"]),
                )
            elif control == "hold_both":
                self.assertEqual(rho_src, rho_base)
                self.assertNotEqual(row["p_i_src"], row["p_i_base"])
                self.assertNotEqual(row["p_c_src"], row["p_c_base"])
                self.assertEqual(row["target_label"], row["base_label"])
            else:
                self.assertEqual(row["m_base"], 0)
                self.assertEqual(row["target_label"], "U")

    def test_off_diagonal_controls_separate_rho_from_source_label(self):
        rows = generate_das_pairs(n_base_events=2, seed=2, target="rho")
        source_m0 = [row for row in rows if row["control_type"] == "source_m0"]
        traps = [row for row in rows if row["control_type"] == "label_copy_trap"]
        self.assertTrue(source_m0)
        self.assertTrue(traps)

        for row in source_m0:
            self.assertEqual((row["m_base"], row["m_src"]), (1, 0))
            self.assertEqual(row["source_label"], "U")
            self.assertIn(row["target_label"], {"T", "F"})

        for row in traps:
            self.assertEqual((row["m_base"], row["m_src"]), (0, 1))
            self.assertIn(row["source_label"], {"T", "F"})
            self.assertEqual(row["target_label"], "U")
