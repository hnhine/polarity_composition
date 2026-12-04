from __future__ import annotations

import unittest

from interference_suite.das.run_ablation import (
    build_donor_indices,
    resolve_condition_column,
    resolve_condition_hold_columns,
    resolve_donor_event_policy,
    resolve_donor_pool,
)


class DonorTests(unittest.TestCase):
    def synthetic_m_rows(self):
        rows = []
        for event in ("e0", "e1", "e2"):
            for control, m in (("match_to_nomatch", "1"), ("nomatch_to_match", "0"), ("label_copy_trap", "0")):
                rows.append({
                    "sample_id": f"{event}_{control}",
                    "base_event_id": event,
                    "control_type": control,
                    "m_base": m,
                    "p_i_base": "1",
                    "p_c_base": "-1",
                    "mismatch_type": "object",
                    "matched_idx": "0",
                })
        return rows

    def test_auto_m_configuration(self):
        self.assertEqual(resolve_condition_hold_columns("m", "auto"), [
            "p_i_base", "p_c_base", "mismatch_type", "matched_idx"
        ])
        self.assertEqual(resolve_donor_pool("m", "auto"), "m_main")
        self.assertEqual(resolve_donor_event_policy("m", "auto"), "require")

    def test_auto_rho_configuration(self):
        self.assertEqual(resolve_condition_column("rho", "auto"), "rho_base")
        self.assertEqual(resolve_condition_hold_columns("rho", "auto"), ["m_base"])

    def test_m_cross_control_donor_holds_and_excludes_trap(self):
        rows = self.synthetic_m_rows()
        indices = build_donor_indices(
            rows,
            "m_base",
            0,
            condition_hold=["p_i_base", "p_c_base", "mismatch_type", "matched_idx"],
            donor_pool="m_main",
            donor_event_policy="require",
        )
        for index, donor_index in enumerate(indices["opposite"]):
            donor = rows[donor_index]
            row = rows[index]
            self.assertNotEqual(donor["m_base"], row["m_base"])
            self.assertIn(donor["control_type"], ("match_to_nomatch", "nomatch_to_match"))
            self.assertNotEqual(donor["base_event_id"], row["base_event_id"])
            for column in ("p_i_base", "p_c_base", "mismatch_type", "matched_idx"):
                self.assertEqual(donor[column], row[column])
