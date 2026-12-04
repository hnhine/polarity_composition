from __future__ import annotations

import random
import unittest
from collections import Counter

from interference_suite.das.core import (
    resolved_train_control_types,
    sample_training_batch,
    validate_control_proportions,
)
from interference_suite.das.data import generate_das_pairs
from interference_suite.das.run_relay_map import (
    cell_record,
    parse_control_proportions,
    resolve_control_proportions,
    resolve_training_steps,
)

RHO_CONTROLS = ("flip_pi", "flip_pc", "hold_both", "source_m0", "gate_m0", "label_copy_trap")


class StratifiedSamplingTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"control_type": control, "row": index}
            for control in ("main", "distractor", "gate_m0", "label_copy_trap")
            for index in range(20)
        ]

    def test_exact_half_main_batch(self):
        proportions = validate_control_proportions(
            self.rows,
            {
                "main": 0.5,
                "distractor": 1 / 6,
                "gate_m0": 1 / 6,
                "label_copy_trap": 1 / 6,
            },
        )
        batch = sample_training_batch(
            self.rows,
            30,
            random.Random(0),
            control_proportions=proportions,
        )
        self.assertEqual(Counter(row["control_type"] for row in batch), {
            "main": 15,
            "distractor": 5,
            "gate_m0": 5,
            "label_copy_trap": 5,
        })

    def test_cli_parser_and_normalization(self):
        parsed = parse_control_proportions(["main=3", "gate_m0=1"])
        normalized = validate_control_proportions(self.rows, parsed)
        self.assertEqual(normalized, {"main": 0.75, "gate_m0": 0.25})

    def test_final_pi_mix(self):
        self.assertEqual(resolve_control_proportions(
            target_var="pi", train_control_types=["auto"], values=None,
        ), {
            "main": 0.30,
            "active_source_m0": 0.30,
            "probe_flip_both": 0.10,
            "probe_flip_pc": 0.10,
            "gate_m0": 0.05,
            "label_copy_trap": 0.05,
            "distractor": 0.10,
        })

    def test_final_mix_can_be_overridden(self):
        self.assertEqual(resolve_control_proportions(
            target_var="pi", train_control_types=["all"], values=["main=3", "gate_m0=1"],
        ), {"main": 3.0, "gate_m0": 1.0})
        self.assertIsNone(resolve_control_proportions(
            target_var="pi", train_control_types=["main"], values=None,
        ))

    def test_missing_control_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent from the training pool"):
            validate_control_proportions(self.rows, {"not_a_control": 1.0})

    def test_epoch_equivalent_resolves_after_train_filtering(self):
        rows = [
            {"target_var": "pi", "split": "train", "control_type": control}
            for control in ("main", "distractor", "gate_m0", "label_copy_trap")
            for _ in range(15)
        ]
        self.assertEqual(
            resolve_training_steps(
                rows=rows,
                target_var="pi",
                train_control_types=["all"],
                include_relaxed=False,
                batch_size=16,
                steps=None,
                epochs=1,
            ),
            4,
        )

    def test_steps_default_is_preserved(self):
        self.assertEqual(
            resolve_training_steps(
                rows=[],
                target_var="pi",
                train_control_types=["all"],
                include_relaxed=False,
                batch_size=16,
                steps=None,
                epochs=None,
            ),
            500,
        )


class RelativePolarityTrainingTests(unittest.TestCase):
    def test_default_mix_uses_all_six_controls_at_20_20_20_20_10_10(self):
        self.assertEqual(resolved_train_control_types("rho", ["auto"]), list(RHO_CONTROLS))
        proportions = resolve_control_proportions(
            target_var="rho", train_control_types=["auto"], values=None,
        )
        self.assertEqual(tuple(proportions), RHO_CONTROLS)
        rows = generate_das_pairs(n_base_events=2, seed=3, target="rho")
        normalized = validate_control_proportions(rows, proportions)
        self.assertEqual(normalized, {
            "flip_pi": 0.2,
            "flip_pc": 0.2,
            "hold_both": 0.2,
            "source_m0": 0.2,
            "gate_m0": 0.1,
            "label_copy_trap": 0.1,
        })

    def test_relay_record_separates_confirmatory_and_full_audit_minima(self):
        by_control = {name: {"IIA": 0.9, "n": 10} for name in RHO_CONTROLS}
        by_control["source_m0"]["IIA"] = 0.4
        record = cell_record(12, "claim_final", {"test": {"by_control": by_control}})
        self.assertAlmostEqual(record["rho_confirmatory_IIA"], 0.9)
        self.assertAlmostEqual(record["rho_identification_min_IIA"], 0.9)
        self.assertAlmostEqual(record["rho_full_audit_min_IIA"], 0.4)
