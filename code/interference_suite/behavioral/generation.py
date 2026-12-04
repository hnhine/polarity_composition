"""Prompt generation for the Section 4 behavioral experiments."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from interference_suite.common.base import (
    PERSONS,
    VERBS,
    Event,
    Polarity,
    VerbSpec,
    all_events,
    build_prompt,
    compact_polarity,
    event_metadata,
    format_assumptions,
    polarity_symbol,
    sentence,
)


def generate_screening(n_base_events: int, seed: int) -> dict[str, list[dict[str, Any]]]:
    """Generate the three Section 4 prompt sets over the same sampled events.

    Polarity composition and assumption selection share one RNG stream after
    event sampling; the matching gate uses a fresh stream with the same seed.
    """

    rng = random.Random(seed)
    events = sample_base_events(n_base_events, rng)
    gate_rng = random.Random(seed)
    blocks: dict[str, list[dict[str, Any]]] = {
        "polarity_composition": [],
        "matching_gate": [],
        "selective_retrieval": [],
    }
    for index, event in enumerate(events):
        base_id = f"base_{index:04d}"
        blocks["polarity_composition"].extend(generate_exp1(base_id, event))
        blocks["selective_retrieval"].extend(generate_exp3(base_id, event, rng))
    for index, event in enumerate(events):
        blocks["matching_gate"].extend(generate_exp2_counterbalanced(f"base_{index:04d}", event, rng=gate_rng))
    return blocks


def sample_base_events(
    n_base_events: int,
    rng: random.Random,
    verbs: Sequence[VerbSpec] = VERBS,
) -> list[Event]:
    candidates = all_events(verbs=verbs)
    if n_base_events > len(candidates):
        raise ValueError(f"Requested {n_base_events} base events, but only {len(candidates)} are available")
    rng.shuffle(candidates)
    return candidates[:n_base_events]


def generate_exp1(base_id: str, event: Event) -> list[dict[str, Any]]:
    rows = []
    conditions: list[tuple[str, Polarity, Polarity, str, int]] = [
        ("A+ C+", "positive", "positive", "T", 1),
        ("A- C+", "negative", "positive", "F", -1),
        ("A+ C-", "positive", "negative", "F", -1),
        ("A- C-", "negative", "negative", "T", 1),
    ]

    for condition, assumption_polarity, claim_polarity, expected_label, expected_sign in conditions:
        assumption = sentence(event, assumption_polarity)
        row = make_sample(
            sample_id=f"exp1_{base_id}_{compact_polarity(assumption_polarity)}_{compact_polarity(claim_polarity)}",
            base_id=base_id,
            experiment="exp1_phase_flip",
            condition=condition,
            assumptions=[assumption],
            sources=[event],
            source_polarities=[assumption_polarity],
            claim_event=event,
            claim_polarity=claim_polarity,
            expected_label=expected_label,
            expected_R_sign=expected_sign,
            extra={
                "phase_relation": "same" if assumption_polarity == claim_polarity else "opposite",
                "phase_cos": 1 if assumption_polarity == claim_polarity else -1,
            },
        )
        rows.append(row)
    return rows


def generate_exp2_counterbalanced(base_id: str, claim_event: Event, rng: random.Random) -> list[dict[str, Any]]:
    source_by_overlap = exp2_counterbalanced_sources(claim_event, rng)
    phase_combos: list[tuple[Polarity, Polarity, str]] = [
        ("positive", "positive", "A+ C+"),
        ("negative", "positive", "A- C+"),
        ("positive", "negative", "A+ C-"),
        ("negative", "negative", "A- C-"),
    ]

    rows = []
    for overlap_type in ("SVO", "SV", "VO", "S-only", "none"):
        source_event = source_by_overlap[overlap_type]
        for source_polarity, claim_polarity, phase_combo in phase_combos:
            same_phase = source_polarity == claim_polarity
            if overlap_type == "SVO":
                expected_label = "T" if same_phase else "F"
                expected_sign = 1 if same_phase else -1
            else:
                expected_label = "U"
                expected_sign = 0
            rows.append(
                make_sample(
                    sample_id=(
                        f"exp2_counterbalanced_{base_id}_{overlap_slug(overlap_type)}_"
                        f"{polarity_short(source_polarity)}_{polarity_short(claim_polarity)}"
                    ),
                    base_id=base_id,
                    experiment="exp2_counterbalanced_overlap",
                    condition=f"{overlap_type}_{phase_combo.replace(' ', '')}",
                    assumptions=[sentence(source_event, source_polarity)],
                    sources=[source_event],
                    source_polarities=[source_polarity],
                    claim_event=claim_event,
                    claim_polarity=claim_polarity,
                    expected_label=expected_label,
                    expected_R_sign=expected_sign,
                    extra={
                        "supplement_section": "exp2_counterbalanced_overlap",
                        "phase_combo": phase_combo,
                        "phase_relation": "same" if same_phase else "opposite",
                        "phase_cos": 1 if same_phase else -1,
                    },
                )
            )
    return rows


def exp2_counterbalanced_sources(claim_event: Event, rng: random.Random) -> dict[str, Event]:
    s_only_verb = choose_other_verb(claim_event.verb, rng, same_arg_type=True)
    none_verb = choose_other_verb(claim_event.verb, rng, same_arg_type=True)
    return {
        "SVO": claim_event,
        "SV": Event(claim_event.subject, claim_event.verb, choose_other(claim_event.verb.candidates, claim_event.obj, rng)),
        "VO": Event(choose_other_person(claim_event.subject, rng), claim_event.verb, claim_event.obj),
        "S-only": Event(claim_event.subject, s_only_verb, choose_other(s_only_verb.candidates, claim_event.obj, rng)),
        "none": Event(
            choose_other_person(claim_event.subject, rng),
            none_verb,
            choose_other(none_verb.candidates, claim_event.obj, rng),
        ),
    }


def generate_exp3(base_id: str, claim_event: Event, rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    for match_idx in (1, 2, 3):
        # Keep event identities fixed across the full 2 x 3 minimal-pair cell:
        # target polarity (+/-) x distractor configuration (anchor/flip d1/flip d2).
        # The anchor distractor polarities are randomized reproducibly by ``rng``.
        distractors = clean_distractors(claim_event, rng, count=2)
        anchor_distractor_polarities: tuple[Polarity, Polarity] = (
            rng.choice(("positive", "negative")),
            rng.choice(("positive", "negative")),
        )
        distractor_positions = [idx for idx in (1, 2, 3) if idx != match_idx]
        configurations: list[tuple[str, int | None, tuple[Polarity, Polarity]]] = [
            ("anchor", None, anchor_distractor_polarities),
        ]
        for distractor_offset, source_position in enumerate(distractor_positions):
            flipped = list(anchor_distractor_polarities)
            flipped[distractor_offset] = flip_exp3_polarity(flipped[distractor_offset])
            configurations.append((f"flip_d{source_position}", source_position, tuple(flipped)))

        for config, flipped_distractor_idx, distractor_polarities in configurations:
            distractor_pattern = "".join(polarity_symbol(p) for p in distractor_polarities)
            for match_polarity in ("positive", "negative"):
                target_pair_id = f"exp3_{base_id}_idx{match_idx}_{config}"
                distractor_cell_id = f"exp3_{base_id}_idx{match_idx}_{compact_polarity(match_polarity)}"
                rows.append(
                    make_exp3_row(
                        base_id=base_id,
                        claim_event=claim_event,
                        match_idx=match_idx,
                        match_polarity=match_polarity,
                        distractors=distractors,
                        distractor_polarities=distractor_polarities,
                        sample_suffix=(
                            f"idx{match_idx}_{compact_polarity(match_polarity)}_{config}"
                        ),
                        extra={
                            "exp3_design": "minimal_pairs_v2",
                            "exp3_distractor_config": config,
                            "exp3_distractor_pattern": distractor_pattern,
                            "exp3_flipped_distractor_idx": (
                                "" if flipped_distractor_idx is None else flipped_distractor_idx
                            ),
                            "exp3_target_pair_id": target_pair_id,
                            "exp3_distractor_cell_id": distractor_cell_id,
                        },
                    )
                )

    return rows


def make_exp3_row(
    base_id: str,
    claim_event: Event,
    match_idx: int,
    match_polarity: Polarity,
    distractors: Sequence[Event],
    distractor_polarities: Sequence[Polarity],
    sample_suffix: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    expected_label = "T" if match_polarity == "positive" else "F"
    expected_sign = 1 if match_polarity == "positive" else -1

    sources: list[Event] = []
    polarities: list[Polarity] = []
    distractor_iter = iter(zip(distractors, distractor_polarities))
    for idx in (1, 2, 3):
        if idx == match_idx:
            sources.append(claim_event)
            polarities.append(match_polarity)
        else:
            distractor_event, distractor_polarity = next(distractor_iter)
            sources.append(distractor_event)
            polarities.append(distractor_polarity)

    assumptions = [sentence(source, polarity) for source, polarity in zip(sources, polarities)]
    return make_sample(
        sample_id=f"exp3_{base_id}_{sample_suffix}",
        base_id=base_id,
        experiment="exp3_clean_selection",
        condition=f"match_idx_{match_idx}_{match_polarity}",
        assumptions=assumptions,
        sources=sources,
        source_polarities=polarities,
        claim_event=claim_event,
        claim_polarity="positive",
        expected_label=expected_label,
        expected_R_sign=expected_sign,
        primary_source_index=match_idx - 1,
        extra={
            "match_idx": match_idx,
            "match_polarity": match_polarity,
            "sanity_type": "",
            "phase_cos": 1 if match_polarity == "positive" else -1,
            **(extra or {}),
        },
    )


def flip_exp3_polarity(polarity: Polarity) -> Polarity:
    return "negative" if polarity == "positive" else "positive"


def make_sample(
    sample_id: str,
    base_id: str,
    experiment: str,
    condition: str,
    assumptions: Sequence[str],
    sources: Sequence[Event],
    source_polarities: Sequence[Polarity],
    claim_event: Event,
    claim_polarity: Polarity,
    expected_label: str,
    expected_R_sign: int,
    primary_source_index: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    claim = sentence(claim_event, claim_polarity)
    row: dict[str, Any] = {
        "sample_id": sample_id,
        "base_event_id": base_id,
        "experiment": experiment,
        "condition": condition,
        "assumption": format_assumptions(assumptions),
        "claim": claim,
        "prompt": build_prompt(assumptions, claim),
        "expected_label": expected_label,
        "expected_R_sign": expected_R_sign,
        "claim_polarity": claim_polarity,
        "claim_axis_sign": 1,
        "n_assumptions": len(assumptions),
        "logit_T": None,
        "logit_F": None,
        "logit_U": None,
        "R": None,
        "R_claim": None,
        "R_axis": None,
        "U_gap": None,
        "pred_label": None,
        "is_correct": None,
    }
    row.update(event_metadata(claim_event, "claim"))

    if sources:
        primary = sources[primary_source_index]
        primary_polarity = source_polarities[primary_source_index]
        row.update(event_metadata(primary, "source"))
        row["source_polarity"] = primary_polarity
        row.update(overlap_metadata(primary, claim_event))

    for idx, (source, polarity) in enumerate(zip(sources, source_polarities), start=1):
        row.update(source_metadata(source, polarity, claim_event, idx))

    if extra:
        row.update(extra)
    return row


def source_metadata(source: Event, polarity: Polarity, claim_event: Event, idx: int) -> dict[str, Any]:
    overlap = overlap_metadata(source, claim_event)
    return {
        f"source{idx}_subject": source.subject,
        f"source{idx}_verb": source.verb.base,
        f"source{idx}_verb_base": source.verb.base,
        f"source{idx}_verb_past": source.verb.past,
        f"source{idx}_object": source.obj,
        f"source{idx}_arg_type": source.verb.arg_type,
        f"source{idx}_polarity": polarity,
        f"source{idx}_overlap_type": overlap["overlap_type"],
        f"source{idx}_overlap_count": overlap["overlap_count"],
    }


def overlap_metadata(source: Event, claim: Event) -> dict[str, Any]:
    same_subject = int(source.subject == claim.subject)
    same_verb = int(source.verb.base == claim.verb.base)
    same_object = int(source.obj == claim.obj)
    overlap_count = same_subject + same_verb + same_object

    if (same_subject, same_verb, same_object) == (1, 1, 1):
        overlap_type = "SVO"
    elif (same_subject, same_verb, same_object) == (1, 1, 0):
        overlap_type = "SV"
    elif (same_subject, same_verb, same_object) == (0, 1, 1):
        overlap_type = "VO"
    elif (same_subject, same_verb, same_object) == (1, 0, 0):
        overlap_type = "S-only"
    elif overlap_count == 0:
        overlap_type = "none"
    elif (same_subject, same_verb, same_object) == (1, 0, 1):
        overlap_type = "SO"
    elif (same_subject, same_verb, same_object) == (0, 1, 0):
        overlap_type = "V-only"
    elif (same_subject, same_verb, same_object) == (0, 0, 1):
        overlap_type = "O-only"
    else:
        overlap_type = "partial"

    return {
        "overlap_type": overlap_type,
        "overlap_count": overlap_count,
        "same_subject": same_subject,
        "same_verb": same_verb,
        "same_object": same_object,
    }


def clean_distractors(
    claim_event: Event,
    rng: random.Random,
    count: int,
    excluded_keys: frozenset[str] | set[str] = frozenset(),
) -> list[Event]:
    candidates = [
        event
        for event in all_events()
        if event.subject != claim_event.subject
        and event.verb.base != claim_event.verb.base
        and event.obj != claim_event.obj
        and event.key not in excluded_keys
    ]
    rng.shuffle(candidates)
    unique: list[Event] = []
    seen: set[str] = set()
    for event in candidates:
        if event.key in seen:
            continue
        unique.append(event)
        seen.add(event.key)
        if len(unique) == count:
            return unique
    raise ValueError(f"Could not find {count} clean distractors for {claim_event.key}")


def choose_other(items: Sequence[str], current: str, rng: random.Random) -> str:
    choices = [item for item in items if item != current]
    if not choices:
        raise ValueError(f"No alternative found for {current}")
    return rng.choice(choices)


def choose_other_person(current: str, rng: random.Random) -> str:
    return choose_other(PERSONS, current, rng)


def choose_other_verb(current: VerbSpec, rng: random.Random, same_arg_type: bool) -> VerbSpec:
    choices = [verb for verb in VERBS if verb.base != current.base]
    if same_arg_type:
        choices = [verb for verb in choices if verb.arg_type == current.arg_type]
    if not choices:
        raise ValueError(f"No alternative verb found for {current.base}")
    return rng.choice(choices)


def overlap_slug(value: str) -> str:
    return value.lower().replace("-", "_")


def polarity_short(polarity: Polarity) -> str:
    return "pos" if polarity == "positive" else "neg"
