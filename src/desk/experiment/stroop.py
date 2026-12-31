"""Deterministic Stroop schedule generator, WCAG contrast checker and synthetic dry-run."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime, timezone

CANVAS_HEX = {"dark": "#1f2428", "light": "#ffffff"}


def _u32(value: int) -> int:
    return value & 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return _u32(a * b)


def mulberry32(seed: int):
    """Cross-language deterministic PRNG matching desktop/src/experiment/runtime/prng.ts."""
    state = _u32(int(seed))

    def next_float() -> float:
        nonlocal state
        state = _u32(state + 0x6D2B79F5)
        t = _imul(state ^ (state >> 15), 1 | state)
        t = _u32(t + _imul(t ^ (t >> 7), 61 | t)) ^ t
        return _u32(t ^ (t >> 14)) / 4294967296.0

    return next_float


def _shuffle(items: list, rng) -> list:
    arr = list(items)
    for i in range(len(arr) - 1, 0, -1):
        j = int(math.floor(rng() * (i + 1)))
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def _conflicts(a: tuple[dict, dict], b: tuple[dict, dict]) -> bool:
    return a[0]["id"] == b[0]["id"] or a[1]["id"] == b[1]["id"]


def _repair_no_repeat(seq: list[tuple[dict, dict]]) -> list[tuple[dict, dict]]:
    arr = list(seq)
    n = len(arr)
    for _ in range(8):
        changed = False
        for i in range(1, n):
            if not _conflicts(arr[i - 1], arr[i]):
                continue
            swapped = False
            for j in list(range(i + 1, n)) + list(range(0, max(0, i - 1))):
                ai, aj = arr[i], arr[j]
                if _conflicts(arr[i - 1], aj):
                    continue
                if i + 1 < n and j != i + 1 and _conflicts(aj, arr[i + 1]):
                    continue
                if j > 0 and j - 1 != i and _conflicts(arr[j - 1], ai):
                    continue
                if j + 1 < n and j + 1 != i and _conflicts(ai, arr[j + 1]):
                    continue
                arr[i], arr[j] = aj, ai
                swapped = True
                changed = True
                break
            if not swapped:
                continue
        if not changed:
            break
    return arr


def _sample_balanced_pairs(pool: list[tuple[dict, dict]], count: int, rng) -> list[tuple[dict, dict]]:
    if count <= 0 or not pool:
        return []
    full, rem = divmod(count, len(pool))
    picked = list(pool) * full
    if rem:
        picked.extend(_shuffle(pool, rng)[:rem])
    return picked


def _finish_no_repeat(pairs, congruent_pool, incongruent_pool, rng):
    # A swap can get stuck, particularly for three colors. Try a fresh ordering
    # before replacing only conflicting pairs, preserving each trial's condition.
    for _ in range(6):
        if not any(_conflicts(a, b) for a, b in zip(pairs, pairs[1:])):
            return pairs
        pairs = _repair_no_repeat(_shuffle(pairs, rng))
    counts = Counter((w["id"], c["id"]) for w, c in pairs)
    for i in range(1, len(pairs)):
        if not _conflicts(pairs[i - 1], pairs[i]):
            continue
        w, c = pairs[i]
        counts[w["id"], c["id"]] -= 1
        pool = congruent_pool if w["id"] == c["id"] else incongruent_pool
        candidates = [pair for pair in pool if not _conflicts(pairs[i - 1], pair)]
        w, c = min(_shuffle(candidates, rng), key=lambda p: counts[p[0]["id"], p[1]["id"]])
        counts[w["id"], c["id"]] += 1
        pairs[i] = (w, c)
    return pairs


def _build_block(
    design: dict,
    count: int,
    block: int,
    practice: bool,
    rng,
    start_index: int,
) -> list[dict]:
    colors = design["colors"]
    congruent_pool = [(c, c) for c in colors]
    incongruent_pool = [(w, ink) for w in colors for ink in colors if w["id"] != ink["id"]]
    n_cong = int(math.floor(count * design["congruent_ratio"] + 0.5))
    n_cong = max(0, min(count, n_cong))
    if design.get("spec_version", 1) >= 2 and count >= 2:
        n_cong = max(1, min(count - 1, n_cong))
    n_incong = count - n_cong

    pairs = _sample_balanced_pairs(congruent_pool, n_cong, rng) + _sample_balanced_pairs(
        incongruent_pool, n_incong, rng
    )
    pairs = _shuffle(pairs, rng)
    if design.get("no_immediate_repeat", True) and len(colors) >= 3:
        pairs = _repair_no_repeat(pairs)
        if design.get("spec_version", 1) >= 2:
            pairs = _finish_no_repeat(pairs, congruent_pool, incongruent_pool, rng)

    iti_min, iti_max = design["iti_min_ms"], design["iti_max_ms"]
    span = iti_max - iti_min + 1
    trials = []
    for offset, (word, ink) in enumerate(pairs):
        iti_ms = iti_min if span <= 1 else iti_min + int(math.floor(rng() * span))
        is_cong = word["id"] == ink["id"]
        trial_id = f"P{offset + 1:03d}" if practice else f"B{block}_T{offset + 1:03d}"
        trials.append(
            {
                "trial_id": trial_id,
                "trial_index": start_index + offset,
                "block": block,
                "practice": practice,
                "stimulus_id": f"w_{word['id']}__c_{ink['id']}",
                "word_id": word["id"],
                "word_label": word["label"],
                "color_id": ink["id"],
                "color_label": ink["label"],
                "color_hex": ink["hex"],
                "condition": "一致" if is_cong else "不一致",
                "congruency": "congruent" if is_cong else "incongruent",
                "correct_response": ink["key"],
                "iti_ms": iti_ms,
            }
        )
    return trials


def generate_stroop_schedule(
    design: dict, seed: int, *, quick_pilot: bool = False
) -> list[dict]:
    """Generate the complete deterministic practice + formal trial schedule."""
    rng = mulberry32(seed)
    practice_n = min(4, design["practice_trials"]) if quick_pilot else design["practice_trials"]
    formal_n = min(8, design["formal_trials"]) if quick_pilot else design["formal_trials"]
    blocks = 1 if quick_pilot else design["blocks"]

    schedule: list[dict] = []
    if practice_n > 0:
        schedule.extend(_build_block(design, practice_n, 0, True, rng, len(schedule)))

    base, rem = divmod(formal_n, blocks)
    for b in range(1, blocks + 1):
        block_count = base + (1 if b <= rem else 0)
        schedule.extend(_build_block(design, block_count, b, False, rng, len(schedule)))
    return schedule


def _luminance(hex_color: str) -> float:
    raw = hex_color.lstrip("#")
    channels = [int(raw[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    linear = [
        c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels
    ]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    la, lb = _luminance(hex_a), _luminance(hex_b)
    bright, dark = max(la, lb), min(la, lb)
    return round((bright + 0.05) / (dark + 0.05), 2)


def check_stroop_design(design: dict, seed: int = 2026) -> dict:
    """Inspect trial balance, color contrast, repeat constraints and estimated duration."""
    schedule = generate_stroop_schedule(design, seed)
    practice = [t for t in schedule if t["practice"]]
    formal = [t for t in schedule if not t["practice"]]
    bg = CANVAS_HEX[design["canvas_theme"]]

    contrast_items = []
    warnings = []
    for c in design["colors"]:
        ratio = contrast_ratio(c["hex"], bg)
        low = ratio < 4.5
        contrast_items.append(
            {
                "id": c["id"],
                "label": c["label"],
                "hex": c["hex"],
                "key": c["key"].upper(),
                "contrast_ratio": ratio,
                "accessible": not low,
            }
        )
        if low:
            warnings.append(
                f"颜色「{c['label']}」（{c['hex']}）与当前画布对比度仅 {ratio}:1（建议 ≥ 4.5:1），请调整色值或切换深色画布。"
            )

    n_colors = len(design["colors"])
    n_cong_combos = n_colors
    n_incong_combos = n_colors * (n_colors - 1)
    if abs(design["congruent_ratio"] - 0.5) < 0.05 and n_colors >= 3:
        warnings.append(
            f"{n_colors} 色 Stroop 天然有 {n_cong_combos} 种一致组合与 {n_incong_combos} 种不一致组合；按 {design['congruent_ratio']:.0%} 一致比例生成时，按区组取整分配试次，重复采样一致组合。"
        )
    if design.get("no_immediate_repeat") and n_colors < 3:
        warnings.append("仅 2 种颜色时无法保证相邻试次字义与墨水色均不重复。")

    block_summary = []
    for b in range(1, design["blocks"] + 1):
        bt = [t for t in formal if t["block"] == b]
        c_n = sum(1 for t in bt if t["congruency"] == "congruent")
        i_n = len(bt) - c_n
        adj_repeats = sum(
            1
            for k in range(1, len(bt))
            if bt[k]["word_id"] == bt[k - 1]["word_id"]
            or bt[k]["color_id"] == bt[k - 1]["color_id"]
        )
        block_summary.append(
            {
                "block": b,
                "total": len(bt),
                "congruent": c_n,
                "incongruent": i_n,
                "adjacent_repeats": adj_repeats,
            }
        )

    avg_iti = (design["iti_min_ms"] + design["iti_max_ms"]) / 2.0
    avg_trial_ms = design["fixation_ms"] + min(850, design["timeout_ms"] * 0.45) + avg_iti
    estimated_minutes = round(
        (len(schedule) * avg_trial_ms + max(0, design["blocks"] - 1) * 15000 + 30000) / 60000.0,
        1,
    )

    return {
        "paradigm": "stroop",
        "total_trials": len(schedule),
        "practice_trials": len(practice),
        "formal_trials": len(formal),
        "blocks": block_summary,
        "condition_counts": dict(Counter(t["condition"] for t in formal)),
        "estimated_minutes": estimated_minutes,
        "contrast": contrast_items,
        "warnings": warnings,
        "sample_trials": formal[:12],
    }


def generate_synthetic_stroop_receipts(
    project_id: str,
    study_id: str,
    design: dict,
    *,
    n_participants: int = 12,
    seed: int = 2026,
) -> list[dict]:
    """Generate realistic synthetic psy-local-v2 receipts for pre-collection dry-run."""
    rng = mulberry32(seed)
    colors = design["colors"]
    keys = [c["key"] for c in colors]
    timeout_ms = design["timeout_ms"]
    receipts = []

    def gauss_approx() -> float:
        # Box-Muller using mulberry32 for deterministic normal draws
        u1 = max(1e-7, rng())
        u2 = rng()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    for idx in range(1, n_participants + 1):
        p_seed = int(math.floor(rng() * 2147483647)) + 1
        schedule = generate_stroop_schedule(design, p_seed)
        interrupted = n_participants >= 3 and idx == n_participants
        fast_noisy = n_participants >= 4 and idx == n_participants - 1
        has_blur = n_participants >= 2 and idx == 2

        limit = max(1, len(schedule) // 2) if interrupted else len(schedule)
        base_rt = 520.0 + gauss_approx() * 55.0
        effect_ms = 68.0 + gauss_approx() * 18.0
        trial_records = []
        total_elapsed = 0.0

        for t in schedule[:limit]:
            is_incong = t["congruency"] == "incongruent"
            if fast_noisy and rng() < 0.12:
                rt = round(120.0 + rng() * 60.0, 2)
                response = keys[int(math.floor(rng() * len(keys)))]
            elif rng() < 0.015:
                rt = float(timeout_ms)
                response = None
            else:
                mu = base_rt + (effect_ms if is_incong else 0.0)
                rt = round(max(210.0, min(timeout_ms - 20.0, mu + gauss_approx() * 70.0)), 2)
                err_prob = 0.09 if is_incong else 0.03
                if fast_noisy:
                    err_prob += 0.15
                if rng() < err_prob:
                    wrong = [k for k in keys if k != t["correct_response"]]
                    response = wrong[int(math.floor(rng() * len(wrong)))]
                else:
                    response = t["correct_response"]
            total_elapsed += design["fixation_ms"] + rt + t["iti_ms"]
            trial_records.append(
                {
                    "trial_id": t["trial_id"],
                    "trial_index": t["trial_index"],
                    "block": t["block"],
                    "practice": t["practice"],
                    "stimulus_id": t["stimulus_id"],
                    "response": response,
                    "rt_ms": rt,
                }
            )

        receipts.append(
            {
                "schema": "psy-local-v2",
                "engine": "jspsych_v8",
                "paradigm": "stroop",
                "project_id": project_id,
                "study_id": study_id,
                "design_id": design["id"],
                "design_version": design["version"],
                "participant_id": f"SYN_{idx:03d}",
                "receipt_id": f"syn_rcpt_{design['id'][:8]}_{idx:03d}",
                "record_revision": 1,
                "status": "interrupted" if interrupted else "completed",
                "seed": p_seed,
                "duration_ms": round(total_elapsed),
                "synthetic": True,
                "runtime_meta": {
                    "jspsych_version": "8.5.0",
                    "blur_count": 3 if has_blur else 0,
                    "visibility_hidden_count": 2 if has_blur else 0,
                    "estimated_fps": 60,
                },
                "started_at": datetime.now(timezone.utc).isoformat(),
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "trials": trial_records,
            }
        )
    return receipts
