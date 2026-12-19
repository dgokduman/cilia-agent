"""All text the LLM ever sees. Deterministic (no timestamps, no paths, no randomness).

Ablation hygiene: ``llm_reflection`` and ``llm_no_reflection`` get IDENTICAL decision prompts except for
``REFLECTION_NOTE`` in the system prompt and the LESSONS section in the state message (tested in
tests/test_agent.py); the reflection variant additionally gets the REFLECTION messages after each trial.
The reflection's self-assessed ``hypothesis_supported`` is deliberately NOT shown in the HISTORY table
(it stays in TrialRecord for the analysis): it would be a second, reflection-only channel of experience.

Every value shown comes from code-written fields of TrialRecord (config enums, status enum, numbers, the
agent's own plan text and lessons), the cost model and the campaign's task description (checked to contain
no path-like text) - never paths, file names, error strings or trainer arguments.

The prompts describe how training works (facts about the fixed trainer) but deliberately contain no results
or hyperparameter recommendations from previous studies.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from ..core.space import SearchSpace
from ..core.types import BudgetSnapshot, TrialRecord
from .tools import CostRow, curve_diagnosis, llm_trial_id

TOOL_RESULT_PREFIX = "TOOL_RESULT"
REFLECTION_PREFIX = "REFLECTION"
FIXED_BATCH = 16  # keep in sync with configs/fixed_train_args.yaml (batch)

# The dataset/task sentence of the system prompt; campaign.yaml (llm.task_description) can replace it, e.g.
# for the public BBBC038v1 fallback. It must be one or two plain sentences without paths or file names.
DEFAULT_TASK_DESCRIPTION = (
    "You choose training runs (trials) for a YOLOv8 instance segmentation model (Ultralytics) on a small "
    "single-class microscopy dataset of thin cilia structures (colour video frames, 720x480 px)."
)
ROLE_PREFIX = "You are an experiment-planning agent."
GOAL = (
    "Your goal is to maximise the best validation mask mAP50-95 found within a fixed GPU-time budget. "
    "Only the single best trial counts; a trial that teaches you something is useful only if it helps you "
    "find a better trial later."
)
MAX_TASK_DESCRIPTION_CHARS = 600
# absolute or home paths, Windows drives/UNC, and file names with a data/weights extension
_PATH_LIKE = re.compile(
    r"(?<![\w./])/[A-Za-z_]|[A-Za-z]:\\|~/|\\\\|\.(?:ya?ml|json|jsonl|csv|txt|png|jpe?g|tiff?|bmp|pt|npy)\b",
    re.IGNORECASE,
)


def clean_task_description(text: str | None) -> str:
    """The task sentence(s) as shown to the LLM: whitespace collapsed, ends with a full stop.
    Refuses empty, over-long or path-like text (privacy: nothing path-like may reach the LLM)."""
    if text is None:
        return DEFAULT_TASK_DESCRIPTION
    clean = " ".join(str(text).split())
    if not clean:
        raise ValueError("task_description must not be empty")
    if len(clean) > MAX_TASK_DESCRIPTION_CHARS:
        raise ValueError(f"task_description is longer than {MAX_TASK_DESCRIPTION_CHARS} characters")
    if _PATH_LIKE.search(clean):
        raise ValueError("task_description must not contain paths or file names")
    return clean if clean[-1] in ".!?" else clean + "."


def role(task_description: str | None = None) -> str:
    return f"{ROLE_PREFIX} {clean_task_description(task_description)} {GOAL}"


ROLE = role()  # the default (cilia) role text

# Mirrors configs/augmentation_profiles.yaml (a test checks the key facts).
AUGMENTATION_TEXT = (
    "Augmentation profiles (colour hue/saturation jitter is off in all of them):\n"
    "- light: brightness jitter 0.2, translate 0.05, scale 0.2, horizontal flip, no mosaic.\n"
    "- default: Ultralytics default augmentation: brightness 0.4, translate 0.1, scale 0.5, horizontal flip, "
    "mosaic.\n"
    "- heavy: brightness 0.5, translate 0.2, scale 0.7, rotation up to 15 degrees, horizontal and vertical "
    "flips, mosaic, mixup 0.1, copy-paste 0.3."
)

FIXED_SETTINGS = (
    "Fixed settings (identical for every trial):\n"
    "- Training starts from the COCO-pretrained model; AdamW optimizer, batch size "
    f"{FIXED_BATCH}, no early stopping.\n"
    "- lr0 is the initial learning rate: it warms up during the first 3 epochs and then decays linearly "
    "towards 1% of lr0 at the end of the requested epochs.\n"
    "- Mosaic (if the profile uses it) is switched off for the last epochs//4 epochs.\n"
    "- The score of a trial is the validation mask mAP50-95 of its best checkpoint."
)

BUDGET_RULES = (
    "Budget rules:\n"
    "- Each trial is granted the whole remaining GPU budget. At the end of every epoch the trainer stops the "
    "trial early if one more epoch plus a reserve for the final validation (shown in COST ESTIMATES) would "
    "no longer fit. A stopped trial with at least one finished epoch is still scored, but is usually worse "
    "because its learning-rate schedule did not finish.\n"
    "- Failed trials (for example out of GPU memory) are still charged the GPU time they used.\n"
    "- A configuration that was already trained in this search is rejected.\n"
    "- The search ends when the remaining budget is below the minimum trial cost shown in BUDGET.\n"
    "- Your thinking time is free; only training uses the budget."
)

REFLECTION_NOTE = (
    "After each trial you are asked to reflect on it (a message starting with REFLECTION); you then reply "
    "with a JSON object with keys lesson and hypothesis_supported. Your most recent lessons are shown under "
    "LESSONS."
)


def _protocol(max_turns: int) -> str:
    return (
        "Protocol: reply with exactly one JSON object per turn with the keys reasoning, action, config, "
        "trial_id, hypothesis, expected_effect, expected_val_map. Set keys that do not apply to the chosen "
        "action to null. Keep reasoning to one or two short sentences.\n"
        "Actions:\n"
        "- check_config: config = a candidate configuration. Returns whether it is valid, whether it "
        "duplicates an earlier trial, its estimated GPU seconds for a full run, the end-of-run reserve and "
        "whether the full run fits the remaining budget (estimate + reserve <= remaining). Costs no GPU "
        "time. Always check your candidate before run_trial; you may check several.\n"
        '- get_trial_curve: trial_id = an earlier trial (for example "t00"). Returns its per-epoch '
        "validation curve and losses, e.g. to see whether it was still improving. Costs no GPU time. "
        "trial_id is used only by this action.\n"
        "- run_trial: config = the configuration to train now; hypothesis = one falsifiable sentence: which "
        "change should raise or lower the score compared with which earlier trial (name its id, e.g. t02; "
        "for the first trial, what it should establish) and why; expected_effect = the expected change "
        "compared with earlier trials; expected_val_map = your numeric prediction of its validation mask "
        "mAP50-95 (between 0 and 1). This spends GPU time and ends the decision.\n"
        "- stop: end the search. Use it only when no useful trial fits in the remaining budget; unused "
        "budget is wasted.\n"
        f"You have at most {max_turns} turns per decision. Tool results come back as messages starting with "
        f"{TOOL_RESULT_PREFIX}."
    )


def system_prompt(
    space: SearchSpace, *, reflection: bool, max_turns: int, task_description: str | None = None
) -> str:
    """``task_description`` = the dataset/task sentence (None -> DEFAULT_TASK_DESCRIPTION)."""
    parts = [
        role(task_description),
        "Search space (choose exactly one value per key):\n" + space.describe(),
        AUGMENTATION_TEXT,
        FIXED_SETTINGS,
        BUDGET_RULES,
        _protocol(max_turns),
    ]
    if reflection:
        parts.append(REFLECTION_NOTE)
    return "\n\n".join(parts)


# --- state --------------------------------------------------------------------------------------------------
def _f(x: float | None, nd: int = 4) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


# No "hypothesis supported" column: that label is written by the reflection call only (ablation hygiene).
HISTORY_HEADER = (
    "id | model | imgsz | epochs | lr0 | augmentation | status | epochs done | gpu s | val mAP50-95 | "
    "val mAP50 | expected mAP50-95"
)


def history_table(history: Sequence[TrialRecord]) -> str:
    if not history:
        return "(no trials yet)"
    rows = [HISTORY_HEADER]
    for r in history:
        c, res = r.config, r.result
        expected = r.plan.expected_val_map if r.plan else None
        rows.append(
            " | ".join(
                [
                    llm_trial_id(r),
                    c.model,
                    str(c.imgsz),
                    str(c.epochs),
                    f"{c.lr0:g}",
                    c.augmentation_profile,
                    res.status.value,
                    f"{res.epochs_completed}/{c.epochs}",
                    f"{r.budget.charged_gpu_seconds:.1f}",
                    _f(res.val_mask_map50_95),
                    _f(res.val_mask_map50),
                    _f(expected, 3),
                ]
            )
        )
    return "\n".join(rows)


def best_line(history: Sequence[TrialRecord]) -> str:
    scored = [r for r in history if r.scored]
    if not scored:
        return "Best so far: none."
    best = max(scored, key=lambda r: (r.result.val_mask_map50_95 or 0.0, -r.trial_index))
    return f"Best so far: {llm_trial_id(best)} with val mAP50-95 {_f(best.result.val_mask_map50_95)}."


def budget_section(budget: BudgetSnapshot) -> str:
    return (
        "BUDGET\n"
        f"- total {budget.total:.0f} GPU s, spent {budget.spent:.1f} s, remaining {budget.remaining:.1f} s\n"
        f"- the next trial is granted all {budget.remaining:.1f} remaining seconds; the search ends when "
        f"less than {budget.min_trial:.0f} s remain\n"
        f"- trials so far: {budget.n_trials}, rejected proposals: {budget.n_rejected}"
    )


BASIS_TEXT = {
    "this search": "measured in this search",
    "scaled": "prior scaled to this search",
    "pilot": "pilot measurement",
    "defaults": "rough default",
}


def cost_section(reserve: float, rows: Sequence[CostRow], remaining: float) -> str:
    """Estimated GPU seconds of a full run for every model x imgsz x epochs (same numbers as check_config)."""
    if not rows:
        return "COST ESTIMATES\n(none)"
    epochs = [e for e, _, _ in rows[0].estimates]
    lines = [
        "COST ESTIMATES (GPU s of a full run incl. start-up and final validation)",
        f"- a full run fits if estimate + {reserve:.1f} s end-of-run reserve <= {remaining:.1f} s remaining; "
        '"(too long)" = it would be stopped early',
        "model | imgsz | s per epoch | " + " | ".join(f"{e} epochs" for e in epochs) + " | basis",
    ]
    for r in rows:
        cells = [r.model, str(r.imgsz), f"{r.seconds_per_epoch:.1f}"]
        cells += [f"{est:.0f}" + ("" if fits else " (too long)") for _, est, fits in r.estimates]
        cells.append(BASIS_TEXT.get(r.basis, r.basis))
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def lessons_section(rendered_lessons: str) -> str:
    return "LESSONS (yours, most recent last)\n" + rendered_lessons


def _turns_text(turns_left: int) -> str:
    if turns_left <= 1:
        return "This is your last turn for this decision: reply with run_trial or stop."
    return f"You have {turns_left} turns left for this decision."


def state_message(
    history: Sequence[TrialRecord],
    budget: BudgetSnapshot,
    *,
    lessons: str | None,
    rejection_errors: Sequence[str],
    turns_left: int,
    costs: tuple[float, Sequence[CostRow]] | None = None,
    diagnostics: str | None = None,
) -> str:
    """First user message of a decision. ``lessons`` is None for the no-reflection variant; ``costs`` is
    ``tools.cost_overview(...)`` (the searcher always passes it; omitted -> no COST ESTIMATES section)."""
    parts = [f"DECISION for the next trial (t{len(history):02d})", budget_section(budget)]
    if costs is not None:
        parts.append(cost_section(costs[0], costs[1], budget.remaining))
    parts += [
        "HISTORY (val = validation mask; expected = your prediction before the trial)\n"
        + history_table(history)
        + "\n"
        + best_line(history),
    ]
    if diagnostics:
        parts.append(diagnostics)
    if lessons is not None:
        parts.append(lessons_section(lessons))
    if rejection_errors:
        parts.append(
            "Your previous proposal was rejected by the runner:\n"
            + "\n".join(f"- {e}" for e in rejection_errors)
        )
    parts.append(_turns_text(turns_left) + " Reply with one JSON object.")
    return "\n\n".join(parts)


def _diagnosis_line(d: dict[str, Any], tag: str) -> str:
    pr = ""
    if d["val_mask_precision_at_best"] is not None and d["val_mask_recall_at_best"] is not None:
        pr = f", mask P {_f(d['val_mask_precision_at_best'], 3)} R {_f(d['val_mask_recall_at_best'], 3)}"
    loss = d["val_seg_loss_first_last_min"]
    loss_text = f"; val seg loss {loss[0]} -> {loss[1]} (min {loss[2]})" if loss else ""
    return (
        f"- {d['trial_id']} ({tag}, {d['config']}, {d['status']}): {d['epochs_completed']}/"
        f"{d['epochs_requested']} epochs; best val mAP50-95 {_f(d['best_val_mask_map50_95'])} (mAP50 "
        f"{_f(d['val_mask_map50_at_best'])}{pr}) at epoch {d['best_epoch']}; gain over the last third of "
        f"the epochs {d['last_third_gain']:+.4f} -> still improving at the end: "
        f"{'yes' if d['still_improving'] else 'no'}{loss_text}"
    )


def diagnostics_section(history: Sequence[TrialRecord]) -> str | None:
    """Exploratory extension: numeric curve diagnosis of the latest and the best scored trial."""
    scored = [r for r in history if r.scored and r.result.curve]
    if not scored:
        return None
    latest = scored[-1]
    best = max(scored, key=lambda r: (r.result.val_mask_map50_95 or 0.0, -r.trial_index))
    entries = [(latest, "latest, best so far" if latest is best else "latest")]
    if best is not latest:
        entries.append((best, "best so far"))
    lines = [_diagnosis_line(d, tag) for r, tag in entries if (d := curve_diagnosis(r)) is not None]
    return (
        "DIAGNOSTICS (computed from the validation curves; get_trial_curve gives every epoch)\n"
        + "\n".join(lines)
    )


def curve_nudge_message(history: Sequence[TrialRecord], turns_left: int) -> str:
    """Exploratory extension: asked once per decision when run_trial comes before any get_trial_curve."""
    scored = [r for r in history if r.scored and r.result.curve]
    best = max(scored, key=lambda r: (r.result.val_mask_map50_95 or 0.0, -r.trial_index)) if scored else None
    hint = f' (for example "{llm_trial_id(best)}", the best so far)' if best is not None else ""
    return (
        "Before this run_trial, inspect at least one earlier learning curve with get_trial_curve"
        f"{hint}: was it still improving at its last epoch, did the validation loss rise? Then send run_trial "
        f"again (changed or unchanged). {_turns_text(turns_left)}"
    )


def tool_result_message(name: str, result: dict[str, Any], turns_left: int) -> str:
    return f"{TOOL_RESULT_PREFIX} {name}: {json.dumps(result)}\n{_turns_text(turns_left)}"


def repair_message(errors: Sequence[str], turns_left: int) -> str:
    listed = "\n".join(f"- {e}" for e in errors)
    return (
        f"ERROR: your reply was not accepted:\n{listed}\nReply with one corrected JSON object. "
        f"{_turns_text(turns_left)}"
    )


# --- reflection ---------------------------------------------------------------------------------------------
def curve_summary(record: TrialRecord) -> str:
    pts = [p for p in record.result.curve if p.val_mask_map50_95 is not None]
    if not pts:
        return "no validation curve (no finished epoch)"
    marks = sorted({pts[0].epoch, pts[len(pts) // 2].epoch, pts[-1].epoch})
    by_epoch = {p.epoch: p for p in pts}
    seq = ", ".join(f"epoch {e}: {_f(by_epoch[e].val_mask_map50_95)}" for e in marks)
    best = max(pts, key=lambda p: p.val_mask_map50_95 or 0.0)
    text = f"val mAP50-95 {seq}; best {_f(best.val_mask_map50_95)} at epoch {best.epoch}"
    losses = [p.val_seg_loss for p in pts if p.val_seg_loss is not None]
    if losses:
        text += f"; val seg loss {_f(losses[0], 3)} -> {_f(losses[-1], 3)} (min {_f(min(losses), 3)})"
    return text


SUPPORT_THRESHOLD = 0.005  # mAP50-95 difference below which a direction counts as noise
_TRIAL_ID = re.compile(r"\bt(\d{2,3})\b", re.IGNORECASE)
MAX_NAMED_TRIALS = 3


def named_trials(record: TrialRecord, history: Sequence[TrialRecord]) -> list[TrialRecord]:
    """Earlier trials of this search whose ids (t00, t01, ...) appear in the record's plan, in order."""
    if record.plan is None:
        return []
    earlier = {llm_trial_id(r): r for r in history if r.trial_index < record.trial_index}
    found: list[TrialRecord] = []
    for m in _TRIAL_ID.finditer(f"{record.plan.hypothesis} {record.plan.expected_effect}"):
        r = earlier.get(f"t{int(m.group(1)):02d}")
        if r is not None and all(r.trial_index != x.trial_index for x in found):
            found.append(r)
    return found[:MAX_NAMED_TRIALS]


def comparison_section(record: TrialRecord, history: Sequence[TrialRecord]) -> str:
    named = named_trials(record, history)
    if not named:
        return "Comparison: the plan names no earlier trial."
    me, score = llm_trial_id(record), record.result.val_mask_map50_95
    lines = [f"Comparison with the earlier trials named in the plan (difference = {me} minus that trial)"]
    for r in named:
        other = r.result.val_mask_map50_95
        diff = "none (a trial has no score)" if score is None or other is None else f"{score - other:+.4f}"
        lines.append(
            f"- {llm_trial_id(r)} ({r.config.short()}): {r.result.status.value}, val mAP50-95 {_f(other)}; "
            f"difference {diff}"
        )
    return "\n".join(lines)


def reflection_instructions(lesson_max_chars: int) -> str:
    t = f"{SUPPORT_THRESHOLD:g}"
    return (
        "Reply with a JSON object with two keys.\n"
        "- hypothesis_supported: judge only the DIRECTION of the effect your hypothesis stated, relative to "
        f"the earlier trial it names. yes = the score moved in the stated direction by more than {t} "
        f"mAP50-95; no = it moved the opposite way by more than {t}; unclear = the difference is at most {t} "
        "(noise), a trial has no score, or the hypothesis names no earlier trial or no direction. Whether "
        "the exact expected_val_map was reached does not matter.\n"
        f"- lesson: one reusable rule for choosing the next trials (at most {lesson_max_chars} characters). "
        "Prefer a rule supported by at least two trials and name them (e.g. t01, t03). Do not repeat a "
        "lesson from LESSONS, and do not contradict one unless this trial refutes it; then say so."
    )


def reflection_message(
    record: TrialRecord, history: Sequence[TrialRecord], *, lessons: str, lesson_max_chars: int
) -> str:
    """``history`` includes ``record`` as its last element."""
    res, plan = record.result, record.plan
    plan_text = (
        f"hypothesis: {plan.hypothesis}\nexpected effect: {plan.expected_effect}\n"
        f"expected val mAP50-95: {_f(plan.expected_val_map, 3)}"
        if plan
        else "no plan"
    )
    remaining = record.budget.remaining_after
    return "\n\n".join(
        [
            f"{REFLECTION_PREFIX} on trial {llm_trial_id(record)} ({record.config.short()})",
            "Plan\n" + plan_text,
            "Outcome\n"
            f"status {res.status.value}, {res.epochs_completed}/{record.config.epochs} epochs, "
            f"{record.budget.charged_gpu_seconds:.1f} GPU s, val mAP50-95 {_f(res.val_mask_map50_95)}, "
            f"val mAP50 {_f(res.val_mask_map50)}\n"
            f"curve: {curve_summary(record)}",
            comparison_section(record, history),
            f"Budget: {remaining:.1f} of {record.budget.total_gpu_seconds:.0f} GPU s remain.",
            "HISTORY\n" + history_table(history),
            lessons_section(lessons),
            reflection_instructions(lesson_max_chars),
        ]
    )
