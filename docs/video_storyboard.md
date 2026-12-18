# Video storyboard (at most 5:00)

Script for the project video of the DSAI 582 project (Tarık Ziya Aykut, Doğukan Gökduman). Both students
appear on camera and both narrate. The narration is written for about 130 words per minute and leaves about
25 s of slack. The results sentences in segment 7 stay `<fill in>` until the single test evaluation has run.
Never show preliminary or mock numbers as results.

**Hard rule: no patient images on screen, ever.** Live demos use the synthetic MockTrainer or the public
BBBC038v1 data. See the recording tips at the end.

## Overview

| # | Time | Speaker | On screen | Words |
|---|---|---|---|---|
| 1 | 0:00-0:19 | both (Doğukan leads) | title card + both on webcam | 42 |
| 2 | 0:19-0:52 | Tarık | README "Data and privacy", split counts | 70 |
| 3 | 0:52-1:26 | Doğukan | Fig. 1 (architecture) | 72 |
| 4 | 1:26-2:03 | Tarık | code: shared loop, ledger, soft stop, hard kill | 78 |
| 5 | 2:03-2:35 | Doğukan | code: action schema, repair, loopback client | 68 |
| 6 | 2:35-3:17 | Tarık (Doğukan types) | live `viva_demo.py` run | 68 + 10 s demo only |
| 7 | 3:17-4:03 | Doğukan | F1, F2, F3, decision trace | 67 + about 30 for the results |
| 8 | 4:03-4:28 | Tarık | threats to validity, git tags | 51 |
| 9 | 4:28-4:35 | both | README title, repository link | 13 |

Total: about 530 words of narration plus about 30 words of results in segment 7, ending near 4:35. The
remaining 25 s are a buffer. If the cut runs long, shorten segment 6 (speed up the demo) before cutting words.

---

## 1. Opening (0:00-0:19), both

- **On screen:** a title card: "cilia-agent: an LLM agent that plans segmentation training under a GPU
  budget | DSAI 582 | Tarık Ziya Aykut, Doğukan Gökduman". Both students side by side on webcam, with name
  captions.
- **Narration:**

  > **Tarık:** Hi, I'm Tarık Ziya Aykut.
  >
  > **Doğukan:** And I'm Doğukan Gökduman. Our project asks one question: if an LLM agent plans every
  > training run with an explicit hypothesis, does it find better segmentation models than random search or
  > TPE under the same GPU budget?

## 2. Task and data (0:19-0:52), Tarık

- **On screen:** `README.md`, section "Data and privacy" (Markdown preview, large font). Then
  `results/data_summary.json`, zoomed to the `splits` block only (frames, groups, instances per split).
  Alternatively, show a text card with the counts: "996 frames, 25 recordings; train 596 / 11, val 200 / 7,
  test 200 / 7". Show no other part of that file. Tarık on webcam, bottom right.
- **Narration:**

  > The task comes from an earlier study I worked on: segmenting cilia in microscopy video. There, the YOLO
  > models were tuned by hand. We reuse its annotations: 996 frames from 25 recordings. Neighbouring frames
  > are almost identical, so we split by recording, never by frame, and hold out seven whole recordings as
  > the test set. These are patient data, so you will not see a single frame in this video.

## 3. Design (0:52-1:26), Doğukan

- **On screen:** `paper/figures/fig1_architecture.pdf` in Preview, full screen. Zoom slowly from the whole
  figure to the "Shared search loop" box, then to the "LLM agent" box. Doğukan on webcam.
- **Narration:**

  > Figure 1 shows the design. Four methods compete: our agent with reflection, the same agent without
  > reflection as the ablation, random search, and Optuna TPE. All of them run through one shared loop, with
  > the same trainer, paired seeds and 2400 GPU-seconds per search. The agent is a local Qwen 3.5 9B model.
  > Before each trial it states a hypothesis and predicts the score. Afterwards, the reflection variant
  > writes a short lesson.

## 4. Fairness and budget in the code (1:26-2:03), Tarık

- **On screen:** VS Code (large font, line numbers on). About 7 s per view, with the named lines highlighted:
  1. `src/cilia_agent/core/runner.py` 79-125: validate 107, duplicate 108, grant 122, train 124, charge 125.
  2. `src/cilia_agent/core/budget.py` 50-56 (`can_start`, `grant`).
  3. `src/cilia_agent/trainers/_train_worker.py` 106-110 and 160-164 (soft stop).
  4. `src/cilia_agent/trainers/ultralytics_trainer.py` 319 and 344-346 (deadline, hard kill).
- **Narration:**

  > Fairness is built into the code. This loop, not the searcher, validates every proposal, rejects
  > duplicates, grants the budget, starts training and picks the winner. A trial may use the whole remaining
  > budget. After each epoch the worker checks whether one more epoch and the final validation still fit;
  > if not, it stops softly and the trial is still scored. A hung process is killed sixty seconds after its
  > grant. Failed trials are charged; LLM time is not.

## 5. The agent in the code (2:03-2:35), Doğukan

- **On screen:**
  1. `src/cilia_agent/agent/actions.py` 68-84 (`action_schema`).
  2. `src/cilia_agent/agent/llm_searcher.py` 149-158 (repair path).
  3. `src/cilia_agent/agent/llm_client.py` 96-101 (loopback only).
- **Narration:**

  > The agent acts with one JSON object per turn. The schema goes into Ollama's constrained decoding, so the
  > model can only choose grid values and four actions: check a configuration, read a curve, run a trial or
  > stop. Our code re-checks every reply and allows two repairs. The model sees only numbers and its own
  > text, never images or file names, and it runs on this machine only.

## 6. Live demo (2:35-3:17), Tarık narrates, Doğukan types

- **On screen:** Terminal, full screen, large font, a short prompt. Run:

  ```bash
  .venv/bin/python scripts/viva_demo.py
  ```

  This uses the real local LLM and the MockTrainer, takes about 1 minute and prints `[SYNTHETIC]`. Cut or
  speed up the LLM waits (2x-4x, with a visible "sped up" label), and show about 10 s of demo without
  narration. End on the final "selected ..." line and `ls campaigns/viva_<stamp>/llm_reflection/r0/`.
  Tarık on webcam.
- **Narration:**

  > Here is a live run of the real model on a synthetic trainer, so no patient data is involved and the
  > scores are fake by design. The agent first checks what a candidate costs, then runs it with a hypothesis
  > and a predicted score. Afterwards it compares the prediction with the result and writes a lesson for
  > its next decision. The real campaign uses exactly this code path.
- **Alternative (real training on public data):** run `.venv/bin/python scripts/viva_demo.py --real-train
  --data ~/datasets/bbbc038/yolo_v1/data.yaml --device mps` (time it beforehand, and add `--budget 300` if
  fewer than two trials fit). Replace the first sentence with: "Here is a tiny real training on the public
  BBBC038 nuclei images; the agent's task sentence still says cilia, because the demo always uses the
  campaign's sentence."

## 7. Results (3:17-4:03), Doğukan

- **On screen** (only after `evaluate_test.py` has run once and `make_figures.py` has written
  `results/main_v1/`):
  1. `results/main_v1/figures/f1_anytime.png`
  2. `results/main_v1/figures/f2_val_vs_test.png`
  3. `results/main_v1/figures/f3_calibration.png`
  4. `results/main_v1/tables/trace_llm_reflection_r<k>.md` (Markdown preview), where `<k>` is the
     `llm_reflection` repeat whose selected validation score is the median of the three (ties: the lower
     repeat). This is the rule fixed in PROTOCOL Section 0.2, item 5.

  Doğukan on webcam.
- **Narration** (fill in the brackets, one short sentence each):

  > These are the results of the pre-registered campaign, three repeats per method. F1 shows the best
  > validation score found so far against GPU time. `<fill in: which method leads, and whether the lead
  > appears early or grows>`. F2 compares validation and test scores of the selected models. `<fill in: test
  > means and the drop from validation>`. F3 shows how well the agent predicted its own scores. `<fill in:
  > MAE and Spearman>`. This decision trace comes from the reflection repeat with the median score, chosen
  > by a rule we fixed in advance.

## 8. Honest limits (4:03-4:28), Tarık

- **On screen:** `docs/PROTOCOL.md` Section 13 "Threats to validity" (scroll). Then a terminal with
  `git tag -n`, which shows `protocol-v1` and `selections-frozen` with their messages.
- **Narration:**

  > Please read these numbers carefully. With three repeats we report effect sizes and per-repeat
  > differences, not p-values. It is one dataset, one machine and one 9B model, and the agent sees more
  > information than TPE. The protocol was tagged before the first run, and the test set was used exactly
  > once.

## 9. Close (4:28-4:35), both

- **On screen:** the `README.md` title and authors, the repository link `<fill in>`, both students on webcam.
- **Narration:**

  > **Doğukan:** The code, protocol and paper are in our repository.
  >
  > **Tarık:** Thank you for watching.

---

## Recording tips (macOS)

**When to record.** Record only after the campaign, the references and the test evaluation have finished.
Running Ollama, a demo or any GPU work during the campaign would distort the charged GPU time, and the GPU
guard can stop a run with `GPUBusy`.

**Screen.**

- Press Cmd+Shift+5 and choose "Record Selected Portion" with a 1920x1080 frame. Under Options, pick the
  microphone and turn on "Show Mouse Clicks". QuickTime Player > File > New Screen Recording does the same.
- Record each segment as its own clip, so retakes are cheap.

**Faces (both students must appear).**

- QuickTime Player > File > New Movie Recording, then View > Float on Top, and place a small window in a
  corner of the recorded area. For segments 1 and 9, record both students together on camera.
- Alternatively, record the webcam separately and overlay it in iMovie (Picture in Picture).

**Audio.**

- Use a quiet room and a headset or external microphone, with the same microphone for both speakers.
- Read the narration from a second display that is not recorded.
- Aim for about 130 words per minute. Check each clip's length while recording, not only at the end.

**Clean desktop.**

- Turn on a Focus mode (Do Not Disturb) and quit Mail, Messages and chat apps.
- Close every Finder window, and use a clean browser window without bookmarks or history suggestions.
- Terminal: enlarge the font (Cmd +), set a short prompt for that shell only (`PROMPT='$ '`), and run
  `clear` before each take.
- VS Code: zoom in (Cmd +), use Zen mode, and close the sidebar and the "recent files" list.
- In the recording shell, unset the data variables: `unset CILIA_DATA_YAML CILIA_TEST_YAML`.

**Never on screen.**

- The cilia data folder or any cilia frame, overlay or prediction image.
- The earlier study's report (it contains images).
- `campaigns/main_v1/**/worker.log` and the trial folders (they contain absolute paths).
- The console of `evaluate_test.py` (it prints the dataset folder and possibly file names).
- Shell history that contains data paths, or `echo $CILIA_DATA_YAML`.
- Any part of `results/data_summary.json` other than the `splits` counts.

**Live demos.**

- Use only the MockTrainer (`viva_demo.py`, `--fake-llm`) or public data (`--real-train` with BBBC038v1 or
  `coco8-seg.yaml`).
- Keep `[SYNTHETIC]` visible and say it out loud. Ultralytics output goes to `worker.log`, not to the
  screen.
- Check before recording that Ollama is running (`ollama ps` shows no loaded model).

**Editing.**

- Use iMovie: trim the waits, speed up the LLM latency with a visible label, and add segment titles as
  captions.
- Check the final length (QuickTime > Window > Show Movie Inspector); it must be at most 5:00.
- Export at 1080p.
- Before uploading, watch the whole video once only to look for paths, user names, notifications or any
  data on screen.

**Before recording, fill in:**

- the results sentences of segment 7;
- the median repeat `<k>` of the trace;
- the repository link;
- the division of work if it is mentioned (from `CONTRIBUTIONS.md`).
