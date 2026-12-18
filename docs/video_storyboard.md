# Video storyboard (at most 5:00)

Script for the project video of the DSAI 582 project (Tarık Ziya Aykut, Doğukan Gökduman). Both students
appear on camera and both narrate. The narration is timed for 110 words per minute, a realistic pace for
non-native speakers, plus 1 s between segments and 10 s of demo without narration. At that pace it ends near
4:39; at 120 words per minute it ends near 4:18. The results sentences of segment 7 are filled in from the
committed results (tag `results-v1`); the two sentences of segment 9 are still `<fill in>`. Never show
preliminary or mock numbers as results.

**Hard rule: no patient images anywhere in the video.** No cilia frame, overlay, prediction, thumbnail or
page of the earlier study's report. Live demos use only the synthetic MockTrainer or the public BBBC038v1
data. Of the results, show only figures and tables that are in the submitted paper. See the recording tips
at the end.

## Overview

| # | Time (110 wpm) | Speaker | On screen | Words |
|---|---|---|---|---|
| 1 | 0:00-0:20 | both (Doğukan leads) | title card + both on webcam | 38 |
| 2 | 0:21-0:53 | Tarık | README "Data and privacy", text card with the split counts | 58 |
| 3 | 0:54-1:26 | Doğukan | Fig. 1 (architecture) | 59 |
| 4 | 1:27-1:59 | Tarık | code: shared loop, ledger, soft stop, hard kill | 58 |
| 5 | 2:00-2:27 | Doğukan | code: action schema, repair, loopback client | 51 |
| 6 | 2:28-3:03 | Tarık (Doğukan types) | live `viva_demo.py` run | 45 + 10 s demo only |
| 7 | 3:04-3:54 | Doğukan | one real decision, then the main-results table, Fig. 2, Fig. 3 | 92 |
| 8 | 3:55-4:18 | Tarık | threats to validity, git tags | 42 |
| 9 | 4:19-4:39 | both | README title, repository link | 13 + at most 24 to fill in |

Total: 456 written words plus at most 24 words to fill in (segment 9), so at most 480 words of narration
(the previous version had about 556). A number counts as one written word; read aloud ("point two two"), the
numbers of segment 7 add about 9 words, about 5 s. At 110 words per minute this ends near 4:39, at 120 near
4:18. If the cut runs long, shorten segment 6 (speed up the demo) before cutting words. Time one full
read-aloud before recording; it should take 4:40 or less, including the demo.

---

## 1. Opening (0:00-0:20), both

- **On screen:** a title card: "cilia-agent: an LLM agent that plans segmentation training under a GPU
  budget | DSAI 582 | Tarık Ziya Aykut, Doğukan Gökduman". Both students side by side on webcam, with name
  captions.
- **Narration:**

  > **Tarık:** Hi, I'm Tarık Ziya Aykut.
  >
  > **Doğukan:** And I'm Doğukan Gökduman. We ask: if an LLM agent plans every training run with a
  > hypothesis, does it find better segmentation models than random search or TPE on the same GPU budget?

## 2. Task and data (0:21-0:53), Tarık

- **On screen:** `README.md`, section "Data and privacy" (Markdown preview, large font). Then a text card
  with the counts only: "996 frames, 25 recordings; train 596 / 11, val 200 / 7, test 200 / 7". Do not open
  `results/data_summary.json` on screen. Tarık on webcam, bottom right.
- **Narration:**

  > The task comes from an earlier study I worked on: segmenting cilia in microscopy video, with YOLO
  > models tuned by hand. We reuse its annotations: 996 frames from 25 recordings. Neighbouring frames are
  > almost identical, so we split by recording and hold out seven recordings for testing. These are patient
  > data, so no frame appears in this video.

## 3. Design (0:54-1:26), Doğukan

- **On screen:** `paper/figures/fig1_architecture.pdf` in Preview, full screen. Zoom slowly from the whole
  figure to the "Shared search loop" box, then to the "LLM agent" box. Doğukan on webcam.
- **Narration:**

  > Figure 1 shows the design. Four methods compete: our agent with and without reflection, random search
  > and Optuna TPE. All share one loop, one trainer, paired seeds and 2400 GPU-seconds per search. The
  > agent is a local Qwen 3.5 9B model. Before each trial it states a hypothesis and predicts the score;
  > the reflection variant then writes a lesson.

## 4. Fairness and budget in the code (1:27-1:59), Tarık

- **On screen:** VS Code (large font, line numbers on). About 7 s per view, with the named lines highlighted:
  1. `src/cilia_agent/core/runner.py` 79-125: validate 107, duplicate 108, grant 122, train 124, charge 125.
  2. `src/cilia_agent/core/budget.py` 50-56 (`can_start`, `grant`).
  3. `src/cilia_agent/trainers/_train_worker.py` 106-110 and 160-164 (soft stop).
  4. `src/cilia_agent/trainers/ultralytics_trainer.py` 319 and 344-346 (deadline, hard kill).
- **Narration:**

  > This loop, not the searcher, validates each proposal, rejects duplicates, grants budget and picks the
  > winner. A trial may use the whole remainder; after each epoch the worker stops early if another epoch
  > and the final validation would not fit. A hung trial is killed sixty seconds past its grant. Failed
  > trials are charged; LLM time is not.

## 5. The agent in the code (2:00-2:27), Doğukan

- **On screen:**
  1. `src/cilia_agent/agent/actions.py` 68-84 (`action_schema`).
  2. `src/cilia_agent/agent/llm_searcher.py` 149-158 (repair path).
  3. `src/cilia_agent/agent/llm_client.py` 96-101 (loopback only).
- **Narration:**

  > The agent replies with one JSON object per turn. Constrained decoding allows only grid values and four
  > actions: check a configuration, read a curve, train, or stop. Our code re-checks each reply and allows
  > two repairs. The model runs locally and sees only numbers and text, never images or file names.

## 6. Live demo (2:28-3:03), Tarık narrates, Doğukan types

- **On screen:** Terminal, full screen, large font, a short prompt. Run:

  ```bash
  .venv/bin/python scripts/viva_demo.py
  ```

  This uses the real local LLM and the MockTrainer, takes about 1 minute and prints `[SYNTHETIC]`. Cut or
  speed up the LLM waits (2x-4x, with a visible "sped up" label), and show about 10 s of demo without
  narration. End on the final "selected ..." line and `ls campaigns/viva_<stamp>/llm_reflection/r0/`.
  Tarık on webcam.
- **Narration:**

  > A live run of the real model on a synthetic trainer: no patient data, and fake scores by design. It
  > prints each model call: the chosen action, the hypothesis and predicted score, then the result and the
  > lesson. The campaign uses exactly this code path.
- **Alternative (real training on public data):** run `.venv/bin/python scripts/viva_demo.py --real-train
  --data ~/datasets/bbbc038/yolo_v1/data.yaml --device mps` (time it beforehand, and add `--budget 300` if
  fewer than two trials fit). Replace the first sentence with: "A tiny real training on the public BBBC038
  nuclei images; the agent's task sentence still says cilia." Do not use any other dataset on screen.

## 7. One real decision, and what we learned (3:04-3:54), Doğukan

- **On screen** (only after `evaluate_test.py` has run once and `make_figures.py` has written
  `results/main_v1/`):
  1. **Decision card** (about 20 s): a text card, prepared beforehand in an editor that is not recorded,
     with one decision of the campaign copied verbatim and abridged:
     (a) the agent's `check_config` call (reasoning and configuration);
     (b) the `TOOL_RESULT` it got back (`valid`, `estimated_gpu_seconds`, `fits_remaining_budget`);
     (c) the `run_trial` reply with its hypothesis and `expected_val_map`;
     (d) the achieved validation mask mAP50-95 and the lesson written afterwards.
     Source: `llm_transcript.jsonl` of that search (decision entries; a tool result is the `last_message`
     of the next entry) and the trace table `results/main_v1/tables/trace_llm_reflection_r<k>.md`.
     **Which decision (fixed before looking):** repeat `<k>` is the `llm_reflection` repeat whose selected
     validation score is the median of the three (ties: the lower repeat), the rule of PROTOCOL Section
     0.2, item 5. Take the first decision of repeat `<k>` that calls `check_config` and ends in `run_trial`
     of a scored trial. If repeat `<k>` has none, take the first such decision in r0, r1, r2 (in this order)
     and name the repeat on the card. If no repeat has one, show the first `run_trial` decision of repeat
     `<k>` with its lesson, write "no check before training" on the card, and use the alternative third sentence
     below. If the paper's decision-trace table (`tab:trace`) shows a decision excerpt, use the same one.
     **Applied to the committed results:** the selected validation scores of `llm_reflection` are r0 .327,
     r1 .349 and r2 .351 (`runs.csv`), so `<k>` = 1. The first decision of repeat 1 that calls
     `check_config` and ends in `run_trial` of a scored trial is the one that proposed t01 (predicted .420,
     achieved .341, `trace_llm_reflection_r1.md`). It is also the first row of the paper's `tab:trace`
     (rows t01-t03 of repeat 1), so the card and the paper agree, and the narration below stands as
     written.
  2. The paper's main-results table (`tab:main`, Table II in the current draft), zoomed to the test
     mean ± std column.
  3. `results/main_v1/figures/f1_anytime.png` (paper Fig. 2).
  4. `results/main_v1/figures/f2_val_vs_test.png` (paper Fig. 3).

  `f3_calibration` is not in the paper and is not shown. If `f5_explored_configs` is added to the paper
  later, it may replace item 4; otherwise it is not shown either. Check the figure numbers in the final PDF
  and change the spoken "Figure 2" and "Figure 3" if they moved. Doğukan on webcam.
- **Narration** (92 words: 41 for the decision, 51 for the results):

  > The campaign ran this same loop. Here is one real decision, from the reflection repeat with the median
  > score, a rule fixed in advance. The agent checks the cost, trains with a hypothesis and a prediction,
  > and then writes this lesson.
  >
  > These are the pre-registered results. What we learned: TPE selected the best models, 0.22 on test,
  > ahead of both agents in every repeat. The others, references included, reached 0.19 to 0.20.
  > Reflection's validation lead in Figure 2 did not carry over. Figure 3: every model drops 0.11 to 0.16
  > on test.

  Where each spoken number comes from (test mask mAP50-95 of the selected model, primary test set):
  - "0.22": TPE, mean .218 (r0 .209, r1 .212, r2 .233; `summary_paper.csv`, `test_results.jsonl`).
  - "ahead of both agents in every repeat": LLM+R - TPE -.032 / -.003 / -.039 and LLM-R - TPE -.016 /
    -.030 / -.031, both consistent by the pre-registered rule (`paired_summary.csv`).
  - "0.19 to 0.20": LLM+R .193, LLM-R .192, Random .192, Ref. defaults .199, Ref. manual .192
    (`summary_paper.csv`).
  - "Reflection's validation lead": LLM+R has the highest mean selected validation score, .342 (TPE .339,
    Random .328, LLM-R .318), and is ahead of LLM-R in 3 of 3 repeats on validation (+.024 on average).
    On test, LLM+R - LLM-R is -.016 / +.027 / -.007 (inconclusive) and LLM+R is behind TPE in every
    repeat (`runs.csv`, `paired_summary.csv`).
  - "0.11 to 0.16": the drop from the selected validation score to the test score, .108 to .157 over all
    18 runs (`test_results.jsonl`).

  If asked about the near-copies in two test recordings: on the 120 frames of the other five test
  recordings, a sensitivity analysis declared before the test evaluation, TPE still has the highest mean
  (.186; the others .156-.175; `results/sensitivity_clean_test/main_v1/`).

  If the decision comes from another repeat, say "from reflection repeat `<j>`" instead of "from the
  reflection repeat with the median score". If no decision with a check exists, the third sentence is: "The
  agent trains without checking first, with a hypothesis and a prediction, and then writes this lesson."
  State the result plainly even if Random search or TPE lead; this is what we learned, not a failure to
  explain away.

## 8. Honest limits (3:55-4:18), Tarık

- **On screen:** `docs/PROTOCOL.md` Section 13 "Threats to validity" (scroll). Then a terminal with
  `git tag -n`, which shows `protocol-v1`, `selections-frozen` and `results-v1` with their messages.
- **Narration:**

  > With three repeats we report per-repeat differences, not p-values. It is one dataset, one machine and
  > one 9B model, and the agent sees more information than TPE. The protocol was tagged before the first
  > run, and the test set was used once.

## 9. Close: who did what (4:19-4:39), both

- **On screen:** the `README.md` title and authors, the repository link `<fill in>`, both students on webcam.
- **Narration** (about 20 s; each student says in one sentence what they actually did):

  > **Doğukan:** `<fill in, at most 12 words: one sentence on what you yourself did>`.
  >
  > **Tarık:** `<fill in, at most 12 words: one sentence on what you yourself did>`.
  >
  > **Doğukan:** The code, protocol and paper are in our repository.
  >
  > **Tarık:** Thank you for watching.

  Each sentence names work a viewer can check in `CONTRIBUTIONS.md`, the git history or the paper. Write both
  sentences together, from the final `CONTRIBUTIONS.md`.

---

## Recording tips (macOS)

**When to record.** Record only after the campaign, the references and the test evaluation have finished.
Running Ollama, a demo or any GPU work during the campaign would distort the charged GPU time, and the GPU
guard can stop a run with `GPUBusy`. Both students must be present for segments 1 and 9, so book one
Saturday afternoon slot together.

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
- Aim for 110-120 words per minute. Check each clip's length against the overview table while recording,
  not only at the end.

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
- Anything under `campaigns/main_v1/`: `worker.log`, the trial folders (they contain absolute paths) and the
  raw `llm_transcript.jsonl` (copy the excerpt to the decision card instead).
- The console of `evaluate_test.py` (it prints the dataset folder and possibly file names).
- Shell history that contains data paths, or `echo $CILIA_DATA_YAML`.
- `results/data_summary.json` (use the text card of segment 2).

**Live demos.**

- Use only the MockTrainer (`viva_demo.py`, `--fake-llm`) or the public BBBC038v1 data (`--real-train`).
- Keep `[SYNTHETIC]` visible and say it out loud. Ultralytics output goes to `worker.log`, not to the
  screen.
- Check before recording that Ollama is running (`ollama ps` shows no loaded model).

**Editing.**

- Use iMovie: trim the waits, speed up the LLM latency with a visible label, and add segment titles as
  captions.
- Check the final length (QuickTime > Window > Show Movie Inspector); it must be at most 5:00.
- Export at 1080p, with a neutral file name (project and course only).
- Before uploading, watch the whole video once only to look for paths, user names, notifications or any
  data on screen.

**Upload and link test.**

- [ ] Upload to YouTube as **Unlisted** (not Private, not Public), or to Google Drive with General access
  set to **Anyone with the link** (Viewer). Title and description: project title and course only.
- [ ] On YouTube, wait until HD processing has finished before testing.
- [ ] Open the link in a private browser window while signed out. It must play to the end without a
  sign-in or access request. A university Drive may block outside access; this test shows it.
- [ ] Put the link in `README.md` (only after the campaign and test evaluation are committed) and in the
  Moodle submission. Click it once from the README on GitHub and once from Moodle.
- [ ] Do not delete or replace the upload before grading ends; a new upload gets a new link.

**Before recording, fill in:**

- the decision card of segment 7 (repeat 1, the decision that proposed t01; copy it verbatim and abridged);
- the results sentences of segment 7 are already filled in; only check them against the final paper;
- the two "what I did" sentences of segment 9 (from the final `CONTRIBUTIONS.md`);
- the repository link.
