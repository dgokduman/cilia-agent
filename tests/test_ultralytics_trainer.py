from __future__ import annotations

import _thread
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from cilia_agent.core.store import write_json
from cilia_agent.core.types import TrainResult, TrialConfig, TrialStatus
from cilia_agent.trainers import _train_worker as worker
from cilia_agent.trainers.metrics import (
    epoch_metrics,
    final_scores,
    finite_or_none,
    loss_value,
    seg_metrics_summary,
)
from cilia_agent.trainers.ultralytics_trainer import (
    FIXED_ONLY_KEYS,
    UltralyticsTrainer,
    build_train_kwargs,
    check_warmup_bias_lr,
    close_mosaic_epochs,
    effective_args,
    kill_process_tree,
    load_fixed_args,
    new_process_group_kwargs,
    public_args,
    read_curve,
    read_worker_info,
    read_worker_result,
    ultralytics_settings,
    wait_for_exit,
)
from cilia_agent.trainers.validate import VALIDATION_KEYS, validation_kwargs

ROOT = Path(__file__).resolve().parents[1]
FIXED = ROOT / "configs" / "fixed_train_args.yaml"
AUG = ROOT / "configs" / "augmentation_profiles.yaml"
REFS = ROOT / "configs" / "references.yaml"
CFG = TrialConfig(model="yolov8n-seg", imgsz=512, epochs=20, lr0=0.001, augmentation_profile="heavy")
HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None


def make_trainer(**kw) -> UltralyticsTrainer:
    return UltralyticsTrainer(
        "coco8-seg.yaml", device="cpu", fixed_args_path=FIXED, aug_profiles_path=AUG, **kw
    )


# ---------------------------------------------------------------- kwargs
def test_train_kwargs_merge_fixed_profile_trial_values(tmp_path: Path) -> None:
    tr = make_trainer(weights_cache_dir=tmp_path / "w")
    kw = tr.train_kwargs(CFG, 1003, tmp_path / "trial")
    fixed = yaml.safe_load(FIXED.read_text())
    heavy = yaml.safe_load(AUG.read_text())["heavy"]
    for k, v in {**fixed, **heavy}.items():
        assert kw[k] == v, k
    assert kw["optimizer"] == "AdamW" and kw["patience"] == 0 and kw["plots"] is False
    assert (kw["imgsz"], kw["epochs"], kw["lr0"], kw["seed"]) == (512, 20, 0.001, 1003)
    assert kw["close_mosaic"] == 5 and kw["device"] == "cpu" and kw["split"] == "val"
    assert kw["model"] == str(tmp_path / "w" / "yolov8n-seg.pt")  # absolute -> downloaded into the cache
    assert kw["project"] == str(tmp_path / "trial") and kw["name"] == "train" and kw["exist_ok"] is True
    assert "time" not in kw  # time= re-plans the LR schedule


def test_close_mosaic_rule() -> None:
    assert [close_mosaic_epochs(e) for e in (1, 3, 4, 10, 20, 30, 50)] == [1, 1, 1, 2, 5, 7, 12]


def test_overrides_win_but_cannot_touch_protected_keys(tmp_path: Path) -> None:
    tr = make_trainer()
    kw = tr.train_kwargs(CFG, 0, tmp_path, {"optimizer": "auto", "batch": 8})
    assert kw["optimizer"] == "auto" and kw["batch"] == 8
    for bad in ({"lr0": 0.01}, {"time": 0.1}, {"data": "x.yaml"}, {"split": "test"}, {"epochs": 1}):
        with pytest.raises(ValueError, match="may not set"):
            tr.train_kwargs(CFG, 0, tmp_path, bad)
    with pytest.raises(ValueError, match="may not set"):
        build_train_kwargs(
            CFG, seed=0, data="d", device="cpu", weights=Path("w.pt"), trial_dir=tmp_path,
            fixed_args={"time": 1.0}, aug_profiles={"heavy": {}},
        )  # fmt: skip
    with pytest.raises(ValueError, match="unknown augmentation_profile"):
        tr.train_kwargs(CFG.model_copy(update={"augmentation_profile": "extreme"}), 0, tmp_path)


def test_fixed_args_pin_the_verified_ultralytics_fixes() -> None:
    fixed = load_fixed_args(FIXED)
    assert fixed["optimizer"] == "AdamW" and fixed["warmup_bias_lr"] == 0.0  # mask head survives the warm-up
    assert fixed["overlap_mask"] is False  # MPS in-training validation ~82 s -> ~2.6 s per epoch
    assert fixed["max_det"] >= 400  # BBBC038v1: up to 375 nuclei per image (Ultralytics default 300)
    assert fixed["batch"] == 16 and fixed["workers"] == 4 and fixed["cache"] == "disk"


def test_explicit_optimizer_requires_zero_warmup_bias_lr(tmp_path: Path) -> None:
    check_warmup_bias_lr({"optimizer": "AdamW", "warmup_bias_lr": 0.0})
    check_warmup_bias_lr({"optimizer": "auto", "warmup_bias_lr": 0.1})  # auto resets it to 0 by itself
    check_warmup_bias_lr({})  # Ultralytics default optimizer is auto
    for bad in (
        {"optimizer": "AdamW"},
        {"optimizer": "SGD", "warmup_bias_lr": 0.05},
    ):  # missing -> default 0.1
        with pytest.raises(ValueError, match="warmup_bias_lr"):
            check_warmup_bias_lr(bad)
    fixed = load_fixed_args(FIXED)
    common = dict(seed=0, data="d", device="cpu", weights=Path("w.pt"), trial_dir=tmp_path)
    profiles = {"heavy": {}}
    with pytest.raises(ValueError, match="warmup_bias_lr"):
        build_train_kwargs(CFG, **common, fixed_args={**fixed, "warmup_bias_lr": 0.1}, aug_profiles=profiles)
    with pytest.raises(ValueError, match="warmup_bias_lr"):  # an override can not re-introduce it either
        build_train_kwargs(
            CFG, **common, fixed_args=fixed, aug_profiles=profiles, overrides={"optimizer": "SGD", "warmup_bias_lr": 0.1}
        )  # fmt: skip
    kw = build_train_kwargs(
        CFG, **common, fixed_args=fixed, aug_profiles=profiles, overrides={"optimizer": "auto"}
    )
    assert kw["optimizer"] == "auto"
    bad_file = tmp_path / "fixed.yaml"
    bad_file.write_text(yaml.safe_dump({k: v for k, v in fixed.items() if k != "warmup_bias_lr"}))
    with pytest.raises(ValueError, match="warmup_bias_lr"):  # refused at start-up, not at the first trial
        UltralyticsTrainer("coco8-seg.yaml", device="cpu", fixed_args_path=bad_file, aug_profiles_path=AUG)


def test_references_get_the_same_fixed_settings(tmp_path: Path) -> None:
    refs = yaml.safe_load(REFS.read_text())
    tr = make_trainer()
    searched = tr.train_kwargs(CFG, 0, tmp_path)
    for name in ("ref_defaults", "ref_manual"):
        ref = refs[name]
        cfg = TrialConfig(**ref["config"])
        kw = tr.train_kwargs(cfg, 0, tmp_path, ref["overrides"])
        for key in (
            "overlap_mask",
            "max_det",
            "cache",
            "batch",
            "workers",
            "warmup_bias_lr",
            "amp",
            "patience",
        ):
            assert kw[key] == searched[key], (name, key)
        assert tr.validation_kwargs(cfg, tmp_path)["max_det"] == searched["max_det"]
    assert refs["ref_defaults"]["overrides"] == {"optimizer": "auto"}
    for key in FIXED_ONLY_KEYS:  # neither an override nor a profile may change them
        with pytest.raises(ValueError, match="may not set"):
            tr.train_kwargs(CFG, 0, tmp_path, {key: 1})
        with pytest.raises(ValueError, match="may not set"):
            build_train_kwargs(
                CFG, seed=0, data="d", device="cpu", weights=Path("w.pt"), trial_dir=tmp_path,
                fixed_args=load_fixed_args(FIXED), aug_profiles={"heavy": {key: 1}},
            )  # fmt: skip


def test_load_fixed_args_requires_batch_and_max_det(tmp_path: Path) -> None:
    fixed = load_fixed_args(FIXED)
    for key in ("batch", "max_det"):
        for value in (None, 0, 8.0, True, "16"):
            f = tmp_path / f"{key}.yaml"
            body = {k: v for k, v in fixed.items() if k != key}
            if value is not None:
                body[key] = value
            f.write_text(yaml.safe_dump(body))
            with pytest.raises(ValueError, match=key):
                load_fixed_args(f)
    (tmp_path / "list.yaml").write_text("- 1\n")
    with pytest.raises(ValueError, match="mapping"):
        load_fixed_args(tmp_path / "list.yaml")


def test_revalidation_uses_fixed_batch_and_max_det_like_the_test(tmp_path: Path) -> None:
    fixed = load_fixed_args(FIXED)
    tr = make_trainer()
    v = tr.validation_kwargs(CFG, tmp_path)
    assert v == {
        "data_yaml": "coco8-seg.yaml",
        "split": "val",
        "imgsz": CFG.imgsz,
        "device": "cpu",
        "batch": fixed["batch"],
        "max_det": fixed["max_det"],
        "save_dir": str(tmp_path),
    }
    assert tr.train_kwargs(CFG, 0, tmp_path, {"batch": 8})["batch"] == 8  # training may differ ...
    assert tr.validation_kwargs(CFG, tmp_path)["batch"] == fixed["batch"]  # ... validation never does
    # what YOLO(weights).val receives: identical for val and test except the split
    val = validation_kwargs("d.yaml", split="val", imgsz=640, device="mps", batch=16, max_det=1000)
    test = validation_kwargs("d.yaml", split="test", imgsz=640, device="mps", batch=16, max_det=1000)
    assert {k: v for k, v in val.items() if k not in ("split", "name")} == {
        k: v for k, v in test.items() if k not in ("split", "name")
    }
    assert val["overlap_mask"] is False and val["quantize"] is None and val["max_det"] == 1000
    assert val["plots"] is False and val["save_json"] is False and val["save_txt"] is False
    assert Path(val["project"]).is_absolute() and not Path(val["project"]).is_relative_to(ROOT)
    with pytest.raises(ValueError, match="split"):
        validation_kwargs("d.yaml", split="train", imgsz=640, device="mps", batch=16, max_det=1000)
    assert set(VALIDATION_KEYS) == {
        "mask_map50_95", "mask_map50", "mask_precision", "mask_recall", "box_map50_95", "n_images"
    }  # fmt: skip


def test_public_args_has_no_absolute_paths(tmp_path: Path) -> None:
    kw = make_trainer(weights_cache_dir=tmp_path / "w").train_kwargs(
        CFG, 0, tmp_path / "trials" / "tpe-r0-t00"
    )
    pub = public_args(kw)
    assert (
        pub["model"] == "yolov8n-seg.pt"
        and pub["project"] == "tpe-r0-t00"
        and pub["data"] == "coco8-seg.yaml"
    )
    assert str(tmp_path) not in json.dumps(pub)


def test_data_yaml_with_test_split_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "data.yaml"
    bad.write_text("path: /x\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {0: cilia}\n")
    with pytest.raises(ValueError, match="test"):
        UltralyticsTrainer(bad, device="cpu", fixed_args_path=FIXED, aug_profiles_path=AUG)
    ok = tmp_path / "ok.yaml"
    ok.write_text("path: /x\ntrain: images/train\nval: images/val\nnames: {0: cilia}\n")
    assert UltralyticsTrainer(ok, device="cpu", fixed_args_path=FIXED, aug_profiles_path=AUG).data == str(
        ok.resolve()
    )


def test_ultralytics_settings_keep_everything_outside_the_repo() -> None:
    tr = make_trainer()  # default cache dir (~/.cache/cilia-agent unless CILIA_CACHE_DIR is set)
    s = ultralytics_settings(tr.cache_dir, tr.weights_dir)
    assert s["sync"] is False and s["api_key"] == "" and not any(s[k] for k in ("wandb", "mlflow", "comet"))
    for key in ("datasets_dir", "weights_dir", "runs_dir"):
        assert not Path(s[key]).resolve().is_relative_to(ROOT), key


def _run_py(code: str, *args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=120, env=env, check=False
    )


def test_trainer_modules_do_not_import_ultralytics_or_torch() -> None:
    code = (
        "import sys, cilia_agent.trainers.ultralytics_trainer, cilia_agent.trainers.validate, "
        "cilia_agent.trainers.ultra_env, cilia_agent.trainers._train_worker; "
        "print(sorted(m for m in ('ultralytics', 'torch') if m in sys.modules))"
    )
    out = _run_py(code)
    assert out.returncode == 0 and out.stdout.strip() == "[]", out.stderr[-2000:]


ISOLATE = """
import json, os, sys
from pathlib import Path
from cilia_agent.trainers.ultra_env import isolate_ultralytics
cache = Path(sys.argv[1])
d1 = isolate_ultralytics(cache, weights_dir=cache / "w")
d2 = isolate_ultralytics()  # idempotent; keeps the first call's cache and weights dir (validate_weights path)
d3 = isolate_ultralytics(cache)
from ultralytics.utils import SETTINGS, USER_CONFIG_DIR, ONLINE
from ultralytics.utils.events import events
try:
    isolate_ultralytics(cache / "other")
    other = "accepted"
except RuntimeError:
    other = "refused"
print(json.dumps({"dirs": [str(d1), str(d2), str(d3)], "user_dir": str(USER_CONFIG_DIR), "online": ONLINE,
    "events": events.enabled, "settings": dict(SETTINGS), "env": os.environ.get("YOLO_OFFLINE"), "other": other,
    "api_key_env": "ULTRALYTICS_API_KEY" in os.environ}))
"""


@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="needs ultralytics")
def test_isolate_ultralytics_private_offline_idempotent(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    env = {**os.environ, "ULTRALYTICS_API_KEY": "ul_secret", "YOLO_CONFIG_DIR": str(tmp_path / "elsewhere")}
    out = _run_py(ISOLATE, str(cache), env=env)
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    settings_dir = cache.resolve() / "ultralytics" / "Ultralytics"
    assert r["dirs"] == [str(settings_dir)] * 3 and Path(r["user_dir"]).resolve() == settings_dir
    assert (settings_dir / "settings.json").is_file() and not (tmp_path / "elsewhere").exists()
    assert r["online"] is False and r["events"] is False and r["env"] == "1" and not r["api_key_env"]
    s = r["settings"]
    assert s["sync"] is False and s["api_key"] == "" and not any(s[k] for k in ("wandb", "mlflow", "comet"))
    assert s["weights_dir"] == str(cache.resolve() / "w") and s["runs_dir"] == str(cache.resolve() / "runs")
    for key in ("datasets_dir", "weights_dir", "runs_dir"):
        assert not Path(s[key]).is_relative_to(ROOT), key
    assert r["other"] == "refused"


@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="needs ultralytics")
def test_isolate_ultralytics_refuses_after_a_plain_import(tmp_path: Path) -> None:
    code = (
        "import os; os.environ['YOLO_CONFIG_DIR'] = os.path.join(os.sys.argv[1], 'cfg'); import ultralytics\n"
        "from pathlib import Path\nfrom cilia_agent.trainers.ultra_env import isolate_ultralytics\n"
        "try:\n    isolate_ultralytics(Path(os.sys.argv[1]) / 'cache')\nexcept RuntimeError:\n    print('refused')\n"
    )
    out = _run_py(code, str(tmp_path))
    assert out.returncode == 0 and out.stdout.strip().endswith("refused"), out.stderr[-2000:]


# ---------------------------------------------------------------- worker logic
def test_status_mapping() -> None:
    assert worker.final_status(20, 20) is TrialStatus.COMPLETED
    assert worker.final_status(7, 20) is TrialStatus.TRUNCATED
    assert worker.final_status(0, 20) is None


def test_oom_classification_never_leaks_messages() -> None:
    class OutOfMemoryError(RuntimeError):  # same name as torch.cuda.OutOfMemoryError
        pass

    for exc in (
        OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("MPS backend out of memory (MPS allocated: 17.00 GB)"),
        RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate"),
    ):
        assert worker.classify_exception(exc) == (TrialStatus.FAILED_OOM, "oom")
    status, error = worker.classify_exception(FileNotFoundError("/data/patient_017/frame_0001.png"))
    assert status is TrialStatus.FAILED_ERROR and error == "exception:FileNotFoundError"
    assert (
        worker.classify_exception(ValueError("out of memory"))[0] is TrialStatus.FAILED_ERROR
    )  # not a RuntimeError


def test_spec_round_trip(tmp_path: Path) -> None:
    tr = make_trainer()
    spec = worker.WorkerSpec(
        trial_dir=str(tmp_path),
        train_kwargs=tr.train_kwargs(CFG, 7, tmp_path),
        validation=tr.validation_kwargs(CFG, tmp_path),
        max_gpu_seconds=812.5,
        spawn_time=time.time(),
        cache_dir=str(tmp_path / "cache"),
        weights_dir=str(tmp_path / "w"),
    )
    write_json(tmp_path / worker.SPEC_FILE, spec)
    back = worker.WorkerSpec.model_validate_json((tmp_path / worker.SPEC_FILE).read_text())
    assert back == spec and back.train_kwargs["lr0"] == 0.001 and back.validation["split"] == "val"


def test_soft_stop_rule() -> None:
    assert worker.revalidation_reserve([]) == worker.RESERVE_MARGIN_SECONDS
    assert worker.revalidation_reserve([2.0, 4.0]) == pytest.approx(
        worker.RESERVE_FACTOR * 4.0 + worker.RESERVE_MARGIN_SECONDS
    )
    assert not worker.should_soft_stop(100, 20, 16, 200)  # 136 <= 200 -> keep going
    assert worker.should_soft_stop(170, 20, 16, 200)  # 206 > 200 -> stop now


def test_budget_guard_logs_curve_soft_stops_and_skips_final_eval_call(tmp_path: Path, monkeypatch) -> None:
    clock = {"t": 1000.0}
    monkeypatch.setattr(worker.time, "time", lambda: clock["t"])
    guard = worker.BudgetGuard(spawn_time=1000.0, max_gpu_seconds=100.0, curve_path=tmp_path / "curve.jsonl")
    tr = SimpleNamespace(epoch=0, stop=False, tloss={"box_loss": 1.0, "seg_loss": 2.5}, metrics={})
    clock["t"] += 10  # set-up
    guard.on_train_start(tr)
    for epoch in range(10):
        tr.epoch = epoch
        clock["t"] += 18  # training
        guard.on_train_epoch_end(tr)
        clock["t"] += 2  # validation + save
        tr.metrics = {"metrics/mAP50-95(M)": 0.1 * (epoch + 1), "metrics/mAP50(M)": 0.2, "val/seg_loss": 1.5}
        guard.on_fit_epoch_end(tr)
        if tr.stop:
            break
    # after epoch 3: elapsed 70 + mean 20 + reserve (1.5*2 + 10) = 103 > 100 -> stop
    assert guard.epochs_done == 3 and guard.soft_stopped and tr.stop and guard.loop_done
    tr.epoch, tr.metrics = 3, {"metrics/mAP50-95(M)": 0.99}  # final_eval() fires the same event once more
    guard.on_fit_epoch_end(tr)
    assert guard.final_eval_seen and guard.epochs_done == 3
    curve = read_curve(tmp_path / "curve.jsonl")
    assert [p.epoch for p in curve] == [1, 2, 3] and [p.seconds for p in curve] == [30, 50, 70]
    assert curve[-1].val_mask_map50_95 == pytest.approx(0.3) and curve[0].train_seg_loss == 2.5
    assert curve[0].val_seg_loss == 1.5


def test_budget_guard_final_epoch_is_not_a_soft_stop(tmp_path: Path) -> None:
    guard = worker.BudgetGuard(spawn_time=time.time(), max_gpu_seconds=1e6, curve_path=tmp_path / "c.jsonl")
    tr = SimpleNamespace(
        epoch=0, stop=True, tloss=None, metrics=None
    )  # Ultralytics sets stop on the last epoch
    guard.on_fit_epoch_end(tr)
    assert guard.loop_done and not guard.soft_stopped and guard.epochs_done == 1


def test_budget_guard_reports_effective_trainer_facts_and_timing(tmp_path: Path) -> None:
    guard = worker.BudgetGuard(spawn_time=time.time(), max_gpu_seconds=1e6, curve_path=tmp_path / "c.jsonl")
    assert guard.trainer_facts() == {} and guard.timing()["post_train_seconds"] is None  # before training
    tr = SimpleNamespace(epoch=0, stop=True, tloss=None, metrics=None, batch_size=8, amp=False, device="mps")
    guard.on_train_start(tr)
    guard.on_train_epoch_end(tr)
    guard.on_fit_epoch_end(tr)
    guard.revalidation_seconds = 2.5
    assert guard.trainer_facts() == {"effective_batch": 8, "amp": False, "device": "mps"}
    timing = guard.timing()
    assert timing["revalidation_seconds"] == 2.5 and timing["post_train_seconds"] >= 0
    assert timing["last_reserve_seconds"] == pytest.approx(
        worker.revalidation_reserve(guard.val_seconds), abs=1e-3
    )


# ---------------------------------------------------------------- metric helpers
def test_metric_extraction() -> None:
    m = {
        "metrics/mAP50-95(M)": 0.41,
        "metrics/mAP50(M)": 0.7,
        "metrics/mAP50-95(B)": 0.5,
        "val/seg_loss": 1.2,
    }
    assert epoch_metrics(m) == {
        "val_mask_map50_95": 0.41,
        "val_mask_map50": 0.7,
        "val_seg_loss": 1.2,
        "val_mask_precision": None,
        "val_mask_recall": None,
    }
    assert (
        epoch_metrics({**m, "metrics/precision(M)": 0.8, "metrics/recall(M)": 0.6})["val_mask_recall"] == 0.6
    )
    assert set(epoch_metrics(None).values()) == {None}
    assert epoch_metrics({"metrics/mAP50-95(M)": float("nan")})["val_mask_map50_95"] is None
    assert loss_value({"seg_loss": 2.0}) == 2.0 and loss_value({"train/seg_loss": 3.0}) == 3.0
    assert loss_value({"box_loss": 1.0}) is None and loss_value(None) is None
    seg = SimpleNamespace(
        seg=SimpleNamespace(map=0.33, map50=0.61, mp=0.7, mr=float("nan")), box=SimpleNamespace(map=0.4)
    )
    summary = seg_metrics_summary(seg)
    assert summary == {
        "mask_map50_95": 0.33, "mask_map50": 0.61, "mask_precision": 0.7, "mask_recall": None, "box_map50_95": 0.4
    }  # fmt: skip
    expected = {"val_mask_map50_95": 0.33, "val_mask_map50": 0.61, "val_box_map50_95": 0.4}
    assert final_scores({**summary, "n_images": 4}) == final_scores(seg) == expected
    assert final_scores(None)["val_mask_map50_95"] is None
    assert final_scores({"mask_map50_95": float("inf")})["val_mask_map50_95"] is None
    assert finite_or_none(math.inf) is None and finite_or_none(True) is None and finite_or_none("x") is None


def test_read_curve_and_result_are_tolerant(tmp_path: Path) -> None:
    (tmp_path / "curve.jsonl").write_text(
        '{"epoch": 1, "seconds": 3.0}\n{"epoch": 2, "sec'
    )  # killed mid-write
    assert [p.epoch for p in read_curve(tmp_path / "curve.jsonl")] == [1]
    assert read_curve(tmp_path / "missing.jsonl") == []
    assert read_worker_result(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text('{"result": {"status": "completed", "gpu_seconds": 1}}')  # no score
    assert read_worker_result(tmp_path / "bad.json") is None
    assert read_worker_info(tmp_path / "missing.json") == {} and read_worker_info(tmp_path / "bad.json") == {}
    (tmp_path / "list.json").write_text("[1, 2]")
    assert read_worker_info(tmp_path / "list.json") == {}
    assert effective_args({"effective_batch": 8, "amp": False}) == {
        "effective_batch": 8,
        "effective_amp": False,
    }
    assert effective_args({"effective_batch": "8", "amp": 1}) == {} and effective_args({}) == {}


# ---------------------------------------------------------------- parent process handling (fake workers)
class FakeWorkerTrainer(UltralyticsTrainer):
    """Runs a tiny python snippet instead of the real worker: exercises spawn, kill and result mapping."""

    def __init__(self, code: str, **kw):
        super().__init__("coco8-seg.yaml", device="cpu", fixed_args_path=FIXED, aug_profiles_path=AUG, **kw)
        self.code = code

    def worker_command(self, spec_path: Path) -> list[str]:
        return [sys.executable, "-c", self.code, str(spec_path)]


WRITE_RESULT = """
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]).parent
(d / "curve.jsonl").write_text(json.dumps({"epoch": 1, "seconds": 0.5}) + "\\n")
(d / "result.json").write_text(json.dumps({"result": {"status": "truncated", "gpu_seconds": 999.0,
    "epochs_completed": 1, "val_mask_map50_95": 0.25, "val_mask_map50": 0.5},
    "info": {"effective_batch": 8, "amp": False, "device": "mps"}}))
"""


def test_run_trial_maps_worker_result_and_uses_parent_time(tmp_path: Path) -> None:
    res = FakeWorkerTrainer(WRITE_RESULT).run_trial(CFG, 60, 0, trial_dir=tmp_path / "t")
    assert res.status is TrialStatus.TRUNCATED and res.val_mask_map50_95 == 0.25
    assert res.gpu_seconds < 60 and res.gpu_seconds != 999.0  # parent-measured spawn-to-exit time
    assert [p.epoch for p in res.curve] == [1] and res.applied_args["model"] == "yolov8n-seg.pt"
    # the halved batch is visible next to the requested one (the trial itself is kept)
    assert res.applied_args["batch"] == 16 and res.applied_args["effective_batch"] == 8
    assert res.applied_args["amp"] is True and res.applied_args["effective_amp"] is False
    spec = json.loads((tmp_path / "t" / "spec.json").read_text())
    assert spec["max_gpu_seconds"] == 60 and spec["validation"]["split"] == "val"
    for key in ("cache_dir", "weights_dir"):
        assert not Path(spec[key]).resolve().is_relative_to(ROOT), key


def test_run_trial_without_result_is_failed_error(tmp_path: Path) -> None:
    res = FakeWorkerTrainer("import sys; sys.exit(3)").run_trial(CFG, 60, 0, trial_dir=tmp_path)
    assert res.status is TrialStatus.FAILED_ERROR and res.error == "exception:NoResult"
    assert (
        res.val_mask_map50_95 is None
        and json.loads((tmp_path / "trainer_run.json").read_text())["returncode"] == 3
    )


def test_run_trial_hard_kill_is_timeout(tmp_path: Path) -> None:
    t0 = time.monotonic()
    res = FakeWorkerTrainer("import time; time.sleep(60)", hard_kill_margin_seconds=0.5).run_trial(
        CFG, 1.0, 0, trial_dir=tmp_path
    )
    assert res.status is TrialStatus.TIMEOUT and res.error == "timeout" and res.val_mask_map50_95 is None
    assert 1.4 <= res.gpu_seconds < 10 and time.monotonic() - t0 < 15


class _SlowProc:
    """Stand-in for Popen: exits after ``exit_after`` seconds of (fake) waiting; records the timeouts asked for."""

    def __init__(self, clock: dict[str, float], exit_after: float):
        self.clock, self.exit_after, self.timeouts = clock, exit_after, []

    def wait(self, timeout: float) -> int:
        self.timeouts.append(timeout)
        if self.clock["t"] + timeout >= self.exit_after:
            self.clock["t"] = self.exit_after
            return 0
        self.clock["t"] += timeout
        raise subprocess.TimeoutExpired("worker", timeout)

    def poll(self) -> int | None:
        return 0 if self.clock["t"] >= self.exit_after else None


def test_wait_for_exit_uses_short_slices_and_keeps_the_deadline(monkeypatch) -> None:
    from cilia_agent.trainers import ultralytics_trainer as ut

    clock = {"t": 0.0}
    monkeypatch.setattr(ut.time, "monotonic", lambda: clock["t"])
    proc = _SlowProc(clock, exit_after=4.5)
    assert wait_for_exit(proc, deadline=100.0) and clock["t"] == 4.5
    assert max(proc.timeouts) <= 1.0 and len(proc.timeouts) == 5  # never one long blocking wait
    clock["t"] = 0.0
    proc = _SlowProc(clock, exit_after=1e9)
    assert not wait_for_exit(proc, deadline=2.5) and clock["t"] == pytest.approx(2.5)
    assert proc.timeouts == pytest.approx([1.0, 1.0, 0.5])  # the last slice ends exactly at the deadline


SLEEPER = """
import os, pathlib, sys, time
pathlib.Path(sys.argv[1]).with_name("pid").write_text(str(os.getpid()))
time.sleep(60)
"""


def test_ctrl_c_kills_the_worker_promptly(tmp_path: Path) -> None:
    trainer = FakeWorkerTrainer(SLEEPER, hard_kill_margin_seconds=600)  # deadline far away
    timer = threading.Timer(1.5, _thread.interrupt_main)  # = Ctrl+C in the parent while it waits
    t0 = time.monotonic()
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            trainer.run_trial(CFG, 600, 0, trial_dir=tmp_path)
    finally:
        timer.cancel()
    assert time.monotonic() - t0 < 10  # within a wait slice, not at the hard-kill deadline
    if os.name != "nt":
        pid = int((tmp_path / "pid").read_text())
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail("worker survived Ctrl+C in the parent")


@pytest.mark.skipif(os.name == "nt", reason="grandchild liveness check uses POSIX signals")
def test_kill_process_tree_kills_grandchildren() -> None:
    code = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(c.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, **new_process_group_kwargs()
    )
    grandchild = int(proc.stdout.readline())
    kill_process_tree(proc)
    assert proc.returncode is not None
    for _ in range(50):  # the orphan is reaped by init/launchd shortly after SIGKILL
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("grandchild survived kill_process_tree")


# ---------------------------------------------------------------- one real trial
@pytest.mark.slow
@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="needs ultralytics")
def test_real_one_epoch_coco8_seg_trial(tmp_path: Path) -> None:
    import hashlib

    torch = pytest.importorskip("torch")  # ultralytics itself is imported only by the (isolated) worker
    device = "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    before = {p.name for p in ROOT.iterdir()}
    tr = UltralyticsTrainer("coco8-seg.yaml", device=device, fixed_args_path=FIXED, aug_profiles_path=AUG)
    cfg = TrialConfig(model="yolov8n-seg", imgsz=320, epochs=1, lr0=0.001, augmentation_profile="default")
    trial_dir = tmp_path / "trial"
    res = tr.run_trial(cfg, 600, 0, trial_dir=trial_dir)
    log = (trial_dir / "worker.log").read_text(encoding="utf-8", errors="replace")
    assert res.status is TrialStatus.COMPLETED, log[-3000:]
    assert res.epochs_completed == 1 and len(res.curve) == 1 and res.val_mask_map50_95 is not None
    assert Path(res.weights_path).is_file() and len(res.weights_sha256) == 64
    assert hashlib.sha256(Path(res.weights_path).read_bytes()).hexdigest() == res.weights_sha256
    assert 0 < res.curve[0].seconds < res.gpu_seconds < 600
    assert {p.name for p in ROOT.iterdir()} == before  # no .pt / runs / datasets dropped into the repo
    TrainResult.model_validate(res.model_dump())  # round-trips through the contract
    # No quality claim here: Ultralytics 8.4.239 skips warm-up when epochs == 1 (warmup_epochs = min(3, epochs - 1))
    # and coco8-seg has one batch per epoch, so this run is ONE AdamW step at full lr0 = 0.001, which collapses the
    # pretrained model (mask mAP50-95 ~0.007 with warmup_bias_lr 0.0 or 0.1 alike; 0.27 with lr0 0.0003). The
    # warm-up fix itself is checked by test_real_three_epoch_warmup_keeps_the_pretrained_mask_head.
    args = res.applied_args
    assert args["warmup_bias_lr"] == 0.0 and args["overlap_mask"] is False and args["max_det"] == 1000
    assert args["effective_batch"] == args["batch"] == 16
    if device in ("mps", "cpu"):
        assert args["effective_amp"] is False  # check_amp: no AMP on cpu/mps
    info = read_worker_info(trial_dir / "result.json")
    assert info["revalidation"]["n_images"] == 4  # coco8-seg val split, re-validated by validate_weights
    assert "Validating " not in log  # Ultralytics' own final validation pass (training validator) was skipped
    assert info["revalidation_seconds"] < info["post_train_seconds"] <= info["last_reserve_seconds"]
    spec = json.loads((trial_dir / "spec.json").read_text())
    assert spec["validation"] == tr.validation_kwargs(cfg, trial_dir)
    print(
        f"\n[slow] device={device} val_mask_mAP50-95={res.val_mask_map50_95:.4f} "
        f"mask_mAP50={res.val_mask_map50} box_mAP50-95={res.val_box_map50_95} gpu_seconds={res.gpu_seconds} "
        f"setup={info['setup_seconds']} epoch_end={res.curve[0].seconds} val+save={info['val_seconds']} "
        f"revalidation={info['revalidation_seconds']} post_train={info['post_train_seconds']} "
        f"reserve={info['last_reserve_seconds']} in-training-val mAP={res.curve[0].val_mask_map50_95}"
    )


@pytest.mark.slow
@pytest.mark.skipif(not HAS_ULTRALYTICS, reason="needs ultralytics")
def test_real_three_epoch_warmup_keeps_the_pretrained_mask_head(tmp_path: Path) -> None:
    """With 3 epochs the single optimizer step of coco8-seg (accumulate = min(64 / 16, 3 batches) = 3) falls on warm-up
    iteration 0: weight lr 0 and bias lr = warmup_bias_lr. With 0.0 the pretrained score is kept (0.333 at 320 px on
    the M4 Pro); with the Ultralytics default 0.1 that one bias step gives 0.000 (measured with the guard bypassed)."""
    torch = pytest.importorskip("torch")
    device = "0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tr = UltralyticsTrainer("coco8-seg.yaml", device=device, fixed_args_path=FIXED, aug_profiles_path=AUG)
    cfg = TrialConfig(model="yolov8n-seg", imgsz=320, epochs=3, lr0=0.001, augmentation_profile="default")
    res = tr.run_trial(cfg, 600, 0, trial_dir=tmp_path / "trial")
    assert res.status is TrialStatus.COMPLETED, (tmp_path / "trial" / "worker.log").read_text()[-3000:]
    assert res.val_mask_map50_95 > 0.25 and all(p.val_mask_map50_95 > 0.25 for p in res.curve)
    ends = [0.0] + [p.seconds for p in res.curve]
    print(
        f"\n[slow] 3 epochs device={device} val_mask_mAP50-95={res.val_mask_map50_95:.4f} "
        f"epoch_end_gaps={[round(b - a, 2) for a, b in zip(ends, ends[1:], strict=False)]} "
        f"gpu_seconds={res.gpu_seconds}"
    )
