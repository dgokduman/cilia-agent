"""Fast synthetic tests of scripts/diagnostics_lib.py and the no-torch parts of scripts/diagnose_main_v1.py."""

from __future__ import annotations

import collections
import importlib.util
import json
import pickle
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import diagnostics_lib as L  # noqa: E402


def _load_script():
    spec = importlib.util.spec_from_file_location("diagnose_main_v1", ROOT / "scripts" / "diagnose_main_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Evil:  # never unpickled by the scanner; pickling only records the global
    def __reduce__(self):
        import os

        return (os.system, ("echo should-never-run",))


class _EvalEvil:
    def __reduce__(self):
        return (eval, ("1+1",))


# ---------------------------------------------------------------------------------------------- pickle scan


@pytest.mark.parametrize("protocol", [0, 2, 4])
def test_scan_benign_pickle_passes(protocol):
    data = pickle.dumps({"a": collections.OrderedDict(x=1), "s": {1, 2}}, protocol=protocol)
    res = L.scan_pickle_bytes(data)
    assert "collections.OrderedDict" in res["globals"]
    assert res["disallowed"] == []
    assert res["unresolved"] == 0


@pytest.mark.parametrize("protocol", [0, 2, 4])
def test_scan_flags_os_system(protocol):
    res = L.scan_pickle_bytes(pickle.dumps([_Evil(), _Evil()], protocol=protocol))
    assert any(g.endswith(".system") and g.split(".")[0] in ("os", "posix", "nt") for g in res["disallowed"])


def test_scan_flags_builtins_eval_and_memo_reuse():
    # protocol 4: STACK_GLOBAL with memoised strings; the second object re-uses the memoised global
    res = L.scan_pickle_bytes(pickle.dumps([_EvalEvil(), _EvalEvil(), collections.OrderedDict()], protocol=4))
    assert "builtins.eval" in res["disallowed"]
    assert res["unresolved"] == 0


def test_is_allowed_global():
    assert L.is_allowed_global("numpy.core.multiarray", "_reconstruct")
    assert L.is_allowed_global("numpy._core.multiarray", "scalar")
    assert L.is_allowed_global("torch._utils", "_rebuild_tensor_v2")
    assert L.is_allowed_global("ultralytics.nn.tasks", "SegmentationModel")
    assert L.is_allowed_global("__builtin__", "set")
    assert L.is_allowed_global("_codecs", "encode")
    for mod, name in (("builtins", "eval"), ("builtins", "exec"), ("os", "system"), ("posix", "system"),
                      ("subprocess", "Popen"), ("builtins", "__import__"), ("torchx", "x"), ("numpyevil", "x")):
        assert not L.is_allowed_global(mod, name), (mod, name)
    assert L.is_allowed_global("torch", "x")  # the prefix match is on the root module name, not a string prefix


def test_scan_torch_zip(tmp_path):
    good, bad = tmp_path / "good.pt", tmp_path / "bad.pt"
    with zipfile.ZipFile(good, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(collections.OrderedDict(w=1), protocol=2))
        zf.writestr("archive/data/0", b"\x00" * 8)
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_Evil(), protocol=2))
    assert L.scan_torch_zip(good)["verdict"] == "PASS"
    r = L.scan_torch_zip(bad)
    assert r["verdict"] == "FAIL" and r["disallowed"]
    empty = tmp_path / "empty.pt"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("archive/other", b"x")
    assert L.scan_torch_zip(empty)["verdict"] == "FAIL"  # no pickle at all -> fail closed


# ---------------------------------------------------------------------------------------------- curves


def _cols(m, n=None, tl=None, vl=None):
    m = np.asarray(m, float)
    n = len(m)
    return {
        L.MASK_MAP: list(m), L.MASK_MAP50: list(np.clip(m * 2.4, 0, 1)),
        L.BOX_MAP: list(m + 0.02), L.BOX_MAP50: list(np.clip(m * 2.3, 0, 1)),
        "train/seg_loss": list(tl if tl is not None else np.linspace(3, 1.5, n)),
        "val/seg_loss": list(vl if vl is not None else np.linspace(3, 2.4, n)),
    }


def test_ols_slope_exact():
    s, se = L.ols_slope([1.0, 3.0, 5.0, 7.0])
    assert s == pytest.approx(2.0) and se == pytest.approx(0.0)


def test_curve_still_improving():
    m = np.linspace(0.05, 0.30, 30) + np.random.default_rng(0).normal(0, 0.002, 30)
    s = L.curve_summary(_cols(m), 30)
    assert s["still_improving"] and not s["overfitting"]
    assert s["gain_last_third"] > 0.05 and s["best_epoch"] >= 27 and not s["truncated"]
    assert s["window"] == 9


def test_curve_overfitting_peak_and_loss_divergence():
    m = np.concatenate([np.linspace(0.05, 0.33, 20), np.linspace(0.33, 0.28, 30)])
    vl = np.concatenate([np.linspace(3.0, 2.3, 10), np.linspace(2.3, 2.9, 40)])
    s = L.curve_summary(_cols(m, vl=vl), 50)
    assert s["overfitting"] and s["loss_divergence"] and not s["still_improving"]
    assert s["drop_best_to_final"] == pytest.approx(0.05, abs=1e-6)
    assert s["val_seg_loss_rise_from_min"] == pytest.approx(0.6, abs=1e-6)


def test_curve_truncated_and_fitness():
    s = L.curve_summary(_cols(np.linspace(0.1, 0.2, 7)), 20)
    assert s["truncated"] and s["epochs_completed"] == 7
    row = {L.BOX_MAP50: 0.8, L.BOX_MAP: 0.4, L.MASK_MAP50: 0.7, L.MASK_MAP: 0.3}
    assert L.fitness_v8_4(row) == pytest.approx(0.7)
    assert L.fitness_v8_3(row) == pytest.approx(0.1 * 0.8 + 0.9 * 0.4 + 0.1 * 0.7 + 0.9 * 0.3)


def test_read_results_csv_strips_padded_headers(tmp_path):
    p = tmp_path / "results.csv"
    p.write_text("   epoch,  metrics/mAP50-95(M)\n 1, 0.1\n 2, 0.2\n", encoding="utf-8")
    cols = L.read_results_csv(p)
    assert cols[L.MASK_MAP] == [0.1, 0.2] and cols["epoch"] == [1.0, 2.0]


# ---------------------------------------------------------------------------------------------- labels


def _poly(x0, y0, x1, y1, w=720, h=480):
    return f"0 {x0 / w} {y0 / h} {x1 / w} {y0 / h} {x1 / w} {y1 / h} {x0 / w} {y1 / h}"


def test_polygon_checks():
    sq = L.parse_label_text(_poly(10, 10, 40, 40))[0][1]
    c = L.polygon_checks(sq, 720, 480)
    assert c["area_px"] == pytest.approx(900.0) and c["n_vertices"] == 4
    assert not c["out_of_bounds"] and not c["degenerate"] and c["self_intersecting"] is False
    oob = L.parse_label_text("0 -0.1 0.1 0.2 0.1 0.2 0.3")[0][1]
    assert L.polygon_checks(oob, 720, 480)["out_of_bounds"]
    line = L.parse_label_text("0 0.1 0.1 0.2 0.2")[0][1]
    assert L.polygon_checks(line, 720, 480)["degenerate"]
    bowtie = np.array([[0, 0], [1, 1], [1, 0], [0, 1]], float) * 0.1
    assert L.self_intersects(bowtie * np.array([720, 480]))
    assert L.size_bucket(900) == "small" and L.size_bucket(5000) == "medium" and L.size_bucket(10000) == "large"


def test_label_split_stats_aggregates_only():
    labels = {
        "gaaaa_f0001": _poly(10, 10, 40, 40) + "\n" + _poly(11, 10, 40, 40),  # near-duplicate pair
        "gaaaa_f0002": "",  # empty frame
        "gbbbb_f0003": _poly(100, 100, 105, 108) + "\n" + _poly(200, 200, 280, 280),  # tiny (40 px2) + medium (6400 px2)
        "gbbbb_f0004": _poly(10, 10, 40, 40) + "\n" + _poly(30, 30, 60, 60),  # partial overlap
        "gcccc_f0005": _poly(10, 10, 40, 40),
    }
    s = L.label_split_stats(labels, 720, 480)
    assert s["images"] == 5 and s["instances"] == 7 and s["images_with_0_labels"] == 1
    assert s["flags"]["duplicate_pairs_iou_gt_0.9"] == 1
    assert s["flags"]["tiny_lt50px2"] == 1
    assert s["size_buckets"] == {"small": 6, "medium": 1, "large": 0}
    assert s["overlapping_pairs"] == 2 and s["images_with_overlapping_instances"] == 2
    assert [g["group"] for g in s["groups"]] == ["G1", "G2", "G3"]
    assert sorted(g["frames"] for g in s["groups"]) == [1, 2, 2]
    dumped = json.dumps(s, default=float)
    for stem in labels:
        assert stem not in dumped and stem[1:5] not in dumped  # no stems or group hashes leak


# ---------------------------------------------------------------------------------------------- script


def test_guard_data_yaml(tmp_path):
    mod = _load_script()
    ok = tmp_path / "data.yaml"
    ok.write_text("path: x\ntrain: images/train\nval: images/val\nnames: {0: cilia}\n", encoding="utf-8")
    assert mod.guard_data_yaml(ok) == ok.resolve()
    bad = tmp_path / "other.yaml"
    bad.write_text("path: x\ntrain: a\nval: b\ntest: c\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.guard_data_yaml(bad)
    named = tmp_path / "data_test.yaml"
    named.write_text("path: x\ntrain: a\nval: b\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        mod.guard_data_yaml(named)


def _fake_campaign(root: Path) -> None:
    rng = random.Random(0)
    header = ("epoch,train/seg_loss,metrics/mAP50(B),metrics/mAP50-95(B),metrics/mAP50(M),metrics/mAP50-95(M),"
              "val/seg_loss\n")
    space = dict(model=["yolov8n-seg", "yolov8s-seg"], imgsz=[512, 640], epochs=[10, 20, 30],
                 lr0=[0.0003, 0.001, 0.003], augmentation_profile=["light", "default", "heavy"])
    jobs = [("random", i) for i in range(16)] + [("ref_manual", 0), ("ref_defaults", 0)]
    for method, i in jobs:
        rdir = root / method / f"r{i % 3}" if method == "random" else root / method / "r0"
        if method == "random":
            cfg = {k: rng.choice(v) for k, v in space.items()}
        else:
            cfg = dict(model="yolov8s-seg", imgsz=640, epochs=50, lr0=0.001,
                       augmentation_profile="light" if method == "ref_manual" else "default")
        tid = f"{method}-r{i % 3}-t{i:02d}"
        tdir = rdir / "trials" / tid
        (tdir / "train").mkdir(parents=True)
        n = cfg["epochs"]
        m = np.linspace(0.05, 0.25 + 0.002 * n + rng.random() * 0.02, n)
        lines = [f"{e + 1},{3 - e * 0.03},{min(1, m[e] * 2.3)},{m[e] + 0.02},{min(1, m[e] * 2.4)},{m[e]},2.5\n"
                 for e in range(n)]
        (tdir / "train" / "results.csv").write_text(header + "".join(lines), encoding="utf-8")
        spec = {"train_kwargs": {"model": f"/x/{cfg['model']}.pt", "imgsz": cfg["imgsz"], "epochs": n,
                                 "lr0": cfg["lr0"], "optimizer": "AdamW", "mosaic": 0.0}}
        (tdir / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
        res = {"result": {"status": "completed", "gpu_seconds": 10.0, "val_mask_map50_95": float(m.max()),
                          "val_mask_map50": float(min(1, m.max() * 2.4)), "val_box_map50_95": float(m.max())}}
        (tdir / "result.json").write_text(json.dumps(res), encoding="utf-8")
        with open(rdir / "trials.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"trial_id": tid, "config": cfg}) + "\n")


def test_cmd_curves_end_to_end(tmp_path):
    mod = _load_script()
    camp, out = tmp_path / "campaign", tmp_path / "out"
    _fake_campaign(camp)
    assert mod.main(["--out", str(out), "curves", "--campaign", str(camp)]) == 0
    summ = json.loads((out / "curves_summary.json").read_text(encoding="utf-8"))
    assert summ["n_trials"] == 18 and summ["n_references"] == 2
    assert (out / "trials_curves.csv").exists()
    assert (out / "fig1_curves_by_epochs.png").exists()
    assert "ref_manual" in summ["reference_vs_search"]
    assert mod.main(["--out", str(out), "summarize"]) == 0
    assert json.loads((out / "diagnostics.json").read_text(encoding="utf-8"))["schema"] == "diagnostics/1"
