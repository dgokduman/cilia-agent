"""Synthetic tests for scripts/mask_viz_lib.py and scripts/visualize_predictions.py.

No real data, no network, no ultralytics/torch: tiny masks and a tiny synthetic YOLO-seg dataset in tmp_path,
with the ``--demo-perturbed-gt`` pseudo-model for the end-to-end CLI test.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import mask_viz_lib as mv  # noqa: E402
import visualize_predictions as vp  # noqa: E402

H, W = 60, 90


def square(x0: float, y0: float, s: float) -> np.ndarray:
    return np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], dtype=np.float32)


# ----------------------------------------------------------------------------------------------- masks
def test_parse_denormalises_by_width_and_height():
    polys = mv.parse_yolo_seg("0 0.1 0.5 0.5 0.5 0.5 1.0\n0 0.2 0.2\n", width=200, height=100)
    assert len(polys) == 1  # the 1-point line is skipped
    np.testing.assert_allclose(polys[0], [[20, 50], [100, 50], [100, 100]])


def test_rasterize_shape_and_area_consistency():
    polys = [square(10, 10, 9), square(80, 50, 20), np.zeros((0, 2), np.float32)]  # 2nd crosses the border
    masks = mv.rasterize_instances(polys, H, W)
    assert masks.shape == (3, H, W) and masks.dtype == bool
    assert masks[0].sum() == 100  # fillPoly includes both edges: 10..19
    assert masks[2].sum() == 0
    for p, m in zip(polys, masks, strict=True):
        assert mv.polygon_pixel_area(p, H, W) == int(m.sum())


def test_terciles_and_buckets():
    t = mv.area_terciles([10, 20, 30, 40, 50, 60])
    assert t[0] < t[1]
    assert mv.bucket_of(t[0] - 1e-6, t) == "small"
    assert mv.bucket_of(t[0], t) == "medium"
    assert mv.bucket_of(t[1], t) == "large"


# ----------------------------------------------------------------------------------------------- metrics
def test_metrics_counts_and_ranges():
    gt = mv.rasterize_instances([square(5, 5, 9), square(30, 5, 9), square(60, 30, 19)], H, W)
    pred = mv.rasterize_instances([square(5, 5, 9), square(36, 5, 9), square(5, 40, 9)], H, W)
    met, matches = mv.compute_image_metrics(gt, pred, (150, 300), np.array([0.9, 0.5, 0.4]))
    assert [(g, p) for g, p, _ in matches] == [(0, 0)]
    assert (met["tp"], met["fp"], met["fn"]) == (1, 2, 2)
    assert met["tp"] + met["fn"] == met["n_gt"] == 3 and met["tp"] + met["fp"] == met["n_pred"] == 3
    assert met["precision"] == pytest.approx(1 / 3) and met["recall"] == pytest.approx(1 / 3)
    assert met["f1"] == pytest.approx(2 / 6)
    assert 0 <= met["pixel_iou"] <= 1 and 0 <= met["dice"] <= 1
    assert met["dice"] == pytest.approx(2 * met["pixel_iou"] / (1 + met["pixel_iou"]))
    assert met["matched_mean_iou"] == pytest.approx(1.0)
    # areas 100, 100, 400 with thresholds (150, 300): two small, one large
    assert (met["n_gt_small"], met["n_gt_medium"], met["n_gt_large"]) == (2, 0, 1)
    assert met["recall_small"] == pytest.approx(0.5) and met["recall_large"] == 0.0
    assert np.isnan(met["recall_medium"])
    assert met["mean_conf_tp"] == pytest.approx(0.9) and met["mean_conf_fp"] == pytest.approx(0.45)


def test_metrics_empty_conventions():
    e = np.zeros((0, H, W), bool)
    one = mv.rasterize_instances([square(5, 5, 9)], H, W)
    met, _ = mv.compute_image_metrics(e, e, (1, 2))
    assert met["pixel_iou"] == met["dice"] == met["precision"] == met["recall"] == met["f1"] == 1.0
    met, _ = mv.compute_image_metrics(one, e, (1, 2))
    assert np.isnan(met["precision"]) and met["recall"] == 0 and met["f1"] == 0 and met["pixel_iou"] == 0
    met, _ = mv.compute_image_metrics(e, one, (1, 2))
    assert np.isnan(met["recall"]) and met["precision"] == 0 and met["dice"] == 0


def test_hungarian_is_max_cardinality_and_greedy_fallback():
    iou = np.array([[0.9, 0.6], [0.55, 0.0]])
    assert [(r, c) for r, c, _ in mv.match_instances(iou, 0.5)] == [(0, 1), (1, 0)]
    assert [(r, c) for r, c, _ in mv.match_instances(iou, 0.5, use_scipy=False)] == [(0, 0)]
    assert mv.match_instances(np.zeros((0, 3)), 0.5) == []


def test_merge_and_split_diagnostics():
    gt = mv.rasterize_instances([square(5, 5, 9), square(16, 5, 9)], H, W)
    merged = mv.rasterize_instances([np.array([[4, 4], [26, 4], [26, 15], [4, 15]], np.float32)], H, W)
    met, _ = mv.compute_image_metrics(gt, merged, (1, 2))
    assert met["n_merged_pred"] == 1 and met["tp"] == 0
    big = mv.rasterize_instances([np.array([[4, 4], [26, 4], [26, 15], [4, 15]], np.float32)], H, W)
    met, _ = mv.compute_image_metrics(big, gt, (1, 2))
    assert met["n_split_gt"] == 1


def test_aggregate_micro():
    gt = mv.rasterize_instances([square(5, 5, 9), square(30, 5, 9)], H, W)
    pred = mv.rasterize_instances([square(5, 5, 9)], H, W)
    r1, _ = mv.compute_image_metrics(gt, pred, (50, 300))
    r2, _ = mv.compute_image_metrics(pred, pred, (50, 300))
    agg = mv.aggregate([r1, r2])
    assert agg["n_images"] == 2
    assert (agg["micro"]["tp"], agg["micro"]["fp"], agg["micro"]["fn"]) == (2, 0, 1)
    assert agg["micro"]["recall"] == pytest.approx(2 / 3) and agg["micro"]["precision"] == 1.0
    assert agg["means"]["recall"] == pytest.approx(0.75)
    assert agg["buckets"]["medium"]["n_gt"] == 3 and agg["buckets"]["medium"]["recall"] == pytest.approx(
        2 / 3
    )


# ----------------------------------------------------------------------------------------------- sampling
def test_group_balanced_sample():
    stems = [f"g{g}_f{i:04x}" for g, n in ((1, 20), (2, 5), (3, 9), (14, 2)) for i in range(n)]
    s = mv.group_balanced_sample(stems, 10, seed=0)
    assert len(s) == len(set(s)) == 10
    assert s == mv.group_balanced_sample(stems, 10, seed=0)
    assert s != mv.group_balanced_sample(stems, 10, seed=1)
    counts = {g: sum(mv.group_of(stems[i]) == g for i in s) for g in ("1", "2", "3", "14")}
    assert counts["14"] == 2 and max(counts.values()) - min(counts.values()) <= 1
    assert sorted(mv.group_balanced_sample(stems, 999, 0)) == list(range(len(stems)))
    assert mv.group_of("0a1b2c") == "all"


def test_select_extremes():
    scores = {i: v for i, v in enumerate([0.5, 0.9, 0.1, 0.95, 0.0, 0.3, 0.9])}
    high, low = mv.select_extremes(scores, exclude=[3], k=2)
    assert high == [1, 6] and low == [4, 2]
    high, low = mv.select_extremes({0: 0.2, 1: 0.4}, exclude=[], k=2)
    assert set(high) | set(low) == {0, 1} and not set(high) & set(low)


def test_perturb_is_seeded_and_in_bounds():
    gt = [square(5, 5, 9), square(30, 5, 12), square(60, 30, 19)]
    a, ca = mv.perturb_polygons(gt, H, W, np.random.default_rng([0, 3]))
    b, cb = mv.perturb_polygons(gt, H, W, np.random.default_rng([0, 3]))
    assert len(a) == len(b) == len(ca) and all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    for p in a:
        assert p[:, 0].min() >= 0 and p[:, 0].max() <= W - 1 and p[:, 1].min() >= 0 and p[:, 1].max() <= H - 1


# ----------------------------------------------------------------------------------------------- rendering
def test_render_panel_and_contact_sheet():
    img = np.full((H, W, 3), 128, np.uint8)
    gt = mv.rasterize_instances([square(5, 5, 20), square(50, 30, 15)], H, W)
    pred = mv.rasterize_instances([square(8, 5, 20), square(60, 2, 10)], H, W)
    met, matches = mv.compute_image_metrics(gt, pred, (100, 300))
    panel = mv.render_panel(
        img,
        gt,
        pred,
        matches,
        met,
        "m-r0 | image #3",
        historical=True,
        pred_conf=np.array([0.8, 0.3]),
        show_conf=True,
    )
    th, tw = mv.display_size(H, W)
    assert panel.dtype == np.uint8 and panel.ndim == 3 and panel.shape[0] > th
    assert panel.shape[1] == 4 * tw + 3 * max(4, tw // 120)
    tiles, _ = mv.make_tiles(img, gt, pred, matches)
    assert [t.shape for t in tiles] == [(th, tw, 3)] * 4
    cmp_tile = tiles[3].astype(int)
    s = th / H  # display scale; sample interior pixels of each pixel class
    dark = int(128 * 0.55)

    def expected(rgb):
        return (np.full(3, dark) * (1 - mv.CMP_ALPHA) + np.array(rgb) * mv.CMP_ALPHA).astype(int)

    for (x, y), rgb in (((15, 15), mv.OVERLAP_RGB), ((6.5, 15), mv.MISSED_RGB), ((27, 15), mv.EXTRA_RGB)):
        px = cmp_tile[int(y * s + s / 2), int(x * s + s / 2)]
        assert np.abs(px - expected(rgb)).max() <= 2, (rgb, px)
    assert np.abs(cmp_tile[int(45 * s), int(5 * s)] - dark).max() <= 2  # background stays dimmed grey
    gt_tile = tiles[1].astype(int)
    assert gt_tile[int(15 * s), int(15 * s), 1] > gt_tile[int(15 * s), int(15 * s), 0]  # green fill
    with pytest.raises(AssertionError):
        mv.render_panel(img, gt[:, :-1], pred, matches, met, "bad")
    sheet = mv.contact_sheet([panel, panel, panel], "t", cols=2, thumb_w=400)
    assert sheet.shape[1] == 2 * 400 + 3 * 8


def test_html_is_local_only():
    agg = mv.aggregate(
        [mv.compute_image_metrics(np.zeros((0, H, W), bool), np.zeros((0, H, W), bool), (1, 2))[0]]
    )
    doc = mv.render_html(
        "t",
        [{"label": "a b", "historical": True}],
        {"a b": agg},
        {"a b": [{"href": "panels/a_b/0001.png", "caption": "<x>"}]},
    )
    assert "http" not in doc and "<script" not in doc and "&lt;x&gt;" in doc and "panels/a_b/0001.png" in doc


# ----------------------------------------------------------------------------------------------- CLI
def make_dataset(root: Path, n_val: int = 6, n_train: int = 4) -> list[str]:
    rng = np.random.default_rng(0)
    stems = []
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for i in range(n):
            stem = f"g{i % 3 + 1}_f{split[0]}{i:05x}"
            img = rng.integers(0, 255, size=(48, 72, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "images" / split / f"{stem}.png"), img)
            lines = []
            for _ in range(int(rng.integers(0, 4))):
                x, y, s = rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.6), rng.uniform(0.1, 0.3)
                pts = [x, y, x + s, y, x + s, y + s, x, y + s]
                lines.append("0 " + " ".join(f"{v:.4f}" for v in pts))
            (root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            if split == "val":
                stems.append(stem)
    (root / "images" / "test").mkdir()
    return stems


def test_cli_refuses_test_split_and_repo_output(tmp_path):
    make_dataset(tmp_path / "ds")
    with pytest.raises(SystemExit) as e:
        vp.main(
            [
                "--dataset",
                str(tmp_path / "ds"),
                "--split",
                "test",
                "--demo-perturbed-gt",
                "--out",
                str(tmp_path / "o"),
            ]
        )
    assert "refused" in str(e.value.code)
    with pytest.raises(SystemExit) as e:
        vp.main(
            [
                "--dataset",
                str(tmp_path / "ds"),
                "--split",
                "val",
                "--demo-perturbed-gt",
                "--out",
                str(ROOT / "results" / "should_not_exist"),
            ]
        )
    assert "refused" in str(e.value.code)
    assert not (ROOT / "results" / "should_not_exist").exists()


def test_cli_end_to_end_demo(tmp_path, capsys):
    stems = make_dataset(tmp_path / "ds")
    out = tmp_path / "out"
    repo_sum = tmp_path / "repo" / "summary.json"
    rc = vp.main(
        [
            "--dataset",
            str(tmp_path / "ds"),
            "--split",
            "val",
            "--demo-perturbed-gt",
            "--n",
            "3",
            "--seed",
            "0",
            "--extremes",
            "1",
            "--out",
            str(out),
            "--repo-summary",
            str(repo_sum),
            "--historical",
            vp.DEMO_LABEL,
            "--show-conf",
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert vp.DEMO_LABEL in stdout and not any(s in stdout for s in stems)
    man = json.loads((out / "manifest.json").read_text())
    reasons = sorted(im["reason"] for im in man["images"])
    assert reasons == ["extreme_high", "extreme_low", "sample", "sample", "sample"]
    pngs = sorted((out / "panels" / vp.DEMO_LABEL).glob("*.png"))
    assert (
        len(pngs) == 5 and (out / f"contact_{vp.DEMO_LABEL}.png").is_file() and (out / "index.html").is_file()
    )
    with open(out / "metrics_per_image.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5
    for r in rows:
        assert int(r["tp"]) + int(r["fn"]) == int(r["n_gt"]) and int(r["tp"]) + int(r["fp"]) == int(
            r["n_pred"]
        )
        assert 0 <= float(r["pixel_iou"]) <= 1 and 0 <= float(r["dice"]) <= 1
        assert (int(r["img_h"]), int(r["img_w"])) == (48, 72)
    text = repo_sum.read_text()
    assert text == (out / "summary.json").read_text()
    assert not any(s in text for s in stems)
    summ = json.loads(text)
    m = summ["models"][vp.DEMO_LABEL]
    assert m["historical"] is True and m["n_images"] == 5
    assert summ["area_buckets"]["thresholds_px"][0] < summ["area_buckets"]["thresholds_px"][1]
    # rerun into the same folder is allowed (own output), a foreign non-empty folder is not
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "x.txt").write_text("x")
    with pytest.raises(SystemExit):
        vp.main(
            [
                "--dataset",
                str(tmp_path / "ds"),
                "--demo-perturbed-gt",
                "--n",
                "2",
                "--extremes",
                "0",
                "--out",
                str(foreign),
            ]
        )
    assert (
        vp.main(
            [
                "--dataset",
                str(tmp_path / "ds"),
                "--demo-perturbed-gt",
                "--n",
                "all",
                "--panel-n",
                "2",
                "--extremes",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert len(list((out / "panels" / vp.DEMO_LABEL).glob("*.png"))) == 2
    with open(out / "metrics_per_image.csv") as f:
        assert len(list(csv.DictReader(f))) == 6


def test_group_of_hashed_ids():
    stems = [f"g{g}_f{i:08x}" for g in ("3fa9c01b2e", "00aa11bb22", "7") for i in range(4)]
    assert [mv.group_of(s) for s in stems[::4]] == ["3fa9c01b2e", "00aa11bb22", "7"]
    s = mv.group_balanced_sample(stems, 6, seed=0)
    assert sorted(mv.group_of(stems[i]) for i in s) == sorted(["3fa9c01b2e", "00aa11bb22", "7"] * 2)


def _fake_dataset(root: Path) -> Path:
    for d in ("images/val", "labels/val", "images/train", "labels/train"):
        (root / d).mkdir(parents=True, exist_ok=True)
    return root


def test_check_split_refuses_test_datasets_and_links(tmp_path):
    ok = _fake_dataset(tmp_path / "ds" / "yolo_v1")
    assert vp.check_split("val", ok) == "val"
    for spelling in ("test", "TEST", " Test "):
        with pytest.raises(vp.Refused):
            vp.check_split(spelling, ok)
    clean = _fake_dataset(tmp_path / "ds" / "yolo_v1_testclean")
    with pytest.raises(vp.Refused):
        vp.check_split("val", clean)
    linked = tmp_path / "ds" / "linked"
    (linked / "images").mkdir(parents=True)
    (linked / "images" / "val").symlink_to(clean / "images" / "val")
    with pytest.raises(vp.Refused):
        vp.check_split("val", linked)
    inner = _fake_dataset(tmp_path / "ds" / "inner")
    (inner / "images" / "test").mkdir()
    (inner / "labels" / "val").rmdir()
    (inner / "labels" / "val").symlink_to(inner / "images" / "test")
    with pytest.raises(vp.Refused):
        vp.check_split("val", inner)
