"""Data preparation tests on tiny SYNTHETIC fixtures (random-noise frames; no real data anywhere).

Every synthetic dataset, video and file name contains SECRET, so "no names leak" is checked by searching
all printed output and all written files for it.
"""

from __future__ import annotations

import base64
import csv
import importlib.util
import io
import json
import re
import shutil
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from cilia_agent.data import split
from cilia_agent.data import supervisely as sly
from cilia_agent.data.dedup import min_hamming
from cilia_agent.data.fingerprint import DataFingerprintError, data_fingerprint
from cilia_agent.data.inventory import detect_format, inventory
from cilia_agent.data.yolo_dataset import DataError, Frame, read_yolo_folder
from cilia_agent.eval.test_eval import fingerprint_test_set

ROOT = Path(__file__).resolve().parents[1]
SECRET = "PatientSecretXy"
W, H = 64, 48
ANON = re.compile(r"^g[0-9a-f]{10}_f[0-9a-f]{10}\.(png|txt)$")
SQUARE = [[10, 10], [30, 10], [30, 30], [10, 30]]


def load_cli():
    spec = importlib.util.spec_from_file_location("prepare_data", ROOT / "scripts" / "prepare_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noise_png(path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (H, W), dtype=np.uint8)).save(path)


def two_blob_mask() -> np.ndarray:
    """Two blobs (25 px and 60 px) plus one isolated pixel that must be dropped as too small."""
    mask = np.zeros((12, 20), dtype=bool)
    mask[0:5, 0:5] = True
    mask[6:12, 10:20] = True
    mask[0, 19] = True
    return mask


def make_sly_project(root: Path, *, seed: int = 0, n_videos: int = 3) -> Path:
    """``n_videos`` 'videos' x 4 frames in 2 datasets (+1 image without annotation). Frame 0 of video 0 is
    empty; every other frame has a polygon; frame 1 of each video also has a 2-blob bitmap."""
    classes = [{"title": "cilia", "shape": "polygon"}, {"title": "cilia_mask", "shape": "bitmap"}]
    root.mkdir(parents=True)
    (root / "meta.json").write_text(json.dumps({"projectType": "images", "classes": classes}))
    bitmap = {"data": sly.encode_bitmap(two_blob_mask()), "origin": [20, 5]}
    for v in range(n_videos):
        ds = root / f"ds_{SECRET}_{'A' if v < 2 else 'B'}"
        for i in range(4):
            name = f"{SECRET}_vid{v}_frame_{i:04d}.png"
            noise_png(ds / "img" / name, seed + 10 * v + i)
            objects = []
            if (v, i) != (0, 0):
                objects.append(
                    {
                        "classTitle": "cilia",
                        "geometryType": "polygon",
                        "points": {"exterior": SQUARE, "interior": []},
                    }
                )
            if i == 1:
                objects.append({"classTitle": "cilia_mask", "geometryType": "bitmap", "bitmap": bitmap})
            (ds / "ann").mkdir(exist_ok=True)
            (ds / "ann" / f"{name}.json").write_text(
                json.dumps({"size": {"width": W, "height": H}, "objects": objects})
            )
    noise_png(root / f"ds_{SECRET}_B" / "img" / f"{SECRET}_vid2_frame_0099.png", seed + 99)  # no annotation
    return root


def make_yolo_folder(root: Path, *, seed: int = 500) -> Path:
    """2 'videos' x 3 frames in an old images/labels split. One label is box-only, one image has no label."""
    for v in range(2):
        for i in range(3):
            split_dir = "train" if i < 2 else "val"
            stem = f"{SECRET}_v{v}-{i:06d}"
            noise_png(root / "images" / split_dir / f"{stem}.png", seed + 10 * v + i)
            if (v, i) == (1, 2):
                continue  # image without a label file
            label = root / "labels" / split_dir / f"{stem}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            lines = "0 0.1 0.1 0.5 0.1 0.5 0.5\n" + ("0 0.5 0.5 0.2 0.2\n" if i == 0 else "")
            label.write_text(lines)
    return root


def written_text(paths: list[Path]) -> str:
    """Names and text content of all written files (for the leak check)."""
    chunks = []
    for p in paths:
        for f in [p] if p.is_file() else sorted(p.rglob("*")):
            chunks.append(f.name)
            if f.suffix in {".txt", ".yaml", ".csv", ".json"}:
                chunks.append(f.read_text(encoding="utf-8"))
    return "\n".join(chunks)


def read_split_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["frame_id", "group_id", "split", "test_source"]
        return list(reader)


def groups_per_split(rows: list[dict[str, str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for r in rows:
        out.setdefault(r["split"], set()).add(r["group_id"])
    return out


def convert_args(src: Path, out: Path, tmp: Path, *extra: str) -> list[str]:
    return [
        "convert",
        "--src",
        str(src),
        "--out",
        str(out),
        "--seed",
        "0",
        "--split-csv",
        str(tmp / "splits" / "split_v1.csv"),
        "--summary",
        str(tmp / "results" / "summary.json"),
        *extra,
    ]


# ------------------------------------------------------------------------------------------------- tests


def test_inventory_prints_counts_but_no_names(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = make_sly_project(tmp_path / f"project_{SECRET}")
    assert load_cli().main(["inventory", str(project)]) == 0
    captured = capsys.readouterr()
    printed = captured.out + captured.err
    assert SECRET.lower() not in printed.lower() and "vid0" not in printed and "ds_" not in printed
    report = json.loads(captured.out)
    assert report == inventory(project)
    assert report["format_guess"] == "supervisely_images"
    s = report["supervisely_images"]
    assert (s["datasets"], s["images"], s["images_without_annotation_file"]) == (2, 13, 1)
    assert s["figure_geometry_counts"] == {"polygon": 11, "bitmap": 3}
    assert s["annotated_frames_without_figures"] == 1
    assert s["image_size_hist"] == {f"{W}x{H}": 13}
    assert report["supervisely_meta"][0]["classes"][0] == {"name": "cilia", "shape": "polygon"}
    assert report["grouping"]["distinct_groups_from_regex"] == 3
    assert report["grouping"]["frames_not_matching_regex"] == 0


def test_inventory_and_reader_on_yolo_folder(tmp_path: Path) -> None:
    root = make_yolo_folder(tmp_path / f"yolo_{SECRET}")
    report = inventory(root)
    assert SECRET not in json.dumps(report) and report["format_guess"] == "yolo_seg"
    y = report["yolo"]
    assert (y["images"], y["images_without_label_file"], y["bbox_only_lines"], y["polygon_instances"]) == (
        6,
        1,
        2,
        5,
    )
    assert detect_format(root) == "yolo"
    frames, stats = read_yolo_folder(root)
    assert len(frames) == 5 and stats["images_without_label"] == 1 and stats["bbox_lines_skipped"] == 2
    assert {f.dataset for f in frames} == {""}  # old train/val folders are not a grouping signal
    assert len(read_yolo_folder(root, missing_labels="empty")[0]) == 6


def test_bitmap_decoding_and_contours() -> None:
    pytest.importorskip("cv2")
    mask = two_blob_mask()
    assert np.array_equal(sly.decode_bitmap(sly.encode_bitmap(mask)), mask)
    grey = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(grey, format="PNG")  # plain grey-level mask variant
    assert np.array_equal(sly.decode_bitmap(base64.b64encode(zlib.compress(grey.getvalue())).decode()), mask)

    stats: Counter[str] = Counter()
    polygons = sly.mask_to_polygons(mask, origin=(20, 5), stats=stats)
    assert len(polygons) == 2 and stats["bitmap_tiny_components_skipped"] == 1
    boxes = sorted((p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polygons)
    assert boxes == [(20, 5, 24, 9), (30, 11, 39, 16)]  # origin offset applied, pixel coordinates


@pytest.mark.parametrize(
    ("stem", "group"),
    [
        ("vidA_frame_0012", "vida"),
        ("vidA-000123", "vida"),
        ("vidA_12", "vida"),
        ("vid01_frame0007", "vid01"),
        ("clip.mp4_000012", "clip.mp4"),
        ("Video 3 - frame 12", "video 3"),
        ("12345", None),
    ],
)
def test_default_group_regex(stem: str, group: str | None) -> None:
    frame = Frame(image=Path("x.png"), uid=stem, dataset="d", source_name=stem)
    assert split.group_key(frame, by="regex", regex=split.compile_group_regex(None)) == group


def test_split_is_by_group_deterministic_and_near_target() -> None:
    sizes = {f"g{i}": n for i, n in enumerate([30, 25, 20, 20, 18, 15, 12, 10, 8, 5, 3, 1])}
    a = split.split_groups(sizes, val_frac=0.2, seed=0)
    assert a == split.split_groups(sizes, val_frac=0.2, seed=0) and set(a) == set(sizes)
    val = sum(n for g, n in sizes.items() if a[g] == "val")
    assert abs(val / sum(sizes.values()) - 0.2) < 0.05
    assert set(split.split_groups({"a": 100, "b": 100}, val_frac=0.2, seed=1).values()) == {"train", "val"}
    with pytest.raises(DataError):
        split.split_groups({"only": 10}, val_frac=0.2, seed=0)
    frames = [Frame(image=Path("x.png"), uid=str(i), dataset="d", source_name="12345") for i in range(3)]
    with pytest.raises(DataError, match="do not match"):
        split.assign_groups(frames, by="regex", regex=split.compile_group_regex(None))


def test_held_out_test_groups_prefer_frames_then_balanced_instances() -> None:
    # five equally long recordings: each one alone hits the frame target, so the instance tie-break decides
    frames = dict.fromkeys("abcde", 10)
    instances = {"a": 2, "b": 6, "c": 17, "d": 30, "e": 35}  # target 0.2 * 90 = 18 instances -> 'c'
    for seed in range(8):
        assert split.hold_out_test_groups(frames, instances, test_frac=0.2, seed=seed) == {"c"}
    # the frame fraction comes first: 'a' hits 20 of 100 frames, 'b' (16 frames) would balance instances
    frames = {"a": 20, "b": 16, "c": 32, "d": 32}
    instances = {"a": 1, "b": 20, "c": 40, "d": 39}
    for seed in range(8):
        assert split.hold_out_test_groups(frames, instances, test_frac=0.2, seed=seed) == {"a"}
    # at least one test group, and two groups are always left for train/val
    assert split.hold_out_test_groups({"a": 50, "b": 50, "c": 50}, {}, test_frac=0.01, seed=0) != set()
    assert len(split.hold_out_test_groups({"a": 1, "b": 1, "c": 1}, {}, test_frac=0.99, seed=0)) == 1


def test_split_with_held_out_test_is_by_group_deterministic_and_near_60_20_20() -> None:
    mult = [1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 22, 25, 28, 31]
    frames = {f"g{i:02d}": 4 * k for i, k in enumerate(mult)}
    instances = {g: n * (1 + i % 3) for i, (g, n) in enumerate(frames.items())}
    n_all, n_inst = sum(frames.values()), sum(instances.values())
    test_sets = set()
    for seed in range(5):
        a = split.split_with_held_out_test(frames, instances, test_frac=0.2, val_frac=0.2, seed=seed)
        assert a == split.split_with_held_out_test(frames, instances, test_frac=0.2, val_frac=0.2, seed=seed)
        assert set(a) == set(frames) and set(a.values()) == {"train", "val", "test"}
        share = {s: sum(frames[g] for g in a if a[g] == s) / n_all for s in ("train", "val", "test")}
        assert abs(share["test"] - 0.2) < 0.01  # val_frac is a share of ALL frames, not of train+val
        assert abs(share["val"] - 0.2) < 0.05 and abs(share["train"] - 0.6) < 0.05
        test = frozenset(g for g in a if a[g] == "test")
        assert abs(sum(instances[g] for g in test) / n_inst - 0.2) < 0.01  # tie-break: balanced instances
        # local optimum: no single move or swap brings the test frame count closer to the target
        n_test, target = sum(frames[g] for g in test), 0.2 * n_all
        rest = set(frames) - test
        for out_g in [*test, None]:
            for in_g in [*rest, None]:
                n = n_test - (frames[out_g] if out_g else 0) + (frames[in_g] if in_g else 0)
                assert abs(n - target) >= abs(n_test - target)
        test_sets.add(test)
    assert len(test_sets) > 1  # the seed matters

    with pytest.raises(DataError, match="below 1"):
        split.split_with_held_out_test(frames, instances, test_frac=0.5, val_frac=0.5)
    with pytest.raises(DataError, match="--test-frac"):
        split.split_with_held_out_test(frames, instances, test_frac=0.0, val_frac=0.2)
    with pytest.raises(DataError, match="at least 3 groups"):
        split.split_with_held_out_test({"a": 5, "b": 5}, {}, test_frac=0.2, val_frac=0.2)


def test_check_groups_disjoint() -> None:
    def row(group: str, frame: str, part: str) -> split.SplitRow:
        frame_obj = Frame(image=Path("x.png"), uid=frame, dataset="d", source_name=frame)
        return split.SplitRow(frame=frame_obj, frame_id=frame, group_id=group, split=part)

    ok = [row("g1", "f1", "train"), row("g1", "f2", "train"), row("g2", "f3", "val"), row("g3", "f4", "test")]
    split.check_groups_disjoint(ok)
    with pytest.raises(DataError, match="1 group"):
        split.check_groups_disjoint([*ok, row("g2", "f5", "train")])
    leaky_test = [*ok, row("g1", "f6", "test")]
    with pytest.raises(DataError, match="exactly one split"):
        split.check_groups_disjoint(leaky_test)
    split.check_groups_disjoint(leaky_test, ("train", "val"))  # external test: check_test_overlap's job


def test_convert_with_held_out_test_groups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("cv2")
    project = make_sly_project(tmp_path / f"src_{SECRET}", n_videos=10)  # 40 frames, 59 instances
    out = tmp_path / "yolo"
    cli = load_cli()
    args = convert_args(project, out, tmp_path, "--test-frac", "0.2", "--val-frac", "0.2")
    assert cli.main(args) == 0
    captured = capsys.readouterr()
    assert "held_out_groups" in captured.out and "recordings" in captured.out

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert "test" not in data and set(data) == {"path", "train", "val", "names"}
    test_yaml = yaml.safe_load((out / "data_test.yaml").read_text())
    assert test_yaml == {**data, "test": "images/test"}  # the same layout as with --test-src
    assert fingerprint_test_set(out / "data_test.yaml")["test_n_images"] == 8  # what evaluate_test.py reads

    rows = read_split_csv(tmp_path / "splits" / "split_v1.csv")
    groups = groups_per_split(rows)
    assert set(groups) == {"train", "val", "test"}
    assert not (
        groups["train"] & groups["val"] or groups["train"] & groups["test"] or groups["val"] & groups["test"]
    )
    assert {r["test_source"] for r in rows if r["split"] == "test"} == {"held_out_groups"}
    assert {r["test_source"] for r in rows if r["split"] != "test"} == {""}
    for s, ids in groups.items():
        assert {p.name[1:11] for p in (out / "images" / s).iterdir()} == ids

    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["test_source"] == "held_out_groups" and summary["test_frac_target"] == 0.2
    assert summary["test_frac_actual"] == 0.2 and summary["val_frac_actual"] == 0.2
    assert summary["val_frac_of"].startswith("all frames")
    assert summary["frame_fractions"] == {"train": 0.6, "val": 0.2, "test": 0.2}
    assert summary["recordings_per_split"] == {"train": 6, "val": 2, "test": 2}
    counts = summary["splits"]
    assert {s: (c["frames"], c["groups"]) for s, c in counts.items()} == {
        "train": (24, 6),
        "val": (8, 2),
        "test": (8, 2),
    }
    assert sum(c["instances"] for c in counts.values()) == 59
    assert sum(c["empty_frames"] for c in counts.values()) == 1
    assert counts["test"]["instances"] == 12  # tie-break: two 6-instance videos (12 of target 11.8), not 11
    assert summary["test_groups_also_in_train_val"] == 0 and summary["test_overlap_allowed"] is False

    leaks = captured.out + captured.err + written_text([out, tmp_path / "splits", tmp_path / "results"])
    assert SECRET.lower() not in leaks.lower()

    again = convert_args(project, out, tmp_path, "--test-frac", "0.2", "--overwrite")
    assert cli.main([*again, "--allow-test-overlap"]) == 2
    assert "--test-src only" in capsys.readouterr().err
    assert cli.main([*again, "--val-frac", "0.8"]) == 2
    assert "below 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # argparse: --test-frac and --test-src are mutually exclusive
        cli.main([*again, "--test-src", str(project)])
    assert "not allowed with" in capsys.readouterr().err
    assert len(list((out / "images" / "test").iterdir())) == 8  # refused before --overwrite deleted anything


def test_convert_supervisely_without_test_set(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("cv2")
    project = make_sly_project(tmp_path / f"src_{SECRET}")
    out = tmp_path / "yolo"
    assert load_cli().main(convert_args(project, out, tmp_path)) == 0
    captured = capsys.readouterr()

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert "test" not in data and data["train"] == "images/train" and data["val"] == "images/val"
    assert Path(data["path"]) == out.resolve() and data["names"] == {0: "cilia"}
    assert not (out / "data_test.yaml").exists() and not (out / "_staging").exists()

    images = sorted((out / "images").rglob("*.png"))
    labels = sorted((out / "labels").rglob("*.txt"))
    assert len(images) == len(labels) == 12  # the image without an annotation file is skipped
    assert all(ANON.match(p.name) for p in images + labels)
    lines = [ln.split() for p in labels for ln in p.read_text().splitlines()]
    assert len(lines) == 11 + 3 * 2  # 11 polygons + 3 bitmaps x 2 components
    assert sum(not p.read_text() for p in labels) == 1  # the empty frame keeps an empty label file
    for tokens in lines:
        coords = [float(v) for v in tokens[1:]]
        assert tokens[0] == "0" and len(coords) >= 6 and len(coords) % 2 == 0
        assert all(0.0 <= v <= 1.0 for v in coords)
    assert any(tokens[1:3] == ["0.156250", "0.208333"] for tokens in lines)  # (10, 10) / (64, 48)

    rows = read_split_csv(tmp_path / "splits" / "split_v1.csv")
    groups = groups_per_split(rows)
    assert set(groups) == {"train", "val"} and not groups["train"] & groups["val"]
    assert all(r["test_source"] == "" for r in rows)
    name_groups = {s: {p.name[1:11] for p in (out / "images" / s).iterdir()} for s in ("train", "val")}
    assert name_groups == groups

    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert set(summary["splits"]) == {"train", "val"} and summary["splits"]["val"]["groups"] == 1
    assert summary["test_source"] is None and summary["test_frac_target"] is None
    assert summary["recordings_per_split"] == {"train": 2, "val": 1}
    assert sum(s["frames"] for s in summary["splits"].values()) == 12
    assert summary["splits"]["train"]["instances"] + summary["splits"]["val"]["instances"] == 17

    leaks = captured.out + captured.err + written_text([out, tmp_path / "splits", tmp_path / "results"])
    assert SECRET.lower() not in leaks.lower()
    assert load_cli().main(convert_args(project, out, tmp_path)) == 2  # refuses to overwrite silently


def test_convert_with_yolo_test_set_and_dedup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("imagehash")
    project = make_sly_project(tmp_path / f"src_{SECRET}")
    test_root = make_yolo_folder(tmp_path / f"ext_{SECRET}")
    pool_image = project / f"ds_{SECRET}_A" / "img" / f"{SECRET}_vid0_frame_0002.png"
    shutil.copy(pool_image, test_root / "images" / "train" / f"{SECRET}_v0-000000.png")  # injected duplicate
    out = tmp_path / "yolo"
    cli = load_cli()
    assert cli.main(convert_args(project, out, tmp_path, "--test-src", str(test_root))) == 0

    assert "test" not in yaml.safe_load((out / "data.yaml").read_text())
    test_yaml = yaml.safe_load((out / "data_test.yaml").read_text())
    assert test_yaml["test"] == "images/test" and test_yaml["val"] == "images/val"
    assert len(list((out / "images" / "test").iterdir())) == 5
    rows = read_split_csv(tmp_path / "splits" / "split_v1.csv")
    assert {r["test_source"] for r in rows if r["split"] == "test"} == {"external"}
    assert {r["test_source"] for r in rows if r["split"] != "test"} == {""}

    summary_path = tmp_path / "results" / "summary.json"
    summary = json.loads(summary_path.read_text())
    assert summary["test_source"] == "external" and summary["val_frac_of"] == "train+val frames"
    assert summary["val_frac_actual"] == round(4 / 12, 4) and summary["test_frac_actual"] is None
    assert cli.main(["dedup", "--dataset", str(out), "--summary", str(summary_path)]) == 0
    report = json.loads(summary_path.read_text())["dedup"]
    assert report["n_images"] == {"train": 8, "val": 4, "test": 5}
    assert report["test_vs_train_val"]["min_dist_le_4"] == 1
    assert report["val_vs_train"]["min_dist_le_8"] == 0
    captured = capsys.readouterr()
    leaks = captured.out + captured.err + written_text([out, tmp_path / "splits", summary_path])
    assert SECRET.lower() not in leaks.lower()


def test_min_hamming_matches_brute_force() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2**63, 50, dtype=np.uint64) * np.uint64(2) + rng.integers(0, 2, 50, dtype=np.uint64)
    b = rng.integers(0, 2**63, 70, dtype=np.uint64)
    expected = [min(bin(int(x) ^ int(y)).count("1") for y in b) for x in a]
    assert min_hamming(a, b, chunk=16).tolist() == expected
    self_expected = [
        min(bin(int(x) ^ int(y)).count("1") for j, y in enumerate(a) if j != i) for i, x in enumerate(a)
    ]
    assert min_hamming(a, a, exclude_self=True, chunk=16).tolist() == self_expected


def test_supervisely_video_project(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    cv2 = pytest.importorskip("cv2")
    root = tmp_path / f"vproj_{SECRET}"
    ds = root / f"ds_{SECRET}"
    (ds / "video").mkdir(parents=True)
    (ds / "ann").mkdir()
    (root / "meta.json").write_text(json.dumps({"projectType": "videos", "classes": [{"title": "cilia"}]}))
    video = ds / "video" / f"{SECRET}_clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (W, H))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write MJPG video")
    for i in range(6):
        writer.write(np.full((H, W, 3), 40 * i, dtype=np.uint8))
    writer.release()
    polygon = {"objectKey": "o1", "geometryType": "polygon", "geometry": {"points": {"exterior": SQUARE}}}
    ann = {
        "size": {"width": W, "height": H},
        "objects": [{"key": "o1", "classTitle": "cilia"}],
        "frames": [{"index": 1, "figures": [polygon]}, {"index": 4, "figures": []}],
    }
    (ds / "ann" / f"{video.name}.json").write_text(json.dumps(ann))

    report = inventory(root)
    assert SECRET not in json.dumps(report) and report["format_guess"] == "supervisely_videos"
    assert (
        report["supervisely_videos"]["videos"] == 1
        and report["supervisely_videos"]["annotated_frames_total"] == 2
    )
    capfd.readouterr()
    frames, stats = sly.load_supervisely(root, staging=tmp_path / "stage")
    native = capfd.readouterr()  # file-descriptor level: also catches OpenCV / FFmpeg native logging
    assert SECRET not in native.out + native.err
    assert [len(f.polygons) for f in frames] == [1, 0] and stats["video_frames_missing"] == 0
    assert all(f.image.is_file() and f.video for f in frames) and len({f.video for f in frames}) == 1


def test_convert_refuses_test_videos_that_are_also_in_train_val(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A test frame from a video of the train/val pool is leakage: an error unless explicitly allowed."""
    pytest.importorskip("cv2")
    project = make_sly_project(tmp_path / f"src_{SECRET}")
    test_root = make_yolo_folder(tmp_path / f"ext_{SECRET}")
    for f in sorted(test_root.rglob(f"{SECRET}_v0-*")):  # rename external video 0 to pool video 0
        f.rename(f.with_name(f.name.replace("_v0-", "_vid0_frame_")))
    out = tmp_path / "yolo"
    cli = load_cli()
    assert cli.main(convert_args(project, out, tmp_path, "--test-src", str(test_root))) == 2
    err = capsys.readouterr().err
    assert "also occur in train/val" in err and SECRET.lower() not in err.lower()
    assert not (out / "data.yaml").exists() and not (out / "images").exists()  # refused before writing
    assert (
        cli.main(convert_args(project, out, tmp_path, "--test-src", str(test_root), "--allow-test-overlap"))
        == 0
    )
    summary = json.loads((tmp_path / "results" / "summary.json").read_text())
    assert summary["test_groups_also_in_train_val"] == 1 and summary["test_overlap_allowed"] is True
    assert any("allowed explicitly" in w for w in summary["warnings"])


def test_convert_refuses_an_output_folder_inside_the_repository(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    project = make_sly_project(tmp_path / f"src_{SECRET}")
    inside = ROOT / "campaigns" / "_test_never_written"  # even a git-ignored folder of the repo
    assert load_cli().main(convert_args(project, inside, tmp_path)) == 2
    assert "outside this repository" in capsys.readouterr().err and not inside.exists()


def test_data_fingerprint_is_content_based(tmp_path: Path) -> None:
    def dataset(root: Path) -> Path:
        for split_name, n in (("train", 3), ("val", 2)):
            for i in range(n):
                noise_png(
                    root / "images" / split_name / f"g{i:010d}_f{i:010d}.png", seed=10 * len(split_name) + i
                )
                if (split_name, i) != ("val", 1):  # one background image without a label file
                    label = root / "labels" / split_name / f"g{i:010d}_f{i:010d}.txt"
                    label.parent.mkdir(parents=True, exist_ok=True)
                    label.write_text("0 0.1 0.1 0.5 0.1 0.5 0.5\n")
        (root / "images" / "train" / "g0000000000_f0000000000.npy").write_bytes(b"disk cache")  # ignored
        yml = root / "data.yaml"
        yml.write_text(
            f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames: {{0: cilia}}\n"
        )
        return yml

    a = data_fingerprint(dataset(tmp_path / f"a_{SECRET}"))
    moved = data_fingerprint(dataset(tmp_path / "somewhere" / "else"))
    assert a == moved  # the location (and the yaml's path line) never enters the hash
    assert a["splits"] == {"train": {"images": 3, "labels": 3}, "val": {"images": 2, "labels": 1}}
    assert SECRET not in json.dumps(a) and "g0000000000" not in json.dumps(a)  # digests and counts only
    (tmp_path / "somewhere" / "else" / "labels" / "val" / "g0000000001_f0000000001.txt").write_text(
        "0 0 0 1 0 1 1\n"
    )
    changed = data_fingerprint(tmp_path / "somewhere" / "else" / "data.yaml")
    assert changed["sha256"] != a["sha256"] and changed["splits"]["val"]["labels"] == 2
    test_only = data_fingerprint(tmp_path / "somewhere" / "else" / "data.yaml", ("train",))
    assert test_only["sha256"] != a["sha256"]
    with pytest.raises(DataFingerprintError, match="no 'test' split"):
        data_fingerprint(tmp_path / "somewhere" / "else" / "data.yaml", ("test",))
    with pytest.raises(DataFingerprintError, match="not found"):
        data_fingerprint(tmp_path / "missing.yaml")
