"""BBBC038 conversion tests on tiny SYNTHETIC fixtures in tmp_path (no network, no real data by default).

The synthetic stage-1 tree mimics the real layout: ``stage1_train/<id>/images/<id>.png`` + one mask PNG per
nucleus, ``stage1_test/<id>/images/<id>.png`` and ``downloads/stage1_solution.csv`` with column-major RLE. It
contains a 2x2 tile mosaic (blobs cross the cut lines), a gain-changed near-duplicate pair, unrelated images,
colour "histology" images and a test image that duplicates a training tile.

The only test touching real data is marked ``slow`` and skips unless the extracted dataset is present.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pytest
import yaml
from PIL import Image

pytest.importorskip("cv2")
pytest.importorskip("imagehash")

from cilia_agent.data import bbbc038 as bb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TILE = 64


# ------------------------------------------------------------------------------------------- fixtures
def blobs(
    rng: np.random.Generator,
    h: int,
    w: int,
    centers: list[tuple[float, float]],
    radii: list[float],
    *,
    bg: float = 12.0,
    amp: float = 170.0,
    noise: float = 1.5,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Dark-background 'fluorescence' image with smooth Gaussian nuclei and their disk masks."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.full((h, w), bg)
    masks = []
    for (cy, cx), r in zip(centers, radii, strict=True):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        img += amp * np.exp(-d2 / (2 * (0.7 * r) ** 2))
        masks.append(d2 <= r * r)
    img += rng.normal(0.0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), masks


def random_blobs(rng: np.random.Generator, h: int, w: int, n: int) -> tuple[np.ndarray, list[np.ndarray]]:
    centers = [(float(rng.uniform(6, h - 6)), float(rng.uniform(6, w - 6))) for _ in range(n)]
    return blobs(rng, h, w, centers, [float(rng.uniform(4, 7)) for _ in range(n)])


def histology(rng: np.random.Generator, h: int, w: int, n: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Bright background with purple nuclei, i.e. a colour-stained tissue image."""
    gray, masks = random_blobs(rng, h, w, n)
    t = gray.astype(np.float64) / 255.0
    rgb = np.stack([220 - 100 * t, 215 - 160 * t, 225 - 60 * t], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8), masks


def save_train(root: Path, iid: str, img: np.ndarray, masks: list[np.ndarray]) -> None:
    d = root / "stage1_train" / iid
    (d / "images").mkdir(parents=True)
    (d / "masks").mkdir()
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    rgba = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)
    Image.fromarray(rgba, "RGBA").save(d / "images" / f"{iid}.png")
    for k, m in enumerate(masks):
        if m.any():
            Image.fromarray(m.astype(np.uint8) * 255, "L").save(d / "masks" / f"m{k:03d}.png")


def save_test(
    root: Path, iid: str, img: np.ndarray, masks: list[np.ndarray], rows: list[list[str]], mode: str
) -> None:
    d = root / "stage1_test" / iid / "images"
    d.mkdir(parents=True)
    rgb = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    out = (
        rgb if mode == "RGB" else np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], axis=2)
    )
    Image.fromarray(out, mode).save(d / f"{iid}.png")
    h, w = rgb.shape[:2]
    rows += [[iid, bb.rle_encode(m), str(h), str(w), "Public"] for m in masks if m.any()]


@pytest.fixture()
def synth_root(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    root = tmp_path / "bbbc"
    # 2x2 mosaic: a 128x128 source with nuclei crossing both cut lines, cut into four 64x64 tiles
    centers = [(float(y), 64.0) for y in (10, 30, 52, 80, 100, 118)]
    centers += [(64.0, float(x)) for x in (12, 40, 90, 112)]
    centers += [(float(rng.uniform(6, 122)), float(rng.uniform(6, 122))) for _ in range(14)]
    src, src_masks = blobs(rng, 2 * TILE, 2 * TILE, centers, [float(rng.uniform(5, 8)) for _ in centers])
    for ty in range(2):
        for tx in range(2):
            sl = (slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE))
            save_train(root, f"tile{ty}{tx}", src[sl], [m[sl] for m in src_masks])
    dup, dup_masks = random_blobs(rng, TILE, TILE, 9)
    save_train(root, "dupa", dup, dup_masks)
    save_train(root, "dupb", np.clip(dup.astype(np.float64) * 1.5 + 3, 0, 255).astype(np.uint8), dup_masks)
    for k in range(4):
        save_train(root, f"solo{k}", *random_blobs(rng, TILE, TILE, 7))
    for k in range(2):
        save_train(root, f"hist{k}", *histology(rng, 60, 80, 6))
    rows: list[list[str]] = []
    gain = np.clip(src[:TILE, :TILE].astype(np.float64) * 1.8, 0, 255).astype(np.uint8)
    save_test(root, "testdup", gain, [m[:TILE, :TILE] for m in src_masks], rows, "RGBA")
    save_test(root, "testwide", *random_blobs(rng, 50, 72, 6), rows, "RGB")
    save_test(root, "testtall", *random_blobs(rng, 70, 50, 5), rows, "RGBA")
    (root / "downloads").mkdir()
    with (root / "downloads" / "stage1_solution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ImageId", "EncodedPixels", "Height", "Width", "Usage"])
        w.writerows(rows)
    return root


def run_prepare(root: Path, tmp: Path, name: str = "run", **kw: object) -> tuple[dict, Path, Path]:
    out = tmp / f"yolo_{name}"
    split_csv, summary = tmp / f"{name}_split.csv", tmp / f"{name}_summary.json"
    s = bb.prepare(root, out, split_csv=split_csv, summary_path=summary, log=lambda _m: None, **kw)
    return s, out, split_csv


def tree_hashes(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def read_split(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as f:
        return {r["image_id"]: r for r in csv.DictReader(f)}


# ----------------------------------------------------------------------------------------------- RLE
def test_rle_column_major_examples() -> None:
    m = np.zeros((3, 2), bool)  # height 3, width 2
    m[1, 0] = True  # column 0, row 1 -> pixel number 2
    assert bb.rle_encode(m) == "2 1"
    m = np.zeros((3, 2), bool)
    m[0, 1] = True  # column 1, row 0 -> 1 * 3 + 0 + 1 = 4
    assert bb.rle_encode(m) == "4 1"
    m = np.zeros((3, 2), bool)
    m[0, :] = True  # a horizontal run is two vertical runs of length 1
    assert bb.rle_encode(m) == "1 1 4 1"
    assert bb.rle_decode("1 2", 3, 2).tolist() == [[True, False], [True, False], [False, False]]


def test_rle_round_trip_random_non_square() -> None:
    rng = np.random.default_rng(0)
    for h, w in [(5, 9), (17, 4), (32, 32), (1, 7)]:
        for _ in range(5):
            m = rng.random((h, w)) > 0.6
            m.flat[0] = True
            assert np.array_equal(bb.rle_decode(bb.rle_encode(m), h, w), m)


@pytest.mark.parametrize("rle", ["", "1", "0 3", "5 0", "10 5"])
def test_rle_decode_rejects_bad_input(rle: str) -> None:
    with pytest.raises(ValueError):
        bb.rle_decode(rle, 3, 4)


# --------------------------------------------------------------------------------------- mask <-> polygon
def shapes() -> Iterator[tuple[str, np.ndarray]]:
    h, w = 60, 80
    yy, xx = np.mgrid[0:h, 0:w]
    yield "square", (yy >= 10) & (yy < 30) & (xx >= 20) & (xx < 40)
    yield "disk", (yy - 30) ** 2 + (xx - 40) ** 2 <= 12**2
    yield "small_disk", (yy - 5) ** 2 + (xx - 5) ** 2 <= 3**2
    yield "ellipse", ((yy - 30) / 8.0) ** 2 + ((xx - 40) / 20.0) ** 2 <= 1
    rot = (((xx - 40) * 0.8 + (yy - 30) * 0.6) / 18.0) ** 2 + (((yy - 30) * 0.8 - (xx - 40) * 0.6) / 7.0) ** 2
    yield "rotated_ellipse", rot <= 1
    yield (
        "l_shape",
        ((yy >= 10) & (yy < 50) & (xx >= 10) & (xx < 20)) | ((yy >= 40) & (yy < 50) & (xx < 50) & (xx >= 10)),
    )
    yield "thin_line", (xx == 33) & (yy >= 5) & (yy < 25)
    yield "border", (yy < 8) & (xx >= 70)  # touches the image border


@pytest.mark.parametrize(("name", "mask"), list(shapes()))
def test_mask_polygon_raster_round_trip(name: str, mask: np.ndarray) -> None:
    h, w = mask.shape
    rec = bb.convert_instance(mask, w, h)
    assert rec.line is not None, name
    assert rec.iou >= 0.999, (name, rec.iou)  # lossless contours + exact pixel-centre round trip
    raster = bb.rasterize_label_line(rec.line, w, h)
    assert bb.mask_iou(raster, mask) >= 0.999
    vals = np.asarray(rec.line.split()[1:], float)
    assert rec.line.startswith("0 ") and ((vals > 0) & (vals < 1)).all()


def test_label_coordinates_round_trip_to_exact_pixels() -> None:
    mask = np.zeros((520, 696), bool)
    mask[100:160, 300:371] = True
    poly = bb.mask_to_polygon(mask)
    assert poly.points is not None
    _, pts = bb.parse_label_line(bb.polygon_to_label_line(poly.points, 696, 520), 696, 520)
    assert np.array_equal(pts, poly.points)  # no off-by-one from 6-decimal rounding


def test_simplification_is_optional_and_keeps_high_iou() -> None:
    yy, xx = np.mgrid[0:100, 0:100]
    disk = (yy - 50) ** 2 + (xx - 50) ** 2 <= 30**2
    exact, simple = bb.convert_instance(disk, 100, 100), bb.convert_instance(disk, 100, 100, simplify_eps=1.0)
    assert simple.n_points < exact.n_points and simple.iou > 0.97


def test_degenerate_components_and_holes_are_counted() -> None:
    one = np.zeros((10, 10), bool)
    one[4, 4] = True
    rec = bb.convert_instance(one, 10, 10)
    assert rec.line is None and rec.area == 1  # < 3 contour points -> skipped
    two = np.zeros((40, 40), bool)
    two[5:15, 5:15] = True  # 100 px
    two[30:33, 30:33] = True  # 9 px, kept out
    rec = bb.convert_instance(two, 40, 40)
    assert rec.n_components == 2 and rec.pixels_lost == 9 and rec.iou == pytest.approx(100 / 109)
    ring = np.zeros((40, 40), bool)
    ring[5:35, 5:35] = True
    ring[15:25, 15:25] = False
    rec = bb.convert_instance(ring, 40, 40)
    assert rec.pixels_added == 100  # RETR_EXTERNAL fills the hole


# ------------------------------------------------------------------------------------- grouping / split
def test_modality_rule() -> None:
    rng = np.random.default_rng(1)
    dark, _ = random_blobs(rng, 40, 40, 4)
    assert bb.classify_modality(np.repeat(dark[..., None], 3, 2)) == "fluorescence"
    assert bb.classify_modality(np.repeat((255 - dark)[..., None], 3, 2)) == "brightfield"
    assert bb.classify_modality(histology(rng, 40, 40, 4)[0]) == "histology"


def test_tiles_and_duplicates_are_linked_and_unrelated_images_are_not() -> None:
    rng = np.random.default_rng(3)
    centers = [(float(y), 64.0) for y in (10, 30, 52, 80, 100, 118)] + [
        (64.0, float(x)) for x in (12, 40, 90, 112)
    ]
    src, _ = blobs(rng, 128, 128, centers, [6.0] * len(centers))
    gray = {
        f"t{ty}{tx}": src[ty * 64 : (ty + 1) * 64, tx * 64 : (tx + 1) * 64]
        for ty in range(2)
        for tx in range(2)
    }
    for k in range(5):
        gray[f"solo{k}"] = random_blobs(rng, 64, 64, 8)[0]
    edges = bb.find_tile_neighbours(gray)
    got = {(e.a, e.b, e.orient) for e in edges}
    assert got == {("t00", "t01", "h"), ("t10", "t11", "h"), ("t00", "t10", "v"), ("t01", "t11", "v")}
    assert bb.layout_diagnostics(edges) == {"layout_conflicts": 0, "tiles_sharing_a_grid_position": 0}
    gray["solo0_gain"] = np.clip(gray["solo0"].astype(float) * 1.6, 0, 255).astype(np.uint8)
    pairs, _ = bb.near_duplicate_pairs(bb.fingerprints(gray))
    assert [(p.a, p.b) for p in pairs] == [("solo0", "solo0_gain")]


def test_split_never_breaks_groups_and_is_deterministic() -> None:
    rng = np.random.default_rng(5)
    group_of, stratum_of = {}, {}
    for g in range(60):
        size = int(rng.choice([1, 1, 2, 4, 4, 12]))
        for k in range(size):
            img = f"i{g:02d}_{k:02d}"
            group_of[img], stratum_of[img] = f"g{g:02d}", ("fluo" if g % 4 else "hist")
    a = bb.split_groups(group_of, stratum_of, 0.2, seed=0)
    assert a == bb.split_groups(group_of, stratum_of, 0.2, seed=0)
    assert a != bb.split_groups(group_of, stratum_of, 0.2, seed=1)
    for g in set(group_of.values()):
        assert len({a[i] for i in group_of if group_of[i] == g}) == 1
    for s in ("fluo", "hist"):
        imgs = [i for i in a if stratum_of[i] == s]
        frac = sum(a[i] == "val" for i in imgs) / len(imgs)
        assert 0.1 < frac <= 0.2 + 0.5 / len(imgs) + 1e-9


def test_group_ids_follow_smallest_member() -> None:
    groups = bb.group_images(["c", "a", "b", "d"], [("d", "b")])
    assert groups == {"a": "g000", "b": "g001", "d": "g001", "c": "g002"}


# --------------------------------------------------------------------------------------- end to end
def test_prepare_end_to_end(synth_root: Path, tmp_path: Path) -> None:
    s, out, split_csv = run_prepare(synth_root, tmp_path, val_frac=0.3)
    data = yaml.safe_load((out / "data.yaml").read_text())
    assert set(data) == {"path", "train", "val", "names"} and "test" not in data
    assert data["path"] == str(out.resolve()) and Path(data["path"]).is_absolute()
    assert data["names"] == {0: "nucleus"}
    data_test = yaml.safe_load((out / "data_test.yaml").read_text())
    assert data_test["test"] == "images/test" and {k: data_test[k] for k in data} == data

    rows = read_split(split_csv)
    assert len(rows) == 12 + 3 and next(iter(csv.reader(split_csv.open())))[:4] == list(bb.CSV_HEADER)
    tiles = [f"tile{ty}{tx}" for ty in range(2) for tx in range(2)]
    assert len({rows[t]["group_id"] for t in tiles}) == 1 and len({rows[t]["split"] for t in tiles}) == 1
    assert (
        rows["dupa"]["group_id"] == rows["dupb"]["group_id"]
        and rows["dupa"]["split"] == rows["dupb"]["split"]
    )
    assert len({rows[f"solo{k}"]["group_id"] for k in range(4)}) == 4
    assert {rows[f"hist{k}"]["modality"] for k in range(2)} == {"histology"}
    assert {r["split"] for i, r in rows.items() if i.startswith("test")} == {"test"}
    assert s["grouping"]["linked_pairs_crossing_split"] == 0 and s["grouping"]["largest_group"] == 4

    # test overlap is reported, never removed
    dups = s["test_overlap"]["near_duplicates"]
    assert [(d["test_id"], d["train_id"]) for d in dups] == [("testdup", "tile00")]
    assert (out / "images" / "test" / "testdup.png").is_file()

    for split in bb.SPLITS:
        for img_path in (out / "images" / split).glob("*.png"):
            with Image.open(img_path) as im:
                assert im.mode == "RGB"
                w, h = im.size
            lines = (out / "labels" / split / f"{img_path.stem}.txt").read_text().splitlines()
            assert lines and all(line.startswith("0 ") for line in lines)
            if split != "test":
                masks = sorted((synth_root / "stage1_train" / img_path.stem / "masks").glob("*.png"))
                kept = [bb.mask_to_polygon(np.asarray(Image.open(m)) > 0).points is not None for m in masks]
                assert len(lines) == sum(kept)  # tile slivers with < 3 contour points are skipped
    # non-square test images: labels decoded from column-major RLE land on the right pixels
    with (synth_root / "downloads" / "stage1_solution.csv").open() as f:
        sol = [r for r in csv.DictReader(f) if r["ImageId"] == "testwide"]
    lines = (out / "labels" / "test" / "testwide.txt").read_text().splitlines()
    for r, line in zip(sol, lines, strict=True):
        truth = bb.rle_decode(r["EncodedPixels"], int(r["Height"]), int(r["Width"]))
        assert bb.mask_iou(bb.rasterize_label_line(line, 72, 50), truth) > 0.99
    for split in bb.SPLITS:
        assert s["splits"][split]["fidelity"]["raster_iou"]["mean"] > 0.99
    assert sum(s["splits"][k]["fidelity"]["degenerate_skipped"] for k in bb.SPLITS) >= 1


def test_prepare_is_idempotent_and_prunes_stale_files(synth_root: Path, tmp_path: Path) -> None:
    _, out, split_csv = run_prepare(synth_root, tmp_path)
    first, csv_bytes = tree_hashes(out), split_csv.read_bytes()
    (out / "images" / "train" / "stale.png").write_bytes(b"x")
    (out / "labels" / "val" / "stale.txt").write_text("0 0.1 0.1 0.2 0.2 0.3 0.1\n")
    (out / "labels" / "train.cache").write_bytes(b"cache")
    run_prepare(synth_root, tmp_path)
    assert tree_hashes(out) == first and split_csv.read_bytes() == csv_bytes


def test_split_does_not_depend_on_the_test_set(synth_root: Path, tmp_path: Path) -> None:
    _, _, csv_a = run_prepare(synth_root, tmp_path, name="a")
    shutil.rmtree(synth_root / "stage1_test" / "testtall")
    sol = synth_root / "downloads" / "stage1_solution.csv"
    kept = [line for line in sol.read_text().splitlines() if not line.startswith("testtall,")]
    sol.write_text("\n".join(kept) + "\n")
    _, _, csv_b = run_prepare(synth_root, tmp_path, name="b")
    a, b = read_split(csv_a), read_split(csv_b)
    assert {k: v for k, v in a.items() if v["split"] != "test"} == {
        k: v for k, v in b.items() if v["split"] != "test"
    }


def test_cli_main_and_unsafe_out(
    synth_root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("prepare_bbbc038", ROOT / "scripts" / "prepare_bbbc038.py")
    assert spec and spec.loader
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    args = [
        "--root",
        str(synth_root),
        "--split-csv",
        str(tmp_path / "s.csv"),
        "--summary",
        str(tmp_path / "s.json"),
    ]
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert "train" in text and "max_det" in text and (synth_root / "yolo_v1" / "data.yaml").is_file()
    assert cli.main([*args, "--out", str(synth_root / "stage1_train")]) == 2
    assert not (synth_root / "stage1_train" / "images").exists()


# ------------------------------------------------------------------------------------ metadata / download
def write_min_xlsx(path: Path, rows: list[list[object]]) -> None:
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    shared: list[str] = []
    cells = []
    for r, row in enumerate(rows, start=1):
        out = []
        for c, val in enumerate(row):
            ref = f"{chr(65 + c)}{r}"
            if isinstance(val, str):
                shared.append(val)
                out.append(f'<c r="{ref}" t="s"><v>{len(shared) - 1}</v></c>')
            else:
                out.append(f'<c r="{ref}"><v>{val}</v></c>')
        cells.append(f'<row r="{r}">{"".join(out)}</row>')
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets>'
            '<sheet name="Suppl. Table S1" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        z.writestr(
            "xl/_rels/workbook.xml.rels",
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        z.writestr(
            "xl/worksheets/sheet1.xml",
            f'<worksheet xmlns="{main}"><sheetData>{"".join(cells)}</sheetData></worksheet>',
        )
        sst = "".join(f"<si><t>{escape(s)}</t></si>" for s in shared)
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">{sst}</sst>')


def test_metadata_reader_and_crop_size_check(tmp_path: Path) -> None:
    p = tmp_path / "metadata.xlsx"
    head = ["id", "project_id", "image_set", "num_images", "original_res", "crop_size"]
    write_min_xlsx(
        p, [head, [1, "a", "training", 8, "512x512", "256x256"], [2, "b", "test", 3, "64x64", "64x64"]]
    )
    assert bb.read_xlsx(p)["Suppl. Table S1"][1] == ["1", "a", "training", "8", "512x512", "256x256"]
    m = bb.metadata_summary(p, {"256x256": 8}, {"256x256": 3})
    assert m["training_crop_sizes_match"] and m["num_images_by_image_set"] == {"training": 8, "test": 3}
    assert m["training_crop_size_check"]["256x256"]["source_images_implied"] == 2.0
    assert m["per_image_ids"] is False


def test_download_resumes_after_a_dropped_connection(tmp_path: Path) -> None:
    httpx = pytest.importorskip("httpx")
    data = os.urandom(300_000)
    ranges: list[str | None] = []
    state = {"dropped": False}

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("range")
        ranges.append(rng)
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = data[start:]
        headers = {"content-length": str(len(body))}
        if rng:
            headers["content-range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
        status = 206 if rng else 200
        if not state["dropped"]:
            state["dropped"] = True

            def broken() -> Iterator[bytes]:
                yield body[:100_000]
                raise httpx.ReadError("connection reset by peer")

            return httpx.Response(status, headers=headers, content=broken())
        return httpx.Response(status, headers=headers, content=iter([body]))  # streamed like a real server

    digest = hashlib.sha256(data).hexdigest()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        dest = tmp_path / "f.zip"
        status = bb.download_file(
            "https://example.invalid/f.zip",
            dest,
            digest,
            client=client,
            sleep=lambda _s: None,
            log=lambda _m: None,
        )
        assert status == "downloaded" and dest.read_bytes() == data
        assert ranges == [None, "bytes=100000-"]
        assert bb.download_file("https://example.invalid/f.zip", dest, digest, client=client) == "present"
        bad = tmp_path / "g.zip"
        with pytest.raises(bb.DownloadError, match="sha256"):
            bb.download_file(
                "https://example.invalid/g.zip",
                bad,
                "0" * 64,
                client=client,
                sleep=lambda _s: None,
                log=lambda _m: None,
            )
        assert not bad.exists() and not (tmp_path / "g.zip.part").exists()


def test_extract_zip_rejects_traversal_and_skips_non_png(tmp_path: Path) -> None:
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        z.writestr("abc/images/abc.png", b"png")
        z.writestr("abc/run.py", b"print('never extracted')")
    dest = tmp_path / "out"
    assert bb.extract_zip_safely(good, dest) == {"extracted": 1, "skipped_non_png": 1, "already_present": 0}
    assert (dest / "abc" / "images" / "abc.png").is_file() and not (dest / "abc" / "run.py").exists()
    assert bb.extract_zip_safely(good, dest)["already_present"] == 1
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../escape.png", b"png")
    with pytest.raises(bb.DataError):
        bb.extract_zip_safely(evil, tmp_path / "out2")
    assert not (tmp_path / "escape.png").exists()


# ------------------------------------------------------------------------------- optional: real data
REAL_ROOT = Path(os.environ.get("BBBC038_ROOT", "~/datasets/bbbc038")).expanduser()


@pytest.mark.slow
@pytest.mark.skipif(
    not (REAL_ROOT / "downloads" / "stage1_solution.csv").is_file(), reason="BBBC038 not present"
)
def test_real_bbbc038_layout_and_column_major_rle() -> None:
    """Read-only check on the real download: counts, pinned digest, and that column-major decoding is right."""
    assert len(bb.scan_ids(REAL_ROOT / "stage1_train")) == 670
    test_ids = bb.scan_ids(REAL_ROOT / "stage1_test")
    assert len(test_ids) == 65
    sol = REAL_ROOT / "downloads" / "stage1_solution.csv"
    assert bb.sha256_file(sol) == bb.DOWNLOADS["stage1_solution.csv"]
    rles, shapes, _ = bb.read_solution(sol)
    assert set(shapes) == set(test_ids)
    for iid in test_ids[:6]:
        h, w = shapes[iid]
        rgb, _ = bb.load_rgb(REAL_ROOT / "stage1_test" / iid / "images" / f"{iid}.png")
        assert rgb.shape[:2] == (h, w)
        fg = np.zeros((h, w), bool)
        for rle in rles[iid]:
            fg |= bb.rle_decode(rle, h, w)
        gray = rgb.mean(axis=2)
        assert abs(gray[fg].mean() - gray[~fg].mean()) > 0.5 * gray.std()  # masks sit on the nuclei
