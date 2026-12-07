"""Convert CGHD (Pascal VOC XML) to a YOLO dataset for YOLO26n (docs/05 §2, ADR-0010).

    uv run python training/convert_cghd.py --src path/to/cghd --out data/cghd_yolo

- Classes follow training/class_map.yaml: `v1_classes` order, `cghd_map` from CGHD names.
  Every CGHD name not in `cghd_map` becomes `other`, and all such names are PRINTED (and
  written to unmapped_classes.txt) so the map can be fixed. Names are never guessed.
- Split train/val/test by drafter when the paths carry it (e.g. `drafter_12/`), otherwise by
  image, shuffled with the global seed from config/seeds.yaml.
- Writes <out>/{images,labels}/{train,val,test}, <out>/data.yaml (path: .), manifest.json,
  training/data.yaml (absolute local path) and <out>.zip ready for Google Drive.
- Privacy: reads only the CGHD folder given with --src. Do not point it at student, drawer
  or eval photos; only the public CGHD set may go to Colab/Drive (CLAUDE.md rule 7).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = ROOT / "training" / "class_map.yaml"
SEEDS = ROOT / "config" / "seeds.yaml"
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG")
# CGHD folders are drafter_<D>; D can be negative (drafter_-1 in v14)
DRAFTER_RE = re.compile(r"drafter[_\s]?(-?\d+)", re.I)
SPLITS = ("train", "val", "test")


@dataclass
class Box:
    name: str  # CGHD class name as written in the XML
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class Item:
    xml: Path
    image: Path
    width: int
    height: int
    drafter: str | None
    boxes: list[Box] = field(default_factory=list)
    size_corrected: bool = False  # XML <size> did not match the photo (see real_size)

    @property
    def key(self) -> str:
        prefix = f"d{self.drafter}_" if self.drafter else ""
        return prefix + self.image.stem


# ------------------------------------------------------------------ class map


def load_class_map(path: Path = CLASS_MAP) -> tuple[list[str], dict[str, str]]:
    """Return (v1 class names in index order, CGHD name -> v1 name)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    classes = [str(c) for c in data["v1_classes"]]
    reverse: dict[str, str] = {}
    for v1, sources in (data.get("cghd_map") or {}).items():
        if v1 not in classes:
            raise ValueError(f"cghd_map target {v1!r} is not in v1_classes")
        for src in sources or []:
            if src in reverse and reverse[src] != v1:
                raise ValueError(f"CGHD class {src!r} mapped to both {reverse[src]} and {v1}")
            reverse[str(src)] = v1
    if "other" not in classes:
        raise ValueError("v1_classes must contain 'other' (unmapped CGHD classes go there)")
    return classes, reverse


def global_seed(path: Path = SEEDS) -> int:
    return int(yaml.safe_load(path.read_text(encoding="utf-8"))["global"])


# ------------------------------------------------------------------ parsing


def _drafter(path: Path) -> str | None:
    for part in reversed(path.parts):
        m = DRAFTER_RE.search(part)
        if m:
            return m.group(1)
    return None


def _index_images(src: Path) -> dict[str, list[Path]]:
    idx: dict[str, list[Path]] = defaultdict(list)
    for p in src.rglob("*"):
        if p.suffix in IMAGE_EXTS and p.is_file():
            idx[p.name].append(p)
            idx[p.stem].append(p)
    return idx


def _find_image(xml: Path, filename: str, idx: dict[str, list[Path]]) -> Path | None:
    candidates = [
        xml.parent / filename,
        xml.parent.parent / "images" / filename,
        xml.parent.parent / "JPEGImages" / filename,
    ]
    for c in candidates:
        if filename and c.is_file():
            return c
    for key in (filename, Path(filename).stem, xml.stem):
        hits = idx.get(key, [])
        if not hits:
            continue
        same_drafter = [h for h in hits if _drafter(h) == _drafter(xml)]
        return (same_drafter or hits)[0]
    return None


def _num(node: ET.Element | None, tag: str) -> float:
    if node is None:
        raise ValueError(f"missing <{tag}>")
    el = node.find(tag)
    if el is None or el.text is None:
        raise ValueError(f"missing <{tag}>")
    return float(el.text)


def real_size(image: Path) -> tuple[tuple[int, int], tuple[int, int]]:
    """(stored size, upright size) of a photo. EXIF orientations 5-8 swap width and height.

    Reads only the header, not the pixels.
    """
    with Image.open(image) as im:
        w, h = im.size
        orientation = im.getexif().get(274, 1) or 1
    return (w, h), ((h, w) if orientation in (5, 6, 7, 8) else (w, h))


def parse_voc(xml: Path, idx: dict[str, list[Path]]) -> Item | None:
    root = ET.parse(xml).getroot()
    if root.tag != "annotation":
        return None
    filename = (root.findtext("filename") or "").strip()
    image = _find_image(xml, filename, idx)
    if image is None:
        return None
    size = root.find("size")
    width, height = int(_num(size, "width")), int(_num(size, "height"))
    if width <= 0 or height <= 0:
        return None
    # Some CGHD drafters (-1, 29, 30 in v14) write a placeholder <size> of 1000x1000 while the
    # boxes are pixels of the real photo. Use the photo's upright size (Ultralytics reads it with
    # EXIF applied) whenever the XML size matches neither the stored nor the upright size.
    stored, upright = real_size(image)
    corrected = (width, height) not in (stored, upright)
    if corrected:
        width, height = upright
    item = Item(
        xml=xml,
        image=image,
        width=width,
        height=height,
        drafter=_drafter(xml),
        size_corrected=corrected,
    )
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None:
            continue
        item.boxes.append(
            Box(name, _num(bb, "xmin"), _num(bb, "ymin"), _num(bb, "xmax"), _num(bb, "ymax"))
        )
    return item


def collect(src: Path) -> tuple[list[Item], dict[str, int]]:
    idx = _index_images(src)
    items: list[Item] = []
    problems: Counter[str] = Counter()
    for xml in sorted(src.rglob("*.xml")):
        try:
            item = parse_voc(xml, idx)
        except (ET.ParseError, ValueError, OSError):
            problems["unreadable_xml"] += 1
            continue
        if item is None:
            problems["no_image_or_not_voc"] += 1
            continue
        items.append(item)
    return items, dict(problems)


# ------------------------------------------------------------------ conversion


def yolo_lines(item: Item, classes: list[str], cmap: dict[str, str]) -> tuple[list[str], int]:
    """YOLO label lines (class cx cy w h, normalized) and the number of degenerate boxes."""
    lines, degenerate = [], 0
    for b in item.boxes:
        x1, x2 = sorted((max(0.0, b.x1), min(float(item.width), b.x2)))
        y1, y2 = sorted((max(0.0, b.y1), min(float(item.height), b.y2)))
        if x2 - x1 < 1 or y2 - y1 < 1:
            degenerate += 1
            continue
        cls = classes.index(cmap.get(b.name, "other"))
        cx, cy = (x1 + x2) / 2 / item.width, (y1 + y2) / 2 / item.height
        w, h = (x2 - x1) / item.width, (y2 - y1) / item.height
        lines.append(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines, degenerate


def assign_splits(
    items: list[Item], seed: int, val: float = 0.15, test: float = 0.15
) -> tuple[dict[str, str], str]:
    """item.key -> split. Grouped by drafter if every item has one, else by image."""
    by_drafter = all(it.drafter for it in items) and len({it.drafter for it in items}) >= 3
    groups: dict[str, list[Item]] = defaultdict(list)
    for it in items:
        groups[str(it.drafter) if by_drafter else it.key].append(it)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = len(items)
    targets = {"test": test * total, "val": val * total}
    counts = {"test": 0, "val": 0}
    out: dict[str, str] = {}
    for k in keys:
        split = "train"
        for s in ("test", "val"):
            if counts[s] + len(groups[k]) / 2 <= targets[s]:
                split = s
                counts[s] += len(groups[k])
                break
        for it in groups[k]:
            out[it.key] = split
    return out, "drafter" if by_drafter else "image"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_data_yaml(path: Path, root: str, classes: list[str]) -> None:
    data: dict[str, Any] = {
        "path": root,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": dict(enumerate(classes)),
    }
    path.write_text(
        "# Generated by training/convert_cghd.py. CGHD (CC BY 4.0), v1 class map.\n"
        + yaml.safe_dump(data, sort_keys=False),
        encoding="utf-8",
    )


def convert(
    src: Path,
    out: Path,
    seed: int,
    class_map: Path = CLASS_MAP,
    local_yaml: Path | None = ROOT / "training" / "data.yaml",
    make_zip: bool = True,
    val: float = 0.15,
    test: float = 0.15,
) -> dict[str, Any]:
    classes, cmap = load_class_map(class_map)
    items, problems = collect(src)
    if not items:
        raise SystemExit(f"no Pascal VOC annotations with images found under {src}")
    if out.exists():
        shutil.rmtree(out)
    for kind in ("images", "labels"):
        for s in SPLITS:
            (out / kind / s).mkdir(parents=True, exist_ok=True)

    splits, split_by = assign_splits(items, seed, val, test)
    seen_names: Counter[str] = Counter(b.name for it in items for b in it.boxes)
    unmapped = {n: c for n, c in sorted(seen_names.items()) if n not in cmap}
    per_split: dict[str, int] = Counter()
    per_class: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    degenerate = 0
    used_keys: set[str] = set()
    for it in items:
        key = it.key
        n = 1
        while key in used_keys:  # same stem in two folders
            n += 1
            key = f"{it.key}_{n}"
        used_keys.add(key)
        s = splits[it.key]
        lines, bad = yolo_lines(it, classes, cmap)
        degenerate += bad
        shutil.copy2(it.image, out / "images" / s / f"{key}{it.image.suffix.lower()}")
        (out / "labels" / s / f"{key}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        per_split[s] += 1
        for ln in lines:
            per_class[s][classes[int(ln.split()[0])]] += 1

    write_data_yaml(out / "data.yaml", ".", classes)
    if local_yaml is not None:
        write_data_yaml(local_yaml, out.resolve().as_posix(), classes)
    (out / "unmapped_classes.txt").write_text(
        "".join(f"{n}\t{c}\n" for n, c in unmapped.items()), encoding="utf-8"
    )
    manifest: dict[str, Any] = {
        "source": "CGHD (Zenodo record 14042961), CC BY 4.0 - attribute the authors",
        "class_map_version": yaml.safe_load(class_map.read_text(encoding="utf-8")).get("version"),
        "classes": classes,
        "seed": seed,
        "split_by": split_by,
        "images_per_split": dict(per_split),
        "boxes_per_class": {s: dict(c) for s, c in per_class.items()},
        "unmapped_cghd_classes": unmapped,
        "degenerate_boxes_dropped": degenerate,
        "skipped": problems,
        "xml_size_corrected": sum(it.size_corrected for it in items),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if make_zip:
        zpath = out.with_suffix(".zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    z.write(p, Path(out.name) / p.relative_to(out))
        manifest["zip"] = str(zpath)
        manifest["zip_sha256"] = sha256_file(zpath)
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Convert CGHD (Pascal VOC) to YOLO format")
    ap.add_argument("--src", required=True, help="unzipped CGHD folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "cghd_yolo"))
    ap.add_argument("--class-map", default=str(CLASS_MAP))
    ap.add_argument("--seed", type=int, default=None, help="default: config/seeds.yaml global")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args(argv)
    m = convert(
        Path(args.src),
        Path(args.out),
        args.seed if args.seed is not None else global_seed(),
        Path(args.class_map),
        make_zip=not args.no_zip,
        val=args.val,
        test=args.test,
    )
    print(f"split by {m['split_by']}: {m['images_per_split']}")
    print("boxes per class (train):", m["boxes_per_class"]["train"])
    if m["unmapped_cghd_classes"]:
        print("\nCGHD classes NOT in cghd_map (they became 'other'); fix class_map.yaml if any")
        print("of these should be a v1 class:")
        for name, count in m["unmapped_cghd_classes"].items():
            print(f"  {name}\t{count}")
    if m["skipped"]:
        print("skipped:", m["skipped"])
    if "zip" in m:
        print(f"\nzip for Google Drive: {m['zip']}\nsha256: {m['zip_sha256']}")


if __name__ == "__main__":
    sys.exit(main())
