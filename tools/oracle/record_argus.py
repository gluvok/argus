"""Phase 2 (network NONE): record golden outputs of the real Python argus.

Usage (inside the oracle image, cwd = a dir holding yolo26n_openvino_model):
    python -I record_argus.py --src /src --manifest MANIFEST --scratch DIR --out G [--limit N]

Runs the production code (`app/`, production models) on tests/images/1..57.jpg and
writes JSON, PNG and JPEG goldens under --out (the README it writes there lists
every file). Before any model is loaded, every third-party model file is hashed
and compared with models/manifest.toml; a mismatch aborts the run. All JSON is
pretty, key-sorted, floats rounded to 6 dp, with a top-level `_meta`.

It also records the ONNX Runtime f32 RapidOCR golden and the real-size cv2.resize golden.

This is deliberately one file (over the usual size ceiling): it runs as
`python -I` inside the oracle image, where sibling modules are not importable.
"""

# ruff: noqa: T201 (CLI tool: stdout is the report)

import argparse
import ast
import hashlib
import io
import json
import math
import os
import platform
import shutil
import sys
import tomllib
from collections.abc import Callable
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

FLOAT_DP = 6
INLINE_MAX_CHARS = 100
ROW_INLINE_MAX_CHARS = 460
IMAGE_COUNT = 57
ENHANCE_CROP_COUNT = 5
MAX_PLATE_CROPS_KEPT = 20
MAX_TEST_STRING_LEN = 64  # keeps every plate/OCR-like constant; longer ones are assertion messages
EXIF_ORIENTATION_TAG = 0x0112
PACKAGES = (
    "fast-alpr",
    "fast-plate-ocr",
    "open-image-models",
    "onnxruntime",
    "openvino",
    "opencv-python-headless",
    "numpy",
    "pillow",
    "rapidocr",
    "ultralytics",
    "fastapi",
)
TEST_FILES = (
    "test_plate_regex.py",
    "test_plate_specs.py",
    "test_indian_anpr_enhancements.py",
    "test_enhancements_v2.py",
)
EDGE_STRINGS = ("", " ", "-", ".", "IND", "1ND", "IN0", "IIND", "0", "O")
HSRP_PREFIXES = ("IND", "1ND", "IN0", "IIND")
SYNTH_DISTRICTS = ("09", "7")
SYNTH_SERIES = ("GA", "A")
SYNTH_NUMBER = "0165"
SYNTH_LONG = ("12", "XYZ", "4976")
SYNTH_OLD = ("7", "K", "1234")


# ------------------------------------------------------------------- json output


def normalize(value: Any) -> Any:
    """Plain-JSON copy: numpy to Python, floats rounded to 6 dp, no -0.0, no NaN/inf."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite float in golden data")
        rounded = round(number, FLOAT_DP)
        return 0.0 if rounded == 0 else rounded
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, np.ndarray):
        return normalize(value.tolist())
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        return {str(key): normalize(item) for key, item in value.items()}
    raise TypeError(f"cannot serialise {type(value).__name__}")


def _compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(", ", ": "))


def _wrap_scalars(items: list[Any], pad: str, limit: int) -> str:
    lines: list[str] = []
    current = ""
    for item in items:
        piece = _compact(item) + ","
        if current and len(pad) + len(current) + len(piece) + 1 > limit:
            lines.append(pad + current)
            current = ""
        current = f"{current} {piece}" if current else piece
    lines.append(pad + current)
    return "\n".join(lines).removesuffix(",")


def pretty(value: Any, limit: int = INLINE_MAX_CHARS, depth: int = 0) -> str:
    """Key-sorted JSON; containers that fit `limit` chars stay on one line, long scalar lists wrap."""
    compact = _compact(value)
    if not isinstance(value, (dict, list)) or not value or len(compact) <= limit:
        return compact
    pad, end = "  " * (depth + 1), "  " * depth
    if isinstance(value, dict):
        rows = [f"{pad}{json.dumps(k, ensure_ascii=False)}: {pretty(v, limit, depth + 1)}" for k, v in sorted(value.items())]
        return "{\n" + ",\n".join(rows) + "\n" + end + "}"
    if all(not isinstance(item, (dict, list)) for item in value):
        return "[\n" + _wrap_scalars(value, pad, limit) + "\n" + end + "]"
    return "[\n" + ",\n".join(pad + pretty(item, limit, depth + 1) for item in value) + "\n" + end + "]"


class Writer:
    """Writes goldens under `out` and counts files per top-level entry."""

    def __init__(self, out: Path, meta: dict[str, Any]) -> None:
        self.out, self.meta = out, meta
        self.counts: dict[str, int] = {}

    def json(self, rel: str, body: dict[str, Any], extra_meta: dict[str, Any] | None = None, limit: int = INLINE_MAX_CHARS) -> None:
        document = {**normalize(body), "_meta": normalize({**self.meta, **(extra_meta or {})})}
        self.text(rel, pretty(document, limit) + "\n")

    def text(self, rel: str, content: str) -> None:
        self.binary(rel, content.encode("utf-8"))

    def binary(self, rel: str, content: bytes) -> None:
        path = self.out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        top = rel.split("/", 1)[0]
        self.counts[top] = self.counts.get(top, 0) + 1


def strip_timing(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_timing(v) for k, v in value.items() if k != "execution_time_ms"}
    if isinstance(value, list):
        return [strip_timing(v) for v in value]
    return value


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def clear_dir(out: Path) -> None:
    for child in out.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


# ------------------------------------------------------------ model verification


def verify_models(manifest_path: Path, scratch: Path) -> list[dict[str, Any]]:
    """Hash every third-party model file; abort unless it equals the manifest entry."""
    import rapidocr

    with manifest_path.open("rb") as handle:
        entries = [m for m in tomllib.load(handle).get("model", []) if m.get("url")]
    prefetch = json.loads((scratch / "argus_prefetch.json").read_text(encoding="utf-8"))
    rows = {row["file"]: row for row in prefetch["files"]}
    bundled = Path(rapidocr.__file__).parent / "models"
    verified: list[dict[str, Any]] = []
    for entry in entries:
        row = rows.get(entry["file"])
        if row is None:
            raise SystemExit(f"record: {entry['name']} was not prefetched")
        path = scratch / row["path"]
        actual = sha256_file(path)
        if actual != entry["sha256"] or row["sha256"] != entry["sha256"]:
            raise SystemExit(f"record: sha256 mismatch for {entry['name']} ({path.name})")
        in_package = bundled / entry["file"]
        if in_package.is_file() and sha256_file(in_package) != entry["sha256"]:
            raise SystemExit(f"record: rapidocr bundled {entry['file']} differs from the manifest")
        verified.append(
            {
                "name": entry["name"],
                "file": entry["file"],
                "url": entry["url"],
                "sha256": actual,
                "size": path.stat().st_size,
                "tofu": bool(entry["tofu"]),
                "published_sha256": row["published_sha256"],
                "published_source": row["published_source"],
                "path": path,
            }
        )
    print(f"record: {len(verified)} model files match the manifest")
    return verified


def package_meta() -> dict[str, Any]:
    return {
        "recorder": "tools/oracle/record_argus.py",
        "recorder_sha256": sha256_file(Path(__file__)),
        "app_tree_sha": os.environ.get("ARGUS_APP_TREE_SHA", "unknown"),
        "tests_tree_sha": os.environ.get("ARGUS_TESTS_TREE_SHA", "unknown"),
        "floats": f"rounded to {FLOAT_DP} dp",
        "python": platform.python_version(),
        "machine": platform.machine(),
        "versions": {name: metadata.version(name) for name in PACKAGES},
    }


# ------------------------------------------------------------------ small helpers


def box_list(box: Any) -> list[int] | None:
    return None if box is None else [int(v) for v in box]


def padded_box(shape: tuple[int, ...], bbox: Any) -> list[int]:
    """Same arithmetic as compute_padded_crop, returning the box instead of the slice."""
    height, width = shape[:2]
    px = max(10, int((bbox.x2 - bbox.x1) * 0.15))
    py = max(5, int((bbox.y2 - bbox.y1) * 0.10))
    return [max(0, bbox.x1 - px), max(0, bbox.y1 - py), min(width, bbox.x2 + px), min(height, bbox.y2 + py)]


def plate_info(info: dict[str, Any]) -> dict[str, Any]:
    return {**info, "box": box_list(info.get("box"))}


def array_doc(arr: np.ndarray) -> dict[str, Any]:
    channels = 1 if arr.ndim == 2 else arr.shape[2]
    return {"c": channels, "h": arr.shape[0], "w": arr.shape[1], "data": arr.reshape(-1).tolist()}


def png_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


# --------------------------------------------------------------- per-image stages


class Stages:
    """The production engines, loaded once; one method per recorded stage."""

    def __init__(self) -> None:
        from app.core import constants
        from app.services.detector import VehicleDetector
        from app.services.ocr.fast_alpr import get_fast_alpr_engine
        from app.services.ocr.rapidocr import get_rapidocr_engine

        self.constants = constants
        self.detector = VehicleDetector
        self.alpr: Any = get_fast_alpr_engine()
        self.rapid: Any = get_rapidocr_engine()
        self.rapid_ort: Any = build_ort_engine()
        self.ocr_texts: set[str] = set()
        self.plate_crops: list[dict[str, Any]] = []
        self.current_image = 0
        self.cache: dict[str, Any] = {}
        self.ort_retry_divergences = 0

    def detections(self, img: Image.Image) -> tuple[dict[str, Any], list[Any]]:
        from app.services.detector.detector import _to_numpy
        from app.services.detector.parser import count_humans, parse_detections

        c = self.constants
        model = self.detector.get_model()
        with self.detector._lock:
            results: Any = model(
                img,
                imgsz=c.DEFAULT_YOLO_IMGSZ,
                conf=min(c.VEHICLE_CONF_THRESH, c.HUMAN_CONF_THRESH),
                agnostic_nms=c.YOLO_AGNOSTIC_NMS,
                verbose=False,
            )
        boxes = next(iter(results)).boxes
        empty = boxes is None or len(boxes) == 0
        cls_ids = np.zeros(0) if empty else _to_numpy(boxes.cls)
        confs = np.zeros(0) if empty else _to_numpy(boxes.conf)
        xyxy = np.zeros((0, 4)) if empty else _to_numpy(boxes.xyxy)
        parsed = parse_detections(cls_ids, confs, xyxy, img.width, img.height, c.VEHICLE_CONF_THRESH)
        detected = self.detector().detect(img)
        if [box_list(v.box) for v in detected.vehicles] != [box_list(b) for _, b in parsed]:
            raise SystemExit("record: VehicleDetector.detect disagrees with the recorded detections")
        record = {
            "width": img.width,
            "height": img.height,
            "raw": [{"cls": int(k), "conf": float(s), "xyxy": [float(v) for v in b]} for k, s, b in zip(cls_ids, confs, xyxy, strict=True)],
            "vehicles": [{"type": t, "box": box_list(b)} for t, b in parsed],
            "human_count": count_humans(cls_ids, confs, c.HUMAN_CONF_THRESH),
        }
        return record, detected.vehicles

    def fast_alpr(self, img: Image.Image, vehicles: list[Any]) -> dict[str, Any]:
        full = self._fast_alpr_scan(np.array(img), keep_crops=True)
        crops = [{"type": v.vehicle_type, "box": box_list(v.box), **self._fast_alpr_scan(np.array(v.crop), keep_crops=False)} for v in vehicles]
        return {"width": img.width, "height": img.height, "full": full, "vehicles": crops}

    def _fast_alpr_scan(self, img_rgb: np.ndarray, keep_crops: bool) -> dict[str, Any]:
        from app.services.ocr.fast_alpr.padding import compute_padded_crop
        from app.services.ocr.fast_alpr.runner import _calc_conf, run_fast_alpr
        from app.services.plate_rules import resolve_plate_from_text

        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        found: list[dict[str, Any]] = []
        scored: list[tuple[float, str]] = []
        for det in self.alpr.detector.predict(img_bgr) or []:
            bb = det.bounding_box
            crop = compute_padded_crop(img_bgr, bb)
            pbox = padded_box(img_bgr.shape, bb)
            if crop.shape[:2] != (pbox[3] - pbox[1], pbox[2] - pbox[0]):
                raise SystemExit("record: padded box arithmetic disagrees with compute_padded_crop")
            ocr = self.alpr.ocr.predict(crop)
            entry: dict[str, Any] = {"box": [bb.x1, bb.y1, bb.x2, bb.y2], "conf": det.confidence, "padded_box": pbox, "ocr": None}
            if ocr and ocr.text:
                mean = _calc_conf(ocr)
                scored.append((mean, ocr.text))
                self.ocr_texts.add(ocr.text)
                confs = ocr.confidence if isinstance(ocr.confidence, list) else [ocr.confidence]
                entry["ocr"] = {"text": ocr.text, "char_confs": confs, "mean_conf": mean, "resolved": resolve_plate_from_text(ocr.text)}
            if keep_crops and len(self.plate_crops) < MAX_PLATE_CROPS_KEPT:
                self.plate_crops.append({"image": self.current_image, "padded_box": pbox, "rgb": img_rgb[pbox[1] : pbox[3], pbox[0] : pbox[2]].copy()})
            found.append(entry)
        scored.sort(key=lambda item: item[0], reverse=True)
        plates: list[str] = []
        for _, text in scored:
            if (plate := resolve_plate_from_text(text)) and plate not in plates:
                plates.append(plate)
        if plates != run_fast_alpr(img_rgb):
            raise SystemExit("record: recorded Fast-ALPR plates disagree with run_fast_alpr")
        return {"detections": found, "plates": plates}

    def rapidocr(self, img: Image.Image, vehicles: list[Any]) -> dict[str, Any]:
        """The production (OpenVINO) engine on the frame and each vehicle crop."""
        return self._rapid_scan(img, vehicles, self.rapid, None)

    def rapidocr_ort(self, img: Image.Image, vehicles: list[Any], reference: dict[str, Any]) -> dict[str, Any]:
        """The ONNX Runtime f32 engine on the same inputs; `reference` is the OpenVINO record of this frame."""
        return self._rapid_scan(img, vehicles, self.rapid_ort, reference)

    def _rapid_scan(self, img: Image.Image, vehicles: list[Any], engine: Any, reference: dict[str, Any] | None) -> dict[str, Any]:
        refs = [None] * (1 + len(vehicles)) if reference is None else [reference["full"], *reference["vehicles"]]
        full = {"box": None, **self._rapid_input(img, engine, refs[0])}
        crops = [{"box": box_list(v.box), **self._rapid_input(v.crop, engine, ref)} for v, ref in zip(vehicles, refs[1:], strict=True)]
        return {"width": img.width, "height": img.height, "full": full, "vehicles": crops}

    def _rapid_input(self, img: Image.Image, engine: Any, reference: dict[str, Any] | None) -> dict[str, Any]:
        """One RapidOCR input: raw output, tokens, extract_plates, and the CLAHE retry the cascade would do.

        With a `reference` (the OpenVINO record of the same input) the retry is also run wherever the
        reference ran one, so both goldens cover the same inputs; texts are only added to the plate-rule
        corpus for the production engine.
        """
        from app.services.ocr.spatial import enhance_contrast

        self.cache = {}
        collect = reference is None
        first = self._rapid_pass(img, engine, collect)
        record: dict[str, Any] = {"width": img.width, "height": img.height, **first["record"], "retry": None}
        expected = first["extract"]
        needed = not any(r.get("plate") for r in expected)
        if needed or (reference is not None and reference["retry"] is not None):
            enhanced = enhance_contrast(img)
            second = self._rapid_pass(enhanced, engine, collect)
            record["retry"] = {"width": enhanced.width, "height": enhanced.height, **second["record"]}
            if needed and any(r.get("plate") for r in second["extract"]):
                expected = second["extract"]
            if reference is not None and needed != (reference["retry"] is not None):
                self.ort_retry_divergences += 1
        actual = self._real_recognize(img)
        if actual != [plate_info(r) for r in expected]:
            raise SystemExit("record: PlateRecognizer.recognize disagrees with the recorded RapidOCR passes")
        record["recognize"] = actual
        return record

    def _real_recognize(self, img: Image.Image) -> list[dict[str, Any]]:
        """PlateRecognizer.recognize with the RapidOCR engine answering from the passes recorded above."""
        from unittest import mock

        from app.services.ocr.recognizer import PlateRecognizer

        def cached_engine(array: np.ndarray) -> Any:
            return self.cache[sha256_bytes(array.tobytes())]

        with mock.patch("app.services.ocr.recognizer.get_rapidocr_engine", return_value=cached_engine):
            return [plate_info(r) for r in PlateRecognizer().recognize(img)]

    def _rapid_pass(self, img: Image.Image, engine: Any, collect: bool) -> dict[str, Any]:
        from app.services.ocr.extractor import extract_plates
        from app.services.ocr.rapidocr import run_rapidocr_inference
        from app.services.plate_rules import parse_plate_info

        array = np.array(img)
        result: Any = engine(array)
        self.cache[sha256_bytes(array.tobytes())] = result

        def getter() -> Any:
            return lambda _array: result

        tokens = run_rapidocr_inference(img, getter)
        extract = extract_plates(img, getter, parse_plate_info)
        has_text = getattr(result, "txts", None) is not None
        raw = {
            "boxes": result.boxes.tolist() if has_text and result.boxes is not None else [],
            "txts": list(result.txts) if has_text else [],
            "scores": list(result.scores) if has_text else [],
        }
        if collect:
            self.ocr_texts.update(raw["txts"])
        token_rows = [{"text": t.text, "score": t.score, "cx": t.cx, "cy": t.cy, "box": box_list(t.box)} for t in tokens]
        return {"record": {"raw": raw, "tokens": token_rows, "extract": [plate_info(r) for r in extract]}, "extract": extract}


# ---------------------------------------------------------------- plate-rule corpus


def collect_test_strings(tests_dir: Path) -> list[str]:
    """Every short string constant in the plate-rule test files, docstrings excluded."""
    found: dict[str, None] = {}
    for name in TEST_FILES:
        tree = ast.parse((tests_dir / name).read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and 0 < len(node.value) <= MAX_TEST_STRING_LEN
            ):
                found.setdefault(node.value)
    return list(found)


def confusion_partners() -> dict[str, list[str]]:
    from app.services.plate_rules import char_maps

    partners: dict[str, set[str]] = {}
    for mapping in (char_maps.CHAR_TO_DIGIT, char_maps.DIGIT_TO_CHAR):
        for key, value in mapping.items():
            partners.setdefault(key, set()).add(value)
            partners.setdefault(value, set()).add(key)
    return {key: sorted(values) for key, values in partners.items()}


def synthetic_plates() -> list[str]:
    from app.services.plate_rules.states import STATE_CODES

    plates: list[str] = []
    for state in sorted(STATE_CODES):
        plates.extend(f"{state}{d}{s}{SYNTH_NUMBER}" for d in SYNTH_DISTRICTS for s in SYNTH_SERIES)
        plates.append(state + "".join(SYNTH_LONG))
        plates.append(state + "".join(SYNTH_OLD))
    return plates


def single_char_mutations(seed: str, partners: dict[str, list[str]]) -> list[str]:
    """Swap one character at a time for each of its confusion-map partners."""
    return [seed[:i] + other + seed[i + 1 :] for i, ch in enumerate(seed) for other in partners.get(ch, [])]


def structural_variants(seed: str) -> list[str]:
    hyphenated = "-".join(filter(None, [seed[:2], seed[2:4], seed[4:-4], seed[-4:]]))
    return [seed.lower(), hyphenated, " ".join(hyphenated.split("-")), *(p + seed for p in HSRP_PREFIXES)]


def corpus_inputs(tests_dir: Path, ocr_texts: set[str]) -> dict[str, str]:
    """input string -> source tag, in a fixed priority order (first source wins)."""
    from app.services.plate_rules import parse_plate_info, resolve_plate_from_text
    from app.services.plate_rules.char_maps import alnum_upper

    inputs: dict[str, str] = {}
    for text in EDGE_STRINGS:
        inputs.setdefault(text, "edge")
    for text in collect_test_strings(tests_dir):
        inputs.setdefault(text, "test")
    for text in sorted(ocr_texts):
        inputs.setdefault(text, "ocr")
    for text in synthetic_plates():
        inputs.setdefault(text, "synthetic")
    partners = confusion_partners()
    seeds = sorted({alnum_upper(t) for t in inputs if t and (parse_plate_info(t) or resolve_plate_from_text(t))} - {""})
    for seed in seeds:
        for text in [*single_char_mutations(seed, partners), *structural_variants(seed)]:
            inputs.setdefault(text, "mutation")
    return inputs


def corpus_row(text: str, source: str) -> dict[str, Any]:
    from app.services.plate_rules import (
        is_decal_word,
        is_phone_number,
        normalize_candidate_strings,
        parse_plate_info,
        resolve_plate_from_text,
    )
    from app.services.plate_rules.char_maps import alnum_upper

    cleaned = alnum_upper(text)
    return {
        "input": text,
        "source": source,
        "alnum_upper": cleaned,
        "parse_plate_info": parse_plate_info(text),
        "normalize_candidate_strings": normalize_candidate_strings(text),
        "resolve_plate_from_text": resolve_plate_from_text(text),
        "is_decal_word": is_decal_word(text),
        "is_decal_word_alnum": is_decal_word(cleaned),
        "is_phone_number": is_phone_number(text),
        "is_phone_number_alnum": is_phone_number(cleaned),
    }


# -------------------------------------------------------------------------- imgops


def synth(width: int, height: int, channels: int, seed: int) -> np.ndarray:
    """Deterministic blocky gradient plus LCG noise (no numpy RNG, so it never drifts)."""
    state = seed
    shape = (height, width, channels) if channels > 1 else (height, width)
    out = np.zeros(shape, dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            for ch in range(channels):
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                value = (x * 9 + y * 5 + ch * 40 + ((state >> 16) & 0x3F)) & 0xFF
                if (x // 5 + y // 4) % 3 == 0:
                    value ^= 0x55
                if channels > 1:
                    out[y, x, ch] = value
                else:
                    out[y, x] = value
    return out


def resize_cases() -> list[dict[str, Any]]:
    interps = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
    cases: list[dict[str, Any]] = []
    for width, height in ((7, 5), (13, 9), (24, 18)):
        for channels in (1, 3):
            src = synth(width, height, channels, 1000 + width * 10 + channels)
            for name, flag in interps.items():
                specs: list[dict[str, Any]] = [
                    {"dsize": [width * 2, height * 2]},
                    {"dsize": [width * 3 // 2 | 1, height * 3 // 2 | 1]},
                    {"dsize": [max(2, width * 3 // 5), max(2, height * 3 // 5)]},
                    {"fx": 1.37, "fy": 1.37},
                ]
                for spec in specs:
                    if "dsize" in spec:
                        out = cv2.resize(src, tuple(spec["dsize"]), interpolation=flag)
                    else:
                        out = cv2.resize(src, (0, 0), fx=spec["fx"], fy=spec["fy"], interpolation=flag)
                    cases.append({"interp": name, "params": spec, "src": array_doc(src), "out": array_doc(out)})
    return cases


def clahe_cases() -> list[dict[str, Any]]:
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return [
        {"clip_limit": 2.5, "tiles": [8, 8], "src": array_doc(src), "out": array_doc(clahe.apply(src))}
        for src in (synth(w, h, 1, 2000 + w) for w, h in ((16, 16), (24, 20), (37, 29), (64, 48)))
    ]


def filter_cases() -> dict[str, list[dict[str, Any]]]:
    gray = synth(32, 24, 1, 3000)
    blackhat = [
        {"ksize": k, "src": array_doc(gray), "out": array_doc(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))))}
        for k in (5, 7, 9, 11, 13)
    ]
    subtract_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, subtract_kernel)
    subtract = [{"a": array_doc(gray), "b": array_doc(hat), "out": array_doc(cv2.subtract(gray, hat))}]
    blur_cases, blend_cases = [], []
    for w, h in ((16, 12), (33, 21)):
        src = synth(w, h, 1, 4000 + w)
        blur = cv2.GaussianBlur(src, (0, 0), sigmaX=1.0)
        blur_cases.append({"sigma": 1.0, "src": array_doc(src), "out": array_doc(blur)})
        blend_cases.append({"alpha": 1.3, "beta": -0.3, "gamma": 0, "a": array_doc(src), "b": array_doc(blur), "out": array_doc(cv2.addWeighted(src, 1.3, blur, -0.3, 0))})
    rgb = synth(11, 7, 3, 5000)
    gray_of_rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    convert = [
        {"code": "RGB2GRAY", "src": array_doc(rgb), "out": array_doc(gray_of_rgb)},
        {"code": "GRAY2RGB", "src": array_doc(gray_of_rgb), "out": array_doc(cv2.cvtColor(gray_of_rgb, cv2.COLOR_GRAY2RGB))},
    ]
    return {"blackhat_rect": blackhat, "subtract": subtract, "gaussian_blur": blur_cases, "add_weighted": blend_cases, "cvt_color": convert}


def enhance_trace() -> dict[str, Any]:
    """enhance_contrast on a 32x24 synthetic image, with every intermediate array."""
    from app.services.ocr.spatial import enhance_contrast

    rgb = synth(32, 24, 3, 6000)
    h, w = rgb.shape[:2]
    scale = min(2.0, 640.0 / max(w, h, 1))
    resized = cv2.resize(rgb, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    cl = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    k_size = max(5, int(min(w, h) * 0.05) | 1)
    hat = cv2.morphologyEx(cl, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size)))
    enhanced = cv2.subtract(cl, hat)
    blur = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharpened = cv2.addWeighted(enhanced, 1.3, blur, -0.3, 0)
    final = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2RGB)
    if not np.array_equal(final, np.array(enhance_contrast(Image.fromarray(rgb)))):
        raise SystemExit("record: enhance trace disagrees with enhance_contrast")
    stages = {"input": rgb, "resized": resized, "gray": gray, "clahe": cl, "blackhat": hat, "subtracted": enhanced, "blur": blur, "sharpened": sharpened, "output": final}
    return {"scale": scale, "kernel_size": k_size, **{name: array_doc(arr) for name, arr in stages.items()}}


def write_imgops(writer: Writer, plate_crops: list[dict[str, Any]], strict: bool) -> None:
    from app.services.ocr.spatial import enhance_contrast

    writer.json("imgops/resize.json", {"cases": resize_cases()})
    writer.json("imgops/clahe.json", {"cases": clahe_cases()})
    writer.json("imgops/filters.json", filter_cases())
    writer.json("imgops/enhance_trace.json", enhance_trace())
    if strict and len(plate_crops) < ENHANCE_CROP_COUNT:
        raise SystemExit(f"record: only {len(plate_crops)} plate crops available for enhance_contrast")
    step = max(1, len(plate_crops) // ENHANCE_CROP_COUNT)
    rows: list[dict[str, Any]] = []
    for index, crop in enumerate(plate_crops[::step][:ENHANCE_CROP_COUNT]):
        source = Image.fromarray(crop["rgb"])
        enhanced = enhance_contrast(source)
        writer.binary(f"imgops/enhance_{index}_in.png", png_bytes(source))
        writer.binary(f"imgops/enhance_{index}_out.png", png_bytes(enhanced))
        rows.append(
            {
                "index": index,
                "image": f"{crop['image']}.jpg",
                "padded_box": crop["padded_box"],
                "in_png": f"enhance_{index}_in.png",
                "out_png": f"enhance_{index}_out.png",
                "in_size": [source.width, source.height],
                "out_size": [enhanced.width, enhanced.height],
                "in_rgb_sha256": sha256_bytes(np.asarray(source).tobytes()),
                "out_rgb_sha256": sha256_bytes(np.asarray(enhanced).tobytes()),
            }
        )
    writer.json("imgops/enhance_crops.json", {"crops": rows})


# --------------------------------------------------------------- real-size resizes

RESIZE_INTERPOLATIONS = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}
LETTERBOX_YOLO = 640
LETTERBOX_PLATE = 608
REC_HEIGHT = 48
CLS_MAX_WIDTH = 192
QUAD_STRIDE = 4  # every 4th RapidOCR text box becomes a rec/cls source
MIN_REGION_SIDE = 2
PNG_STAGES = ("ocr_plate", "rec_h48")
PNG_SOURCES_PER_STAGE = 1
ENHANCE_MAX_SIDE = 300
ENHANCE_MAX_SCALE = 2.0
ENHANCE_TARGET_SIDE = 640.0
ENHANCE_MIN_SCALE = 1.05
STAGES = {
    "letterbox640": {
        "order": "bgr",
        "how": "YOLO26n letterbox (ultralytics LetterBox) of the whole frame: dsize = round(size * min(640/h, 640/w)); INTER_LINEAR in production",
    },
    "letterbox608": {
        "order": "bgr",
        "how": "Fast-ALPR plate detector letterbox (open-image-models) of the whole frame and of each vehicle crop: dsize = round(size * min(608/h, 608/w)); INTER_LINEAR in production",
    },
    "ocr_plate": {
        "order": "rgb",
        "how": "fast-plate-ocr input: padded plate crop resized to img_width x img_height of the plate config (128x64), no aspect-ratio keeping; INTER_LINEAR in production",
    },
    "det_preprocess": {
        "order": "rgb",
        "how": "RapidOCR Global.use_preprocess_img (resize_image_within_bounds) before Det: a side above max_side_len 2000 or below min_side_len 30 gives a cv2.resize to sides rounded to multiples of 32 (e.g. 2560x1440 to 1984x1120); whole frame and vehicle crop; cv2.resize default (linear) in production. When it fires, Det receives the resized image and det_limit records nothing for that input",
    },
    "det_limit": {
        "order": "rgb",
        "how": "RapidOCR Det resize (limit_type min, limit_side_len 736, sides rounded to multiples of 32) of the whole frame and of each vehicle crop; cv2.resize default (linear) in production",
    },
    "rec_h48": {
        "order": "rgb",
        "how": "RapidOCR Rec resize of an axis-aligned text box (bounding box of a detected quad, a sample of every 4th) to height 48, width ceil(48*w/h) capped at int(48*max(320/48, w/h)); linear in production",
    },
    "cls_h48": {
        "order": "rgb",
        "how": "RapidOCR Cls resize of the same text boxes to height 48, width min(ceil(48*w/h), 192); INTER_LINEAR in production",
    },
    "enhance_scale": {
        "order": "rgb",
        "how": "enhance_contrast upscale of an input with min(w,h) < 300: cv2.resize(fx=fy=scale, INTER_CUBIC); fx is a repr string because the golden writer rounds floats",
    },
}


def direction(src: tuple[int, int], out: tuple[int, int]) -> str:
    if out == src:
        return "same"
    if out[0] >= src[0] and out[1] >= src[1]:
        return "up"
    if out[0] <= src[0] and out[1] <= src[1]:
        return "down"
    return "mixed"


def letterbox_dsize(width: int, height: int, side: int) -> tuple[int, int]:
    ratio = min(side / height, side / width)
    return round(width * ratio), round(height * ratio)


def normalised(resized: np.ndarray) -> np.ndarray:
    out = resized.astype("float32").transpose((2, 0, 1)) / 255
    out -= 0.5
    out /= 0.5
    return out


def enhance_scale(width: int, height: int) -> float | None:
    """The upscale factor enhance_contrast applies, or None when it does not resize."""
    if min(width, height) >= ENHANCE_MAX_SIDE:
        return None
    scale = min(ENHANCE_MAX_SCALE, ENHANCE_TARGET_SIDE / max(width, height, 1))
    return scale if scale > ENHANCE_MIN_SCALE else None


class ResizeLog:
    """Collects deduplicated source regions and one case per (stage, source, channels, interpolation)."""

    def __init__(self, writer: Writer) -> None:
        self.writer = writer
        self.sources: dict[tuple[str, str, tuple[int, ...]], dict[str, Any]] = {}
        self.cases: list[dict[str, Any]] = []
        self.png_sources: dict[str, int] = {stage: 0 for stage in PNG_STAGES}
        self.quads_seen = 0
        self.order_verified: set[str] = set()

    def source(self, kind: str, image: str, frame: np.ndarray, region: list[int]) -> tuple[dict[str, Any], np.ndarray]:
        x1, y1, x2, y2 = region
        rgb = np.ascontiguousarray(frame[y1:y2, x1:x2])
        key = (kind, image, tuple(region))
        if key not in self.sources:
            self.sources[key] = {
                "id": f"s{len(self.sources) + 1:04d}",
                "kind": kind,
                "image": image,
                "region": region,
                "size": [x2 - x1, y2 - y1],
                "rgb_sha256": sha256_bytes(rgb.tobytes()),
                "green_sha256": sha256_bytes(np.ascontiguousarray(rgb[..., 1]).tobytes()),
            }
        return self.sources[key], rgb

    def add(self, stage: str, kind: str, image: str, frame: np.ndarray, region: list[int], dsize: tuple[int, int] | None, scale: float | None = None) -> None:
        record, rgb = self.source(kind, image, frame, region)
        sid = record["id"]
        src_size = (rgb.shape[1], rgb.shape[0])
        keep_png = stage in PNG_STAGES and self.png_sources[stage] < PNG_SOURCES_PER_STAGE
        if keep_png:
            self.png_sources[stage] += 1
            record["src_png"] = f"resize_real/{sid}_src.png"
            self.writer.binary(f"imgops/{record['src_png']}", png_bytes(Image.fromarray(rgb)))
        three = rgb if STAGES[stage]["order"] == "rgb" else np.ascontiguousarray(rgb[..., ::-1])
        for channels, array in ((3, three), (1, np.ascontiguousarray(rgb[..., 1]))):
            for name, flag in RESIZE_INTERPOLATIONS.items():
                if scale is None:
                    assert dsize is not None
                    out = cv2.resize(array, dsize, interpolation=flag)
                else:
                    out = cv2.resize(array, (0, 0), fx=scale, fy=scale, interpolation=flag)
                out_size = (out.shape[1], out.shape[0])
                case_id = f"{stage}_{sid}_c{channels}_{name}"
                case: dict[str, Any] = {
                    "stage": stage,
                    "src": sid,
                    "ch": channels,
                    "interp": name,
                    "dsize": list(out_size),
                    "dir": direction(src_size, out_size),
                    "out_sha256": sha256_bytes(out.tobytes()),
                }
                if scale is not None:
                    case["fx"] = repr(scale)
                if keep_png:
                    case["out_png"] = f"resize_real/{case_id}_out.png"
                    self.writer.binary(f"imgops/{case['out_png']}", png_bytes(Image.fromarray(out)))
                self.cases.append(case)

    def document(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for case in self.cases:
            counts[case["stage"]] = counts.get(case["stage"], 0) + 1
        return {"stages": STAGES, "case_counts": counts, "sources": list(self.sources.values()), "cases": self.cases}


def check_letterbox(rgb: np.ndarray, side: int, dsize: tuple[int, int]) -> None:
    """The library letterbox contains exactly cv2.resize(INTER_LINEAR, dsize) at its padding offset (BGR input, as in production)."""
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    if side == LETTERBOX_PLATE:
        from open_image_models.detection.core.yolo_v9.preprocess import letterbox

        library_image, _, (dw, dh) = letterbox(bgr, (side, side))
    else:
        from ultralytics.data.augment import LetterBox

        library_image = LetterBox(new_shape=(side, side), auto=False, scaleup=True)(image=bgr)
        dw, dh = (side - dsize[0]) / 2, (side - dsize[1]) / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    padded = np.asarray(library_image)
    expected = cv2.resize(bgr, dsize, interpolation=cv2.INTER_LINEAR)
    if not np.array_equal(padded[top : top + dsize[1], left : left + dsize[0]], expected):
        raise SystemExit(f"record: letterbox {side} disagrees with cv2.resize to {dsize}")


def verify_order(log: ResizeLog, stage: str, rgb: np.ndarray, call: Callable[[], Any]) -> None:
    """Once per stage: the production code, run for real, hands cv2.resize the channel order the stage table claims."""
    from unittest import mock

    if stage in log.order_verified:
        return
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    if np.array_equal(rgb, bgr):
        return  # a grey frame cannot tell the orders apart; the next frame will
    with mock.patch.object(cv2, "resize", wraps=cv2.resize) as spy:
        call()
    if not spy.call_args_list:
        raise SystemExit(f"record: {stage}: production made no cv2.resize call")
    source = np.asarray(spy.call_args_list[0].args[0])
    if not np.array_equal(source, rgb if STAGES[stage]["order"] == "rgb" else bgr):
        raise SystemExit(f"record: {stage}: production does not resize a {STAGES[stage]['order']} array")
    log.order_verified.add(stage)


def check_enhance(rgb: np.ndarray, scale: float) -> None:
    """enhance_contrast really calls cv2.resize(src, (0, 0), fx=scale, fy=scale, INTER_CUBIC) first."""
    from unittest import mock

    from app.services.ocr.spatial import enhance_contrast

    with mock.patch.object(cv2, "resize", wraps=cv2.resize) as spy:
        enhance_contrast(Image.fromarray(rgb))
    first = spy.call_args_list[0]
    if not np.array_equal(first.args[0], rgb):
        raise SystemExit("record: enhance_contrast does not resize the RGB input")
    if first.args[1:] != ((0, 0),) or first.kwargs != {"fx": scale, "fy": scale, "interpolation": cv2.INTER_CUBIC}:
        raise SystemExit(f"record: enhance_contrast does not start with the expected cv2.resize call: {first.args[1:]} {first.kwargs}")


def rapid_preprocess(log: ResizeLog, stages: Stages, kind: str, image: str, frame: np.ndarray, region: list[int]) -> np.ndarray | None:
    """RapidOCR Global.use_preprocess_img: resize_image_within_bounds before Det; the resized image, None if unchanged."""
    from rapidocr.utils.process_img import resize_image_within_bounds

    rgb = frame[region[1] : region[3], region[0] : region[2]]
    resized, _, _ = resize_image_within_bounds(rgb, stages.rapid.min_side_len, stages.rapid.max_side_len)
    size = (resized.shape[1], resized.shape[0])
    if size == (rgb.shape[1], rgb.shape[0]):
        return None
    if not np.array_equal(cv2.resize(rgb, size), resized):
        raise SystemExit("record: RapidOCR preprocess resize is not a single cv2.resize at its output size")
    if kind == "frame":
        verify_order(log, "det_preprocess", rgb, lambda: stages.rapid(rgb))
    log.add("det_preprocess", kind, image, frame, region, size)
    return resized


def whole_input_stages(log: ResizeLog, stages: Stages, kind: str, image: str, frame: np.ndarray, region: list[int]) -> None:
    """Letterbox, RapidOCR Det and enhance stages for a whole input (a frame or a vehicle crop)."""
    rgb = frame[region[1] : region[3], region[0] : region[2]]
    width, height = rgb.shape[1], rgb.shape[0]
    sides = (LETTERBOX_YOLO, LETTERBOX_PLATE) if kind == "frame" else (LETTERBOX_PLATE,)
    for side in sides:
        dsize = letterbox_dsize(width, height, side)
        if dsize != (width, height):
            check_letterbox(rgb, side, dsize)
            if kind == "frame":
                call = (lambda: stages.detector().detect(Image.fromarray(rgb))) if side == LETTERBOX_YOLO else (lambda: stages.alpr.detector.predict(np.ascontiguousarray(rgb[..., ::-1])))
                verify_order(log, f"letterbox{side}", rgb, call)
            log.add(f"letterbox{side}", kind, image, frame, region, dsize)
    preprocessed = rapid_preprocess(log, stages, kind, image, frame, region)
    det_input = rgb if preprocessed is None else preprocessed
    lib = stages.rapid.text_det.preprocess_op.resize(det_input)
    det_size = (lib.shape[1], lib.shape[0])
    if not np.array_equal(cv2.resize(det_input, det_size), lib):
        raise SystemExit("record: RapidOCR Det resize is not cv2.resize at its output size")
    if det_size != (det_input.shape[1], det_input.shape[0]):
        if preprocessed is not None:
            raise SystemExit(f"record: {image} {region}: Det resizes the preprocessed image, which is not a region of the frame")
        if kind == "frame":
            verify_order(log, "det_limit", rgb, lambda: stages.rapid(rgb))
        log.add("det_limit", kind, image, frame, region, det_size)
    scale = enhance_scale(width, height)
    if scale is not None:
        check_enhance(rgb, scale)
        log.add("enhance_scale", kind, image, frame, region, None, scale)


def plate_stages(log: ResizeLog, stages: Stages, image: str, frame: np.ndarray, fast: dict[str, Any], vehicle_boxes: list[list[int]]) -> None:
    """fast-plate-ocr crop resize for every padded plate box of the frame scan and of each vehicle scan."""
    from fast_plate_ocr.core.process import resize_image

    config = stages.alpr.ocr.ocr_model.config
    dsize = (config.img_width, config.img_height)
    scans = [(fast["full"], (0, 0)), *((scan, (box[0], box[1])) for scan, box in zip(fast["vehicles"], vehicle_boxes, strict=True))]
    for scan, (ox, oy) in scans:
        for det in scan["detections"]:
            x1, y1, x2, y2 = det["padded_box"]
            region = [x1 + ox, y1 + oy, x2 + ox, y2 + oy]
            rgb = frame[region[1] : region[3], region[0] : region[2]]
            lib = resize_image(rgb, config.img_height, config.img_width, image_color_mode="rgb", keep_aspect_ratio=False, interpolation_method="linear")
            if not np.array_equal(cv2.resize(rgb, dsize, interpolation=cv2.INTER_LINEAR), lib):
                raise SystemExit("record: fast-plate-ocr resize is not cv2.resize INTER_LINEAR")
            if (rgb.shape[1], rgb.shape[0]) != dsize:
                verify_order(log, "ocr_plate", rgb, partial(stages.alpr.ocr.predict, np.ascontiguousarray(rgb[..., ::-1])))
                log.add("ocr_plate", "plate", image, frame, region, dsize)


def text_box_region(quad: list[list[float]], origin: tuple[int, int], bounds: tuple[int, int]) -> list[int] | None:
    """Axis-aligned frame-coordinate box around a detected text quad (clipped to its input), or None if too thin."""
    xs, ys = [p[0] for p in quad], [p[1] for p in quad]
    x1, y1 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    x2, y2 = min(bounds[0], math.ceil(max(xs))), min(bounds[1], math.ceil(max(ys)))
    if x2 - x1 < MIN_REGION_SIDE or y2 - y1 < MIN_REGION_SIDE:
        return None
    return [x1 + origin[0], y1 + origin[1], x2 + origin[0], y2 + origin[1]]


def text_stages(log: ResizeLog, stages: Stages, image: str, frame: np.ndarray, rapid: dict[str, Any], vehicle_boxes: list[list[int]]) -> None:
    """RapidOCR Rec and Cls resizes for a deterministic sample of the detected text boxes (first pass only)."""
    rec, cls = stages.rapid.text_rec, stages.rapid.text_cls
    inputs = [(rapid["full"], (0, 0)), *((scan, (box[0], box[1])) for scan, box in zip(rapid["vehicles"], vehicle_boxes, strict=True))]
    for scan, origin in inputs:
        for quad in scan["raw"]["boxes"]:
            log.quads_seen += 1
            region = text_box_region(quad, origin, (scan["width"], scan["height"])) if (log.quads_seen - 1) % QUAD_STRIDE == 0 else None
            if region is None:
                continue
            rgb = frame[region[1] : region[3], region[0] : region[2]]
            height, width = rgb.shape[:2]
            ceil_w = math.ceil(REC_HEIGHT * (width / float(height)))
            max_ratio = max(rec.rec_image_shape[2] / rec.rec_image_shape[1], width / float(height))
            rec_w = min(ceil_w, int(REC_HEIGHT * max_ratio))
            cls_w = min(ceil_w, CLS_MAX_WIDTH)
            for stage, dsize, lib in (
                ("rec_h48", (rec_w, REC_HEIGHT), rec.resize_norm_img(rgb, max_ratio)),
                ("cls_h48", (cls_w, REC_HEIGHT), cls.resize_norm_img(rgb)),
            ):
                if not np.array_equal(normalised(cv2.resize(rgb, dsize)), lib[:, :, : dsize[0]]):
                    raise SystemExit(f"record: RapidOCR {stage} resize is not cv2.resize to {dsize}")
                if dsize != (width, height):
                    log.add(stage, "text", image, frame, region, dsize)


def record_resize_real(log: ResizeLog, stages: Stages, key: str, img: Image.Image, vehicles: list[Any], fast: dict[str, Any], rapid: dict[str, Any]) -> None:
    """All real-size resize cases of one frame; the frame is the decoded RGB image, regions are in its coordinates."""
    if cv2.getNumThreads() != 1:
        raise SystemExit(f"record: cv2 runs with {cv2.getNumThreads()} threads, expected 1")
    frame = np.asarray(img)
    boxes = [box_list(v.box) or [] for v in vehicles]
    whole_input_stages(log, stages, "frame", key, frame, [0, 0, img.width, img.height])
    for vehicle, box in zip(vehicles, boxes, strict=True):
        if not np.array_equal(np.asarray(vehicle.crop), frame[box[1] : box[3], box[0] : box[2]]):
            raise SystemExit("record: a vehicle crop is not the frame region at its box")
        whole_input_stages(log, stages, "vehicle", key, frame, box)
    plate_stages(log, stages, key, frame, fast, boxes)
    text_stages(log, stages, key, frame, rapid, boxes)


# ---------------------------------------------------------- models, decode, fixture


def onnx_io(path: Path) -> dict[str, Any]:
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    describe = [{"name": n.name, "type": n.type, "shape": list(n.shape)} for n in (*session.get_inputs(),)]
    outputs = [{"name": n.name, "type": n.type, "shape": list(n.shape)} for n in session.get_outputs()]
    return {"inputs": describe, "outputs": outputs}


def rapidocr_config(engine: Any, engine_name: str = "openvino") -> dict[str, Any]:
    from omegaconf import OmegaConf

    cfg = OmegaConf.to_container(engine.cfg, resolve=True, enum_to_str=True)
    if not isinstance(cfg, dict):
        raise SystemExit("record: rapidocr config is not a mapping")
    sections = {name: dict(cfg[name]) for name in ("Global", "Det", "Cls", "Rec")}
    for section in sections.values():
        for private in ("model_root_dir", "engine_cfg", "font_path"):
            section.pop(private, None)
    return {**sections, engine_name: cfg["EngineConfig"][engine_name], "use_cls": bool(cfg["Global"]["use_cls"])}


def build_ort_engine() -> Any:
    """RapidOCR with the production params except the engine: ONNX Runtime f32 on CPU for Det, Cls and Rec."""
    from rapidocr import EngineType, RapidOCR

    return RapidOCR(params={f"{part}.engine_type": EngineType.ONNXRUNTIME for part in ("Det", "Cls", "Rec")})


def engine_model_files(engine: Any) -> dict[str, tuple[str, Path]]:
    """Model file (name, path) each RapidOCR part loads: rapidocr resolves `model_root_dir/<name from its model table>`."""
    from rapidocr.inference_engine.base import FileInfo, InferSession

    files: dict[str, tuple[str, Path]] = {}
    for part in ("Det", "Cls", "Rec"):
        cfg = engine.cfg[part]
        if cfg.model_path is not None or cfg.model_dir is not None:
            raise SystemExit(f"record: {part} overrides the default model file")
        info = InferSession.get_model_url(
            FileInfo(engine_type=cfg.engine_type, ocr_version=cfg.ocr_version, task_type=cfg.task_type, lang_type=cfg.lang_type, model_type=cfg.model_type)
        )
        name = Path(str(info["model_dir"])).name
        files[part] = (name, Path(cfg.model_root_dir) / name)
    return files


def ort_engine_meta(stages: Stages, verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Prove the ORT engine loads the very model files the OpenVINO engine loads, and describe it for `_meta`."""
    by_file = {m["file"]: m for m in verified}
    production, ort = engine_model_files(stages.rapid), engine_model_files(stages.rapid_ort)
    if production != ort:
        raise SystemExit(f"record: ORT engine model files {ort} differ from the production engine's {production}")
    files: dict[str, dict[str, str]] = {}
    for part, (name, path) in ort.items():
        entry = by_file.get(name)
        if entry is None or sha256_file(path) != entry["sha256"]:
            raise SystemExit(f"record: {part} model {name} is not the manifest-verified file")
        files[part.lower()] = {"file": name, "sha256": entry["sha256"]}
    providers = {part: getattr(stages.rapid_ort, f"text_{part}").session.session.get_providers() for part in ("det", "cls", "rec")}
    if any(p != ["CPUExecutionProvider"] for p in providers.values()):
        raise SystemExit(f"record: ORT engine is not CPU-only: {providers}")
    return {
        "engine": "onnxruntime",
        "precision": "float32 (CPUExecutionProvider)",
        "onnxruntime": metadata.version("onnxruntime"),
        "model_files": files,
        "config": rapidocr_config(stages.rapid_ort, "onnxruntime"),
        "same_inputs_as": "rapidocr.json",
        "retry_divergences": stages.ort_retry_divergences,
    }


def models_doc(stages: Stages, verified: list[dict[str, Any]], src: Path) -> dict[str, Any]:
    from dataclasses import asdict

    by_name = {m["name"]: m for m in verified}
    files = [
        {k: v for k, v in m.items() if k != "path"} | {"onnx": onnx_io(m["path"]) if m["file"].endswith(".onnx") else None}
        for m in verified
    ]
    characters = list(stages.rapid.text_rec.postprocess_op.character)
    detector = stages.alpr.detector.detector
    ocr_model = stages.alpr.ocr.ocr_model
    yolo_dir = Path("yolo26n_openvino_model")
    return {
        "rapidocr": {
            "config": rapidocr_config(stages.rapid),
            "engine": "openvino",
            "rec_character_count": len(characters),
            "rec_character_sha256": sha256_bytes("\n".join(characters).encode("utf-8")),
            "rec_characters_file": "rapidocr_rec_chars.json",
            "model_files": [by_name[n]["file"] for n in ("rapidocr_det", "rapidocr_cls", "rapidocr_rec")],
        },
        "fast_alpr": {
            "detector": {
                "model": "yolo-v9-s-608-license-plate-end2end",
                "conf_thresh": detector.conf_thresh,
                "img_size": list(detector.img_size),
                "input_name": detector.input_name,
                "output_name": detector.output_name,
                "batch_size": detector.batch_size,
                "class_labels": {str(k): v for k, v in dict(detector.class_labels).items()},
                "providers": stages.alpr.detector.detector.model.get_providers(),
            },
            "ocr": {"model": "cct-xs-v2-global-model", "plate_config": asdict(ocr_model.config)},
            "padding": {"pad_x_pct": 0.15, "pad_y_pct": 0.10, "min_px": 10, "min_py": 5},
        },
        "yolo26n": {
            "openvino_ir_files": {p.name: sha256_file(yolo_dir / p.name) for p in sorted(yolo_dir.iterdir()) if p.is_file()},
            "onnx": onnx_io(src / "models" / "yolo26n.onnx"),
            "imgsz": stages.constants.DEFAULT_YOLO_IMGSZ,
            "conf_floor": min(stages.constants.VEHICLE_CONF_THRESH, stages.constants.HUMAN_CONF_THRESH),
            "agnostic_nms": stages.constants.YOLO_AGNOSTIC_NMS,
        },
        "files": files,
    }


def exif6_fixture(writer: Writer) -> None:
    from app.services.image_processing import decode_image

    base = Image.fromarray(synth(48, 32, 3, 7000))
    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = 6
    buffer = io.BytesIO()
    base.save(buffer, format="JPEG", quality=90, exif=exif.tobytes())
    data = buffer.getvalue()
    oriented = decode_image(data)
    writer.binary("fixtures/exif6.jpg", data)
    writer.json(
        "fixtures/exif6.json",
        {
            "file_sha256": sha256_bytes(data),
            "stored_width": base.width,
            "stored_height": base.height,
            "exif_orientation": 6,
            "oriented_width": oriented.width,
            "oriented_height": oriented.height,
            "oriented_rgb_sha256": sha256_bytes(np.asarray(oriented).tobytes()),
            "oriented_rgb_mean": np.asarray(oriented, dtype=np.float64).reshape(-1, 3).mean(axis=0).tolist(),
        },
    )


def decode_record(data: bytes) -> dict[str, Any]:
    from app.services.image_processing import decode_image

    img = decode_image(data)
    with Image.open(io.BytesIO(data)) as raw:
        orientation = raw.getexif().get(EXIF_ORIENTATION_TAG)
    pixels = np.asarray(img)
    return {
        "file_sha256": sha256_bytes(data),
        "exif_orientation": orientation,
        "width": img.width,
        "height": img.height,
        "mean_rgb": pixels.reshape(-1, 3).mean(axis=0, dtype=np.float64).tolist(),
        "rgb_sha256": sha256_bytes(pixels.tobytes()),
    }


# ------------------------------------------------------------------------- driver

README = """\
# Golden oracles recorded from the Python argus

Generated by `tools/oracle/record_argus.py` (run through `docker/oracle-run.sh argus-record`
in the arm64 oracle image, network off). Do not edit by hand. Every JSON file is pretty,
key-sorted, floats rounded to 6 dp, with a top-level `_meta` (package versions, sha256 of
the recorder script, git tree shas of app/ and tests/); tests must ignore `_meta`. A
re-record with unchanged app/, tests/ and recorder is byte-identical. The goldens are
specific to the arm64 oracle container: other hosts differ by about 1e-6 in confidences
and 1-2 px in YOLO boxes, so compare with tolerances. Box coordinates are pixels in the oriented RGB image the
service sees; crop-scoped records use crop-local coordinates plus the crop `box` in frame
coordinates. Image keys are `N.jpg` for tests/images/N.jpg, N = 1..57.

- `recognize/N.json`: the `/recognize` 200 body for image N via FastAPI TestClient, `execution_time_ms` removed: `{human_count, results:[{plate, vehicle_box|null}]}`.
- `detections.json`: `images[N.jpg] = {width, height, raw:[{cls, conf, xyxy}], vehicles:[{type, box}], human_count}`; `raw` is ultralytics post-NMS output in order (conf >= 0.30, agnostic NMS, imgsz 640); `vehicles` is parse_detections in final order.
- `fast_alpr.json`: `images[N.jpg] = {width, height, full, vehicles:[{type, box, ...}]}`; `full` and each vehicle entry hold `detections:[{box, conf, padded_box, ocr:{text, char_confs, mean_conf, resolved}|null}]` and `plates` (run_fast_alpr result); detector input is BGR.
- `rapidocr.json`: `images[N.jpg] = {width, height, full, vehicles}`; each input has `raw:{boxes (quads), txts, scores}`, `tokens` (OCRToken after run_rapidocr_inference, sorted by cy), `extract` (extract_plates), `retry` (same shape for the enhance_contrast variant, only when `extract` had no plate, else null) and `recognize` (PlateRecognizer.recognize result); vehicle entries also carry the crop `box`.
- `rapidocr_ort.json`: same schema and keys as `rapidocr.json`, recorded with RapidOCR on ONNX Runtime f32 (CPUExecutionProvider) instead of the production OpenVINO engine (which runs fp16 on ARM and is not reachable from `ort`). The very same three model files (checked by name and sha256 against the manifest and against the OpenVINO engine), the same params otherwise, and the same 127 inputs: 57 frames, 59 vehicle crops and, wherever the OpenVINO record has a `retry`, the same enhance_contrast retry (11). `_meta` also carries `engine`, `model_files`, the resolved `config`, and `retry_divergences` (cascade retries ORT needed that OpenVINO did not, or the reverse; 0 means identical control flow). Judge ports of the RapidOCR models against this file, and the whole pipeline against `rapidocr.json` / `recognize/`.
- `plate_rules_corpus.json`: `rows[{input, source, alnum_upper, parse_plate_info, normalize_candidate_strings, resolve_plate_from_text, is_decal_word, is_decal_word_alnum, is_phone_number, is_phone_number_alnum}]`; `source` is edge, test, ocr, synthetic or mutation; the `_alnum` flags apply the check to `alnum_upper(input)`.
- `imgops/resize.json`: cv2.resize cases `{interp: linear|cubic, params:{dsize}|{fx,fy}, src, out}`; arrays are `{c, h, w, data}` (flat row-major uint8).
- `imgops/resize_real.json`: cv2.resize at the sizes and channel counts the pipeline really uses, on real regions of the decoded (PIL, EXIF-transposed, RGB) frames. `sources[{id, kind, image, region [x1,y1,x2,y2] in frame pixels, size, rgb_sha256, green_sha256, src_png?}]` (kind: frame, vehicle, plate, text) and `cases[{stage, src, ch, interp, dsize [w,h], dir, out_sha256, out_png?, fx?}]`; `stages[name] = {order, how}`. To replay a case: decode the image, cut `region`, check `rgb_sha256`, build the source (3 channels: the region in the stage's `order`, `rgb` as cut or `bgr` with the channels reversed, which is what production hands cv2 and matters because cv2 5.1 aarch64 does not give the same result for a channel-permuted copy of the same pixels; 1 channel: the G plane, `green_sha256`, so resize is isolated from cvtColor), `cv2.resize(src, dsize, interpolation)` with `linear` = INTER_LINEAR and `cubic` = INTER_CUBIC, and compare the sha256 of the output bytes (row-major, channel-interleaved) with `out_sha256`. `enhance_scale` cases are called with `fx = fy = float(fx)` (a repr string, exact) and `dsize` is the size cv2 produced. `dir` is up, down or mixed against the source size (cases that would not resize are not recorded). Single thread: every cv2 output in these goldens was computed with `cv2.setNumThreads(0)` (cv2 then reports one thread, as in production Python, where importing ultralytics does the same). Replay with `cv2.setNumThreads(0)` or `1` first: under cv2's default multi-threading, 1-channel INTER_LINEAR upscales differ (hundreds of mismatches in a replay). Sources of `rec_h48` and `cls_h48` are axis-aligned boxes (the bounding box of each detected quad); production resizes warpPerspective crops, so these cases check the resize arithmetic at real sizes, not the exact production pixels. In a production batch a crop that is not the widest can come out 1 px wider than recorded (the cap `int(48*max_wh_ratio)` is per batch, the recorded one per box; ceil vs int). `det_preprocess` (RapidOCR `resize_image_within_bounds`, only for a side above 2000 or below 30) is recorded for the inputs where it changes the size; when it fires, Det works on the resized image and `det_limit` records nothing for that input. A few cases per stage also keep the output (`out_png`) and the source region (`src_png`) as PNG for diagnosis. `stages` documents how each stage's dsize is derived; the recorder checks each against the library function it models (ultralytics LetterBox, open-image-models letterbox, fast-plate-ocr resize_image, RapidOCR Det/Rec/Cls resize, enhance_contrast). Both interpolations are recorded for every stage and both channel counts, although production uses linear everywhere but `enhance_scale`.
- `imgops/clahe.json`: `createCLAHE(2.5, (8, 8)).apply` on gray arrays `{src, out}`.
- `imgops/filters.json`: `blackhat_rect` (MORPH_RECT, ksize), `subtract`, `gaussian_blur` (sigma 1, ksize 0), `add_weighted` (1.3 / -0.3 / 0), `cvt_color` cases, each with input and output arrays.
- `imgops/enhance_trace.json`: enhance_contrast on a 32x24 synthetic image with every intermediate array (resize, gray, clahe, blackhat, subtract, blur, sharpen, output).
- `imgops/enhance_crops.json` with `enhance_K_in.png` / `enhance_K_out.png` (K = 0..4): enhance_contrast on five real padded plate crops (source image, padded_box, sizes, RGB sha256s).
- `models.json`: rapidocr resolved config (use_cls true, Det/Cls/Rec params, openvino threads), Fast-ALPR detector and OCR plate config, YOLO26n IR hashes and onnx I/O, and every third-party model file (name, file, url, sha256, tofu, published hash, onnx inputs/outputs).
- `rapidocr_rec_chars.json`: the PP-OCRv6 recognition character list in decoder index order (blank first, space last) with count and sha256.
- `decode.json`: `images[N.jpg] = {file_sha256, exif_orientation, width, height, mean_rgb, rgb_sha256}` for the PIL-decoded, EXIF-transposed RGB image.
- `fixtures/exif6.jpg` and `fixtures/exif6.json`: synthetic JPEG with EXIF orientation 6 and the oriented size, mean and sha256 Python produces.
"""


def run(args: argparse.Namespace) -> int:
    # Production Python imports ultralytics, which sets cv2 to a single thread; do it explicitly so every cv2 output
    # in the goldens is single-thread (1-channel INTER_LINEAR upscales differ under cv2's multi-threading).
    cv2.setNumThreads(0)
    if cv2.getNumThreads() != 1:
        raise SystemExit(f"record: cv2 runs with {cv2.getNumThreads()} threads, expected 1")
    src = Path(args.src)
    sys.path.insert(0, str(src))
    verified = verify_models(Path(args.manifest), Path(args.scratch))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clear_dir(out)
    writer = Writer(out, package_meta())
    resize_log = ResizeLog(writer)

    from fastapi.testclient import TestClient

    from app.core.logging import logger
    from app.server import app

    logger.remove()
    with TestClient(app) as client:
        stages = Stages()
        records = record_images(writer, client, stages, resize_log, src / "tests" / "images", args.limit)
    write_images_json(writer, records, ort_engine_meta(stages, verified))
    missing = sorted({"letterbox640", "letterbox608", "det_limit", "det_preprocess", "ocr_plate"} - resize_log.order_verified)
    if missing and args.limit is None:
        raise SystemExit(f"record: channel order of {missing} was never verified against production")
    writer.json("imgops/resize_real.json", resize_log.document(), limit=ROW_INLINE_MAX_CHARS)
    inputs = corpus_inputs(src / "tests", stages.ocr_texts)
    rows = [corpus_row(text, source) for text, source in inputs.items()]
    if len(rows) < 3000 and args.limit is None:
        raise SystemExit(f"record: corpus has only {len(rows)} rows")
    writer.json("plate_rules_corpus.json", {"rows": rows}, limit=ROW_INLINE_MAX_CHARS)
    write_imgops(writer, stages.plate_crops, strict=args.limit is None)
    exif6_fixture(writer)
    write_models(writer, stages, verified, src)
    writer.text("README.md", README)
    print("record: files written per top-level entry:", dict(sorted(writer.counts.items())))
    print(f"record: corpus rows {len(rows)}, images {len(records['decode'])}")
    print(f"record: resize_real {len(resize_log.sources)} sources, {len(resize_log.cases)} cases; ORT retry divergences {stages.ort_retry_divergences}")
    return 0


def record_images(writer: Writer, client: Any, stages: Stages, resize_log: ResizeLog, images_dir: Path, limit: int | None) -> dict[str, dict[str, Any]]:
    from app.services.image_processing import decode_image

    records: dict[str, dict[str, Any]] = {k: {} for k in ("detections", "fast_alpr", "rapidocr", "rapidocr_ort", "decode")}
    numbers = range(1, (limit or IMAGE_COUNT) + 1)
    for n in numbers:
        data = (images_dir / f"{n}.jpg").read_bytes()
        key = f"{n}.jpg"
        response = client.post("/recognize", files={"file": (key, data, "image/jpeg")})
        if response.status_code != 200:
            raise SystemExit(f"record: /recognize returned {response.status_code} for {key}")
        body = strip_timing(response.json())
        writer.json(f"recognize/{n}.json", body, {"image": key, "status_code": 200})
        stages.current_image = n
        img = decode_image(data)
        records["decode"][key] = decode_record(data)
        records["detections"][key], vehicles = stages.detections(img)
        records["fast_alpr"][key] = stages.fast_alpr(img, vehicles)
        records["rapidocr"][key] = stages.rapidocr(img, vehicles)
        records["rapidocr_ort"][key] = stages.rapidocr_ort(img, vehicles, records["rapidocr"][key])
        record_resize_real(resize_log, stages, key, img, vehicles, records["fast_alpr"][key], records["rapidocr"][key])
        check_consistency(key, body, records["fast_alpr"][key], records["rapidocr"][key])
        print(f"record: image {n}: {len(vehicles)} vehicles, plates {[r['plate'] for r in body['results']]}", flush=True)
    return records


def check_consistency(key: str, body: dict[str, Any], fast: dict[str, Any], rapid: dict[str, Any]) -> None:
    """Every plate the HTTP cascade returned must appear in the stage records (guards recorder drift)."""
    known: set[str] = set(fast["full"]["plates"])
    known.update(p for v in fast["vehicles"] for p in v["plates"])
    for scan in (rapid["full"], *rapid["vehicles"]):
        known.update(r["plate"] for r in scan["recognize"])
    missing = [r["plate"] for r in body["results"] if r["plate"] not in known]
    if missing:
        raise SystemExit(f"record: {key}: /recognize plates {missing} are not in the recorded stages")


def write_images_json(writer: Writer, records: dict[str, dict[str, Any]], ort_meta: dict[str, Any]) -> None:
    writer.json("detections.json", {"images": records["detections"], "params": {"imgsz": 640, "conf": 0.30, "agnostic_nms": True, "vehicle_conf": 0.35, "human_conf": 0.30}})
    writer.json("fast_alpr.json", {"images": records["fast_alpr"]})
    writer.json("rapidocr.json", {"images": records["rapidocr"]})
    writer.json("rapidocr_ort.json", {"images": records["rapidocr_ort"]}, ort_meta)
    writer.json("decode.json", {"images": records["decode"]})


def write_models(writer: Writer, stages: Stages, verified: list[dict[str, Any]], src: Path) -> None:
    doc = models_doc(stages, verified, src)
    characters = list(stages.rapid.text_rec.postprocess_op.character)
    writer.json("models.json", doc)
    writer.json("rapidocr_rec_chars.json", {"count": len(characters), "sha256": doc["rapidocr"]["rec_character_sha256"], "chars": characters})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None, help="record only images 1..N (development)")
    return run(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
