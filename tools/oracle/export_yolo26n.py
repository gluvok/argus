"""Phase 2 (network NONE): export yolo26n.pt to ONNX and prove it matches the OpenVINO IR.

Usage: export_yolo26n.py MANIFEST SCRATCH_DIR MODELS_DIR IR_DIR IMAGE

1. Verify SCRATCH_DIR/yolo26n.pt against the manifest sha256 BEFORE torch
   unpickles it (a .pt file is a pickle: a bad file means code execution).
2. Export to ONNX (static 640x640, no NMS, raw [1,84,8400] head).
3. Assert the ONNX input/output shapes.
4. Run ultralytics predict on IMAGE with the IR and with the ONNX file and
   require the same count, same classes, and every xyxy within 1 px.

Exits non-zero on any failure. Prints the sha256 of the ONNX file for the manifest.
"""

# ruff: noqa: T201 (CLI tool: stdout is the report)

import hashlib
import shutil
import sys
import tomllib
from pathlib import Path

import onnx
from ultralytics import YOLO
from ultralytics.engine.results import Results

UPSTREAM_NAME = "yolo26n.pt"
ONNX_NAME = "yolo26n.onnx"
IMGSZ = 640
INPUT_SHAPE = (1, 3, IMGSZ, IMGSZ)
OUTPUT_SHAPE = (1, 84, 8400)
CONF = 0.25
IOU = 0.7
MAX_PIXEL_DELTA = 1.0
CHUNK_BYTES = 1024 * 1024

type Detection = tuple[int, tuple[float, float, float, float], float]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def expected_pt_sha256(manifest_path: Path) -> str:
    with manifest_path.open("rb") as handle:
        manifest = tomllib.load(handle)
    for entry in manifest.get("upstream", []):
        if entry.get("name") == UPSTREAM_NAME and entry.get("sha256"):
            return str(entry["sha256"])
    raise SystemExit(
        f"export: no sha256 for [[upstream]] {UPSTREAM_NAME!r} in {manifest_path}"
    )


def verify_pt(pt_path: Path, expected: str) -> None:
    if not pt_path.is_file():
        raise SystemExit(f"export: {pt_path} missing, run the prefetch phase first")
    actual = sha256_of(pt_path)
    print(f"pt sha256  : {actual}")
    print(f"pt expected: {expected}")
    if actual != expected:
        raise SystemExit("export: yolo26n.pt sha256 MISMATCH, refusing to load it")


def export_onnx(pt_path: Path, models_dir: Path) -> Path:
    model = YOLO(str(pt_path))
    exported = Path(
        str(
            model.export(
                format="onnx",
                imgsz=IMGSZ,
                dynamic=False,
                # ultralytics 8.4.216: nms=None is the raw [1,84,8400] head with
                # external NMS (matches the IR). nms=False would instead keep the
                # NMS-free end2end head ([1,300,6]); end2end= is deprecated.
                nms=None,
                simplify=True,
            )
        )
    )
    target = models_dir / ONNX_NAME
    shutil.copyfile(exported, target)
    return target


def dims(value_info: onnx.ValueInfoProto) -> tuple[int, ...]:
    return tuple(d.dim_value for d in value_info.type.tensor_type.shape.dim)


def assert_shapes(onnx_path: Path) -> None:
    graph = onnx.load(str(onnx_path)).graph
    in_shape, out_shape = dims(graph.input[0]), dims(graph.output[0])
    print(f"onnx input : {graph.input[0].name} {in_shape}")
    print(f"onnx output: {graph.output[0].name} {out_shape}")
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise SystemExit("export: expected exactly one ONNX input and one output")
    if in_shape != INPUT_SHAPE or out_shape != OUTPUT_SHAPE:
        raise SystemExit(
            f"export: shape mismatch, want {INPUT_SHAPE} -> {OUTPUT_SHAPE}"
        )


def detect(model_path: Path, image: Path) -> list[Detection]:
    model = YOLO(str(model_path), task="detect")
    results = list(
        model.predict(str(image), imgsz=IMGSZ, conf=CONF, iou=IOU, verbose=False)
    )
    if len(results) != 1 or not isinstance(results[0], Results):
        raise SystemExit(f"export: unexpected predict output for {model_path}")
    boxes = results[0].boxes
    if boxes is None:
        return []
    found: list[Detection] = [
        (int(cls), (float(x1), float(y1), float(x2), float(y2)), float(conf))
        for cls, (x1, y1, x2, y2), conf in zip(
            boxes.cls.tolist(), boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True
        )
    ]
    return sorted(found, key=lambda det: (det[0], *det[1]))


def print_detections(label: str, detections: list[Detection]) -> None:
    print(f"{label}: {len(detections)} detections")
    for cls, (x1, y1, x2, y2), conf in detections:
        print(
            f"  cls={cls:2d} conf={conf:.4f} xyxy=({x1:.2f}, {y1:.2f}, {x2:.2f}, {y2:.2f})"
        )


def compare(ir: list[Detection], onnx_dets: list[Detection]) -> list[str]:
    if len(ir) != len(onnx_dets):
        return [f"count differs: ir={len(ir)} onnx={len(onnx_dets)}"]
    problems: list[str] = []
    for index, ((c_ir, box_ir, _), (c_onnx, box_onnx, _)) in enumerate(
        zip(ir, onnx_dets, strict=True)
    ):
        if c_ir != c_onnx:
            problems.append(f"#{index} class differs: ir={c_ir} onnx={c_onnx}")
        worst = max(abs(a - b) for a, b in zip(box_ir, box_onnx, strict=True))
        if worst > MAX_PIXEL_DELTA:
            problems.append(
                f"#{index} xyxy differs by {worst:.2f}px (> {MAX_PIXEL_DELTA}px)"
            )
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 6:
        print(__doc__, file=sys.stderr)
        return 2
    manifest, scratch, models_dir, ir_dir, image = (Path(arg) for arg in argv[1:])
    verify_pt(scratch / UPSTREAM_NAME, expected_pt_sha256(manifest))
    onnx_path = export_onnx(scratch / UPSTREAM_NAME, models_dir)
    assert_shapes(onnx_path)
    ir_dets, onnx_dets = detect(ir_dir, image), detect(onnx_path, image)
    print_detections("openvino IR", ir_dets)
    print_detections("onnx", onnx_dets)
    problems = compare(ir_dets, onnx_dets)
    for problem in problems:
        print(f"MISMATCH: {problem}", file=sys.stderr)
    print(f"onnx sha256: {sha256_of(onnx_path)}")
    if problems:
        return 1
    print("equivalence: OK (same count, same classes, all xyxy within 1 px)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
