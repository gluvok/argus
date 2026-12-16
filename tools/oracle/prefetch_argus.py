"""Phase 1 (network ON): download the Fast-ALPR and RapidOCR model files into a scratch dir.

Usage: prefetch_argus.py MANIFEST SCRATCH_DIR [--allow-unlisted]

Each third-party library downloads its own files, exactly as the production
engines do on first use, but into SCRATCH_DIR (HOME must point at
SCRATCH_DIR/home so the Fast-ALPR caches land there):

  SCRATCH_DIR/home/.cache/open-image-models/<model>/<file>   detector onnx
  SCRATCH_DIR/home/.cache/fast-plate-ocr/<model>/<file>      OCR onnx + plate config yaml
  SCRATCH_DIR/rapidocr/<file>                                RapidOCR det/cls/rec onnx

For every file it prints the source URL, sha256 and the upstream-published hash
(GitHub release asset digest, or the SHA256 in rapidocr's default_models.yaml),
checks the file against the manifest entry with the same file name, and writes
SCRATCH_DIR/argus_prefetch.json for the record phase. Exit status is non-zero on
any manifest mismatch, a published hash that disagrees, or a `tofu = false`
entry with no published hash. Files missing from the manifest also fail unless
--allow-unlisted is given (used once to learn the hashes of a new model).
"""

# ruff: noqa: T201 (CLI tool: stdout is the report)

import hashlib
import json
import logging
import re
import sys
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DETECTOR_MODEL = "yolo-v9-s-608-license-plate-end2end"
OCR_MODEL = "cct-xs-v2-global-model"
MAX_FILE_BYTES = 256 * 1024 * 1024
HASH_CHUNK_BYTES = 1024 * 1024
API_TIMEOUT_SECONDS = 30
API_MAX_BYTES = 8 * 1024 * 1024
GITHUB_RELEASE_URL = re.compile(
    r"^https://github\.com/([\w.-]+)/([\w.-]+)/releases/download/([\w.-]+)/([\w.-]+)$"
)
DOWNLOAD_LOG = re.compile(r"Initiating download: (https://\S+)")


@dataclass(frozen=True)
class Fetched:
    path: Path
    url: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_fast_alpr(scratch: Path) -> list[Fetched]:
    from fast_plate_ocr.inference import hub as ocr_hub
    from open_image_models.detection.core import hub as det_hub

    home = Path.home().resolve()
    if scratch not in home.parents:
        raise SystemExit(f"prefetch: HOME {home} is not under scratch {scratch}")
    detector_path = det_hub.download_model(DETECTOR_MODEL, force_download=True)
    ocr_path, config_path = ocr_hub.download_model(OCR_MODEL, force_download=True)
    ocr_url, config_url = ocr_hub.AVAILABLE_ONNX_MODELS[OCR_MODEL]
    return [
        Fetched(detector_path, det_hub.DETECTION_MODELS[DETECTOR_MODEL].url),
        Fetched(ocr_path, ocr_url),
        Fetched(config_path, config_url),
    ]


class _UrlCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if match := DOWNLOAD_LOG.search(record.getMessage()):
            self.urls.append(match.group(1))


def hash_before_parse(published: dict[str, str]) -> None:
    """Make rapidocr check each download against its published sha256 before it parses the file."""
    from rapidocr.utils.download_file import DownloadFile

    original = DownloadFile.run

    def run(input_params: Any) -> None:
        original(input_params)
        expected = published.get(str(input_params.file_url))
        path = Path(input_params.save_path)
        if expected is not None and sha256_of(path) != expected:
            path.unlink(missing_ok=True)
            raise SystemExit(f"prefetch: {path.name} does not match its published sha256; removed before parsing")

    DownloadFile.run = staticmethod(run)  # ty: ignore[invalid-assignment]


def fetch_rapidocr(scratch: Path) -> list[Fetched]:
    """Load Det, Cls and Rec of the production config (OpenVINO, defaults) from an empty dir."""
    from rapidocr import EngineType, RapidOCR

    hash_before_parse(rapidocr_published_hashes())

    root = scratch / "rapidocr"
    for stale in root.glob("*.onnx"):
        stale.unlink()
    capture = _UrlCapture()
    logging.getLogger("RapidOCR").addHandler(capture)
    engine = RapidOCR(
        params={
            "Det.engine_type": EngineType.OPENVINO,
            "Cls.engine_type": EngineType.OPENVINO,
            "Rec.engine_type": EngineType.OPENVINO,
            "EngineConfig.openvino.inference_num_threads": 4,
            "Global.model_root_dir": str(root),
        }
    )
    engine._load_det_model()
    engine._load_cls_model()
    engine._load_rec_model()
    files = sorted(root.glob("*.onnx"))
    if len(files) != len(capture.urls) or len(files) != 3:
        raise SystemExit(f"prefetch: rapidocr fetched {len(files)} files, {len(capture.urls)} urls")
    by_name = {url.rsplit("/", 1)[-1]: url for url in capture.urls}
    return [Fetched(path, by_name[path.name]) for path in files]


def rapidocr_published_hashes() -> dict[str, str]:
    import rapidocr

    config = Path(rapidocr.__file__).parent / "default_models.yaml"
    table = yaml.safe_load(config.read_text(encoding="utf-8"))
    found: dict[str, str] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "model_dir" in node and "SHA256" in node:
                found[str(node["model_dir"])] = str(node["SHA256"]).lower()
            for child in node.values():
                walk(child)

    walk(table)
    return found


def github_digest(url: str) -> str | None:
    """sha256 the GitHub releases API publishes for the asset behind `url`, if any."""
    match = GITHUB_RELEASE_URL.match(url)
    if match is None:
        return None
    owner, repo, tag, name = match.groups()
    api = f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}"
    request = urllib.request.Request(api, headers={"User-Agent": "oracle-prefetch"})
    with urllib.request.urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
        release = json.loads(response.read(API_MAX_BYTES))
    for asset in release.get("assets", []):
        digest = asset.get("digest")
        if asset.get("name") == name and isinstance(digest, str) and digest.startswith("sha256:"):
            return digest.removeprefix("sha256:").lower()
    return None


def published_hash(url: str, rapidocr_hashes: dict[str, str]) -> tuple[str | None, str]:
    if url in rapidocr_hashes:
        return rapidocr_hashes[url], "rapidocr default_models.yaml"
    digest = github_digest(url)
    return (digest, "GitHub release digest") if digest else (None, "none")


def check_entry(row: dict[str, Any], entry: dict[str, Any] | None, allow_unlisted: bool) -> list[str]:
    problems: list[str] = []
    if not str(row["url"]).startswith("https://"):
        problems.append("url is not https")
    if row["size"] > MAX_FILE_BYTES:
        problems.append(f"file exceeds {MAX_FILE_BYTES} bytes")
    published = row["published_sha256"]
    if published is not None and published != row["sha256"]:
        problems.append("downloaded sha256 differs from the upstream-published hash")
    if entry is None:
        if not allow_unlisted:
            problems.append("no [[model]] entry with this file name in the manifest")
        return problems
    row["manifest_name"] = entry["name"]
    row["tofu"] = bool(entry["tofu"])
    if entry["sha256"] != row["sha256"]:
        problems.append("downloaded sha256 differs from the manifest")
    if entry["url"] != row["url"]:
        problems.append("library url differs from the manifest url")
    if not entry["tofu"] and published is None:
        problems.append("manifest says tofu = false but upstream publishes no hash")
    return problems


def main(argv: list[str]) -> int:
    allow_unlisted = "--allow-unlisted" in argv
    args = [a for a in argv[1:] if a != "--allow-unlisted"]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    manifest_path, scratch = Path(args[0]), Path(args[1]).resolve()
    if not scratch.is_dir():
        print(f"prefetch: scratch dir {scratch} does not exist", file=sys.stderr)
        return 2
    with manifest_path.open("rb") as handle:
        entries = {str(m["file"]): m for m in tomllib.load(handle).get("model", [])}

    fetched = [*fetch_fast_alpr(scratch), *fetch_rapidocr(scratch)]
    rapidocr_hashes = rapidocr_published_hashes()
    rows: list[dict[str, Any]] = []
    failed = False
    for item in fetched:
        published, source = published_hash(item.url, rapidocr_hashes)
        row: dict[str, Any] = {
            "file": item.path.name,
            "path": item.path.relative_to(scratch).as_posix(),
            "url": item.url,
            "sha256": sha256_of(item.path),
            "size": item.path.stat().st_size,
            "published_sha256": published,
            "published_source": source,
            "manifest_name": None,
            "tofu": None,
        }
        problems = check_entry(row, entries.get(item.path.name), allow_unlisted)
        rows.append(row)
        print(f"file      : {row['file']} ({row['size']} bytes)")
        print(f"url       : {row['url']}")
        print(f"sha256    : {row['sha256']}")
        print(f"published : {published or '(none)'} [{source}]")
        print(f"manifest  : {row['manifest_name'] or '(not listed)'}, tofu={row['tofu']}")
        for problem in problems:
            failed = True
            print(f"PROBLEM   : {problem}", file=sys.stderr)
        print()
    report = scratch / "argus_prefetch.json"
    report.write_text(json.dumps({"files": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"prefetch: wrote {report} ({len(rows)} files)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
