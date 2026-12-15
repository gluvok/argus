"""Phase 1 (network ON): download the pinned upstream yolo26n.pt into a scratch dir.

Usage: prefetch_yolo26n.py MANIFEST SCRATCH_DIR

Streams the manifest's `yolo26n.pt` upstream URL (https, version-pinned tag)
into SCRATCH_DIR, then prints its sha256. When the manifest entry has
`tofu = false` the download is verified against the recorded hash and the
script exits non-zero on mismatch. When `tofu = true` the hash is only printed
so the operator can record it on first fetch.
"""

# ruff: noqa: T201 (CLI tool: stdout is the report)

import hashlib
import sys
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

UPSTREAM_NAME = "yolo26n.pt"
MAX_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
TIMEOUT_SECONDS = 60


def load_upstream(manifest_path: Path) -> dict[str, object]:
    with manifest_path.open("rb") as handle:
        manifest = tomllib.load(handle)
    for entry in manifest.get("upstream", []):
        if entry.get("name") == UPSTREAM_NAME:
            return entry
    raise SystemExit(
        f"prefetch: no [[upstream]] named {UPSTREAM_NAME!r} in {manifest_path}"
    )


def download(url: str, dest: Path) -> str:
    if urllib.parse.urlparse(url).scheme != "https":
        raise SystemExit("prefetch: upstream url must be https")
    digest = hashlib.sha256()
    total = 0
    with (
        urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response,
        dest.open("wb") as out,
    ):
        while chunk := response.read(CHUNK_BYTES):
            total += len(chunk)
            if total > MAX_BYTES:
                raise SystemExit(
                    f"prefetch: download exceeds {MAX_BYTES} bytes, aborting"
                )
            digest.update(chunk)
            out.write(chunk)
    return digest.hexdigest()


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    manifest_path, scratch = Path(argv[1]), Path(argv[2])
    if not scratch.is_dir():
        print(f"prefetch: scratch dir {scratch} does not exist", file=sys.stderr)
        return 2
    entry = load_upstream(manifest_path)
    url, expected, tofu = str(entry["url"]), str(entry["sha256"]), bool(entry["tofu"])
    dest = scratch / UPSTREAM_NAME
    actual = download(url, dest)
    print(f"url      : {url}")
    print(f"sha256   : {actual}")
    print(f"expected : {expected or '(none)'}")
    print(f"tofu     : {str(tofu).lower()}")
    if not tofu and actual != expected:
        dest.unlink(missing_ok=True)
        print(
            "prefetch: sha256 MISMATCH against upstream-published hash, file removed",
            file=sys.stderr,
        )
        return 1
    if tofu:
        print("prefetch: tofu=true, record the sha256 above in models/manifest.toml")
    else:
        print("prefetch: sha256 matches upstream-published hash")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
