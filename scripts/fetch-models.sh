#!/usr/bin/env bash
# Fetches the third-party models listed in models/manifest.toml.
#
# For every [[model]] with a non-empty url: the url must be https, the file is
# downloaded over TLS >= 1.2 to a temp file next to its destination, checked
# with sha256sum -c against the manifest, and renamed into place only if the
# check passes. Entries with an empty url (committed models) are skipped.
#
# Usage: scripts/fetch-models.sh   (destination: $ARGUS_MODELS_DIR or models/)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${REPO}/models/manifest.toml"
DEST="${ARGUS_MODELS_DIR:-${REPO}/models}"

sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c --quiet -
  else
    shasum -a 256 -c --quiet -
  fi
}

# name<TAB>file<TAB>url<TAB>sha256 for each [[model]] with a url.
entries="$(python3 -I - "$MANIFEST" <<'PY'
import sys
import tomllib

with open(sys.argv[1], "rb") as handle:
    manifest = tomllib.load(handle)
for model in manifest.get("model", []):
    url = model.get("url", "")
    if not url:
        continue
    fields = [model["name"], model["file"], url, model["sha256"]]
    if any(ch in field for field in fields for ch in "\t\r\n"):
        sys.exit(f"manifest entry {model['name']!r} contains a control character")
    print("\t".join(fields))
PY
)"

if [[ -z "$entries" ]]; then
  echo "fetch-models: no [[model]] entries with a url; nothing to fetch"
  exit 0
fi

mkdir -p "$DEST"
TMP_FILES=()
cleanup() {
  if [[ ${#TMP_FILES[@]} -gt 0 ]]; then
    rm -f "${TMP_FILES[@]}"
  fi
}
trap cleanup EXIT

while IFS=$'\t' read -r name file url sha256; do
  if [[ "$url" != https://* ]]; then
    echo "fetch-models: $name: refusing non-https url" >&2
    exit 1
  fi
  if [[ ! "$sha256" =~ ^[0-9a-fA-F]{64}$ ]]; then
    echo "fetch-models: $name: sha256 is not 64 hex digits" >&2
    exit 1
  fi
  if [[ "$file" == */* || "$file" == "." || "$file" == ".." || -z "$file" ]]; then
    echo "fetch-models: $name: file must be a plain file name" >&2
    exit 1
  fi

  tmp="$(mktemp "${DEST}/.${file}.XXXXXX")"
  TMP_FILES+=("$tmp")
  echo "fetch-models: $name <- $url"
  curl --proto '=https' --tlsv1.2 -fSL --retry 3 -o "$tmp" "$url"
  if ! printf '%s  %s\n' "$sha256" "$tmp" | sha256_check; then
    echo "fetch-models: $name: sha256 mismatch; not installed" >&2
    exit 1
  fi
  # mktemp creates 0600; a model must be readable by the unprivileged runtime user.
  chmod 0644 "$tmp"
  mv -f "$tmp" "${DEST}/${file}"
  echo "fetch-models: $name verified -> ${DEST}/${file}"
done <<<"$entries"
