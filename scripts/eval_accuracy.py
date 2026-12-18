"""Accuracy benchmark against tests/images/labels.csv (`uv run python scripts/eval_accuracy.py [--json out.json]`).

Images are keyed by a sha1 prefix so a renamed or swapped file fails loudly, and byte-identical
files are scored once. A label row with no plates means the image is out of scope (private car,
foreign or special plate) and the right answer is no plate at all.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from app.core.logging import logger
from app.services.pipeline import recognize_plate_image

LABELS = Path("tests/images/labels.csv")
_TIER_LINE = re.compile(r"Tier (\d) matched")


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def outcome(gold: list[str], pred: list[str]) -> str:
    if not gold:
        return "FALSE_ACCEPT" if pred else "TRUE_REJECT"
    if not pred:
        return "MISS"
    if pred[0] not in gold:
        return "WRONG"
    return "EXACT" if len(pred) == 1 else "EXACT+EXTRA"


def evaluate(labels: Path = LABELS) -> list[dict]:
    tier = {"n": 4}

    def sink(message: object) -> None:
        if m := _TIER_LINE.search(str(message)):
            tier["n"] = int(m.group(1))

    logger.remove()
    logger.add(sink, level="INFO", format="{message}")
    logger.add(sys.stderr, level="WARNING")  # keep engine failures visible: they only show as ERROR lines
    rows, seen = [], set()
    for r in csv.DictReader(labels.open()):
        path = labels.parent / r["file"]
        sha = hashlib.sha1(path.read_bytes()).hexdigest()[:10]
        if sha != r["sha1_10"]:
            raise SystemExit(f"{path}: sha1 {sha} does not match label {r['sha1_10']}")
        if sha in seen:
            continue
        seen.add(sha)
        tier["n"] = 4
        resp = recognize_plate_image(str(path), filename=r["file"])
        pred = [p.plate for p in resp.results]
        gold = [g for g in r["plates"].split("|") if g]
        rows.append({
            "file": r["file"], "scope": r["scope"], "gold": gold, "pred": pred,
            "tier": tier["n"] if pred else None, "outcome": outcome(gold, pred),
            "cer": levenshtein(pred[0] if pred else "", gold[0]) / len(gold[0]) if gold else None,
            "ms": resp.execution_time_ms,
        })
    return rows


def report(rows: list[dict]) -> None:
    pos = [r for r in rows if r["gold"]]
    neg = [r for r in rows if not r["gold"]]
    c = Counter(r["outcome"] for r in rows)
    top1 = c["EXACT"] + c["EXACT+EXTRA"]
    ms = sorted(r["ms"] for r in rows)
    print(f"{len(rows)} unique images: {len(pos)} in scope, {len(neg)} out of scope")
    print(f"  exact top-1      {top1}/{len(pos)}  (clean, no extras: {c['EXACT']})")
    print(f"  wrong / miss     {c['WRONG']} / {c['MISS']}")
    print(f"  mean CER top-1   {sum(r['cer'] for r in pos) / max(len(pos), 1):.3f}")
    print(f"  extra plates     {sum(1 for r in pos if len(r['pred']) > 1)} images")
    print(f"  out-of-scope     {c['FALSE_ACCEPT']} accepted, {c['TRUE_REJECT']} rejected")
    print(f"  latency (Mac)    p50 {ms[len(ms) // 2]:.0f} ms, mean {sum(ms) / len(ms):.0f} ms, max {ms[-1]:.0f} ms")
    print("Failures:")
    for r in rows:
        if r["outcome"] not in ("EXACT", "TRUE_REJECT"):
            print(f"  {r['file']:7} {r['scope']:10} tier={r['tier']} {r['outcome']:12} gold={r['gold']} pred={r['pred']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", type=Path, help="also write per-image results here")
    args = ap.parse_args()
    results = evaluate()
    report(results)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
