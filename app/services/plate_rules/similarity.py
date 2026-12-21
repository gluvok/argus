"""Edit distance between plate strings, for cross-engine agreement and near-duplicate merging."""


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance: insertions, deletions and substitutions each cost 1."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_near_duplicate(a: str, b: str, max_edits: int = 2) -> bool:
    """True when two plates are one plate read twice: same state, at most max_edits apart.

    Plates that differ only in the 4-digit number are never duplicates: fleet trucks carry consecutive numbers.
    """
    if a == b:
        return True
    if a[:2] != b[:2] or a[:-4] == b[:-4]:
        return False
    return edit_distance(a, b) <= max_edits
