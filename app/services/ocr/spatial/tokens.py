"""Token filtering, cleaning, and text normalization."""

from dataclasses import replace

from app.schemas import OCRToken
from app.services.plate_rules import alnum_upper, is_decal_word


def clean_and_filter_tokens(raw_items: list[OCRToken]) -> list[OCRToken]:
    """Reduce every OCR text, and each word of it, to plate characters; drop decals and repeats."""
    clean_tokens: list[OCRToken] = []
    seen: set[str] = set()
    for tok in raw_items:
        for i, chunk in enumerate([tok.text, *tok.text.split()]):
            c = alnum_upper(chunk)
            if len(c) >= 2 and not is_decal_word(c) and c not in seen:
                seen.add(c)
                clean_tokens.append(replace(tok, text=c, is_piece=i > 0))
    return clean_tokens
