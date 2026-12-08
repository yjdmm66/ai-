"""Fail-closed decision for a single OCR-aligned text line."""

from dataclasses import dataclass
import unicodedata


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    index: int | None = None


def comparable(text: str) -> str:
    # Keep internal spaces, punctuation, and case in the user's specification.
    return unicodedata.normalize("NFC", text.strip())


def decide(expected: str, first: str | None, second: str | None = None,
           *, confidence: float = 0.0, reliable_region: bool = False) -> Decision:
    expected = comparable(expected)
    first = comparable(first) if first else None
    second = comparable(second) if second else None
    if not expected or not first:
        return Decision("review", "missing_transcript")
    if first == expected:
        return Decision("keep", "initial_match")
    if second == expected:
        return Decision("keep", "verification_matches_original")
    if not second or first != second:
        return Decision("review", "ocr_disagreement_or_missing_read")
    if not reliable_region or confidence < 0.90:
        return Decision("review", "unreliable_verification")
    if len(first) != len(expected):
        return Decision("review", "unreliable_character_alignment")
    changed = [index for index, (actual, wanted) in enumerate(zip(first, expected))
               if actual != wanted]
    if len(changed) != 1:
        return Decision("review", "multiple_differences")
    return Decision("repair", "confirmed_single_character_error", changed[0])
