"""Text modality: Robocrystallographer descriptions of each structure.

We store two versions per structure:
    text           : the full description
    text_masked    : same text with chemical formulas and element names/symbols replaced by
                     placeholder tokens. Used in Module 1 to test whether structure<->text
                     alignment relies on the trivial shortcut of matching formulas.
"""

from __future__ import annotations

import re

from pymatgen.core import Element, Structure

_ELEMENTS = [e for e in Element]
# Longest first so "Cl" is matched before "C" etc.
_SYMBOLS = sorted((e.symbol for e in _ELEMENTS), key=len, reverse=True)
_NAMES = sorted((e.long_name for e in _ELEMENTS), key=len, reverse=True)

# A formula-like token: >=1 element symbol with optional counts/charges, e.g. Li6PS5Cl, Li(1+).
_FORMULA_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:(?:{})(?:\d+(?:\.\d+)?)?(?:\([0-9.]*[+-]\))?)+(?![A-Za-z0-9])".format(
        "|".join(_SYMBOLS)
    )
)
_NAME_RE = re.compile(
    r"\b(?:{})\b".format("|".join(_NAMES))
)  # capitalised names only ("lead" stays)

FORMULA_TOKEN = "[FORMULA]"
ELEMENT_TOKEN = "[ELEMENT]"


_SINGLE_SYMBOL_RE = re.compile(r"(?:{})".format("|".join(_SYMBOLS)))


# Element symbols that are also ordinary English words.
_AMBIGUOUS = {"In", "As", "No", "At", "Be", "He", "I", "Am"}
# Contexts in which even an ambiguous symbol is clearly chemical: "In(3+)", "As-O", "I atoms".
_CHEM_CONTEXT_RE = re.compile(r"^(?:\(|-|\s+atoms?\b|\s+sites?\b|\s+is bonded\b)")


def _formula_sub(match: re.Match) -> str:
    tok = match.group(0)
    is_compound = (
        any(ch.isdigit() for ch in tok) or "(" in tok or len(_SINGLE_SYMBOL_RE.findall(tok)) >= 2
    )
    if is_compound:
        return FORMULA_TOKEN
    if tok not in _AMBIGUOUS or _CHEM_CONTEXT_RE.match(match.string[match.end() :]):
        return ELEMENT_TOKEN
    return tok


# Space-group symbols ("F-43m", "P6_3/mmc", "I4/mmm") look like formulas; robocrys always writes
# them right before "space group", so shield them during masking.
_SPACEGROUP_RE = re.compile(r"\S+(?= space group)")


def mask_chemistry(text: str) -> str:
    """Replace formulas / element symbols and element names with placeholder tokens."""
    shielded: list[str] = []

    def _shield(m: re.Match) -> str:
        shielded.append(m.group(0))
        return f"\x00{len(shielded) - 1}\x00"

    text = _SPACEGROUP_RE.sub(_shield, text)
    text = _NAME_RE.sub(ELEMENT_TOKEN, text)
    text = _FORMULA_RE.sub(_formula_sub, text)
    return re.sub(r"\x00(\d+)\x00", lambda m: shielded[int(m.group(1))], text)


_condenser = None
_describer = None


def describe(structure: Structure) -> str:
    """Robocrystallographer description. Lazily builds (per process) the condenser/describer."""
    global _condenser, _describer
    if _condenser is None:
        from robocrys import StructureCondenser, StructureDescriber

        _condenser = StructureCondenser()
        _describer = StructureDescriber(describe_symmetry_labels=False, return_parts=False)
    return _describer.describe(_condenser.condense_structure(structure))


# robocrys + numpy>=2 prints "(np.int64(0), np.int64(0), np.int64(1))" instead of "(0, 0, 1)".
_NUMPY_REPR_RE = re.compile(r"np\.(?:int|float|uint)\d*\(([^()]*)\)")


def clean_text(text: str) -> str:
    """Normalise artefacts in generated descriptions. Idempotent; safe on already-clean text."""
    return _NUMPY_REPR_RE.sub(r"\1", text)


def describe_record(rec: dict) -> tuple[str, dict | None, str | None]:
    """Worker function for multiprocessing: (id, {"text", "text_masked"} | None, error | None)."""
    try:
        text = clean_text(describe(rec["structure"]))
        return rec["id"], {"text": text, "text_masked": mask_chemistry(text)}, None
    except Exception as exc:  # robocrys fails on some exotic structures; record and move on
        return rec["id"], None, f"{type(exc).__name__}: {exc}"


# -- text variants used in Module 1 ---------------------------------------------------------
PROTOTYPE_TOKEN = "[PROTOTYPE]"
# robocrys: "X is Halite, Rock Salt structured", "X is Spinel-like structured", "... -derived ..."
_PROTOTYPE_RE = re.compile(r"\bis ([^.]+?)(?:-like|-derived)? structured\b")

NUMBER_TOKEN = "[NUM]"
# Distances and angles: decimals ("2.82 Å", "2.01-2.45 Å") and degrees ("45°"). Integers that
# carry topology ("6-coordinate", "(0, 0, 1)") are kept.
_DECIMAL_RE = re.compile(r"\d+\.\d+")
_DEGREE_RE = re.compile(r"\d+(?=\s*°)")

VARIANTS = ("full", "masked", "masked_proto", "masked_proto_num")


def mask_numbers(text: str) -> str:
    """Replace distances and angles with a placeholder; keep coordination numbers."""
    return _DEGREE_RE.sub(NUMBER_TOKEN, _DECIMAL_RE.sub(NUMBER_TOKEN, text))


def mask_prototype(text: str) -> str:
    """Replace the mineral / prototype name ("Molybdenite structured") with a placeholder."""
    return _PROTOTYPE_RE.sub(f"is {PROTOTYPE_TOKEN} structured", text)


def make_variant(record: dict, variant: str) -> str:
    """full: as generated; masked: formulas/elements hidden; masked_proto: + prototype hidden;
    masked_proto_num: + distances/angles hidden (only topology and coordination left)."""
    if variant == "full":
        return clean_text(record["text"])
    if variant == "masked":
        return clean_text(record["text_masked"])
    if variant == "masked_proto":
        return mask_prototype(clean_text(record["text_masked"]))
    if variant == "masked_proto_num":
        return mask_numbers(mask_prototype(clean_text(record["text_masked"])))
    raise ValueError(f"unknown text variant {variant!r}")


def load_texts(task: str, variant: str) -> tuple[list[str], list[str]]:
    """(ids, texts) for every structure with a generated description."""
    import gzip
    import json

    from ..config import TEXTS

    ids, texts = [], []
    with gzip.open(TEXTS / task / "texts.jsonl.gz", "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            ids.append(rec["id"])
            texts.append(make_variant(rec, variant))
    return ids, texts
