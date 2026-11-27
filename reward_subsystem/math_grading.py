"""MATH-500 stratified sampling, boxed answer extraction, and equivalence grading."""

from __future__ import annotations

import random
import re
from typing import Any


def sample_math500_stratified(
    rows: list[dict[str, Any]],
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically sample 200 MATH-500 rows (150 train / 50 valid) weighted toward levels 3-5."""
    target_total = {1: 20, 2: 35, 3: 45, 4: 50, 5: 50}
    target_valid = {1: 5, 2: 9, 3: 11, 4: 12, 5: 13}

    by_level: dict[int, list[dict[str, Any]]] = {lv: [] for lv in range(1, 6)}
    for r in rows:
        try:
            lv = int(str(r.get("level", "")).strip())
        except ValueError:
            continue
        if lv in by_level:
            by_level[lv].append(dict(r))

    train_rows: list[dict[str, Any]] = []
    valid_rows: list[dict[str, Any]] = []
    for lv in range(1, 6):
        pool = list(by_level[lv])
        rng = random.Random(seed + lv)
        rng.shuffle(pool)
        n_pick = min(len(pool), target_total[lv])
        picked = pool[:n_pick]
        n_val = min(n_pick, target_valid[lv])
        valid_rows.extend(picked[:n_val])
        train_rows.extend(picked[n_val:])

    random.Random(seed + 100).shuffle(train_rows)
    random.Random(seed + 200).shuffle(valid_rows)
    return train_rows, valid_rows


def extract_boxed_answer(text: str) -> str | None:
    """Extract the inner expression of the last balanced \\boxed{...} or \\fbox{...}."""
    last_match: str | None = None
    for marker in ("\\boxed{", "\\fbox{"):
        start = 0
        while True:
            idx = text.find(marker, start)
            if idx == -1:
                break
            pos = idx + len(marker)
            depth = 1
            while pos < len(text) and depth > 0:
                ch = text[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                pos += 1
            if depth == 0:
                last_match = text[idx + len(marker) : pos - 1].strip()
            start = idx + len(marker)
    if last_match is not None:
        return last_match

    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        return hash_matches[-1].strip()
    return None


def normalize_math_expr(s: str) -> str:
    """Normalize LaTeX math answer strings for robust comparison."""
    out = s.strip()
    out = out.replace("$", "")
    out = out.replace("\\left", "").replace("\\right", "")
    out = out.replace("\\displaystyle", "")
    out = re.sub(r"\\(?:dfrac|tfrac|cfrac)\b", r"\\frac", out)
    for wrapper in ("\\text", "\\mathrm", "\\textbf", "\\mbox", "\\mathbf"):
        out = re.sub(rf"{re.escape(wrapper)}\{{([^}}]*)\}}", r"\1", out)
    out = re.sub(r"(\d),(\d{3})\b", r"\1\2", out)
    out = re.sub(r"\\(?:,|;|!|quad|qquad|\s)", "", out)
    out = out.rstrip(".,;:")
    out = re.sub(r"\s+", "", out)
    return out


def _try_sympy_equal(pred_norm: str, ref_norm: str) -> bool:
    """Attempt symbolic/numeric equality via sympy when normalized strings differ."""
    try:
        import sympy as sp
    except ImportError:
        return False

    def _to_expr(expr_str: str):
        s = expr_str
        for _ in range(4):
            s_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
            s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s_new)
            if s_new == s:
                break
            s = s_new
        s = s.replace("\\pi", "pi").replace("^", "**")
        s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
        s = re.sub(r"(\))(\d|[a-zA-Z(])", r"\1*\2", s)
        return sp.sympify(s, locals={"pi": sp.pi, "sqrt": sp.sqrt, "e": sp.E})

    # Handle ordered tuples like (3, pi/2)
    if (
        pred_norm.startswith("(")
        and pred_norm.endswith(")")
        and ref_norm.startswith("(")
        and ref_norm.endswith(")")
    ):
        p_parts = pred_norm[1:-1].split(",")
        r_parts = ref_norm[1:-1].split(",")
        if len(p_parts) == len(r_parts):
            return all(_try_sympy_equal(pp, rp) for pp, rp in zip(p_parts, r_parts))

    try:
        e1 = _to_expr(pred_norm)
        e2 = _to_expr(ref_norm)
        diff = sp.simplify(e1 - e2)
        if diff == 0:
            return True
        if e1.is_number and e2.is_number:
            return abs(complex(e1.evalf()) - complex(e2.evalf())) < 1e-6
    except Exception:
        return False
    return False


def grade_math_answer(response: str, reference: str) -> tuple[bool, str]:
    """Extract boxed answer from model response and grade against reference."""
    extracted = extract_boxed_answer(response)
    if extracted is None:
        return False, ""
    norm_pred = normalize_math_expr(extracted)
    norm_ref = normalize_math_expr(reference)
    if not norm_pred:
        return False, extracted
    if norm_pred == norm_ref:
        return True, extracted
    if _try_sympy_equal(norm_pred, norm_ref):
        return True, extracted
    return False, extracted
