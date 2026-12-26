"""cs4_arith.py: the checkable arithmetic of a written text. An identity `number (op number)+ = number` made of plain numbers only (no unit between
the operands, no operator, function or bracket cut off on the left, nothing that continues the result on the right) is evaluated; it holds when the
written result is within one unit of its last written digit (rounding or truncation), or when values that round to the written decimals (an integer is
exact) give it, up to a power of ten that a unit or % after it can carry; before % a relative change (x - 1) is read too."""
import itertools
import re

_N = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_OP = r"(?:\s*\*\*\s*|\s*[*/×÷·^]\s*|\s+x\s+|\s+[-+−–]\s+|\s*\+\s*|(?<=[\d)])[-−–](?=\d))"
_E = re.compile(rf"(?P<e>{_N}(?:{_OP}{_N})+)\s*(?P<q>=|≈|~=|≃|≅)\s*~?\s*(?P<r>[-−–]?\s?{_N})")
_T = re.compile(rf"{_N}|\*\*|[*/×÷·^x+\-−–]")
_FN = re.compile(r"(?:log|log10|log2|ln|sqrt|exp|sin|cos|tan|atan|arctan|min|max|avg|mean|sum|ratio|√|∛|∑|Σ|π|pi|to|and|from|between|at|of)\s*$", re.I)
_CUT = "*/×÷·^+-−–%√<>&°#"
_RIGHT = re.compile(r"\s*(?:\*\*|[*/×÷·^]|x\s*\d|[+\-−–]\s*[\d(.]|\(?\d|e[-+]?\d)")
_P10 = [10.0 ** k for k in (0, 2, -2, 3, -3, 4, -4, 6, -6, 9, -9, 12, -12, 15, -15)]


def _num(s):
    return float(s.replace(",", "").replace(" ", "").replace("−", "-").replace("–", "-"))


def _ulp(s, approx):
    s = s.replace(",", "").replace(" ", "").lstrip("-−–")
    m, _, e = s.lower().partition("e")
    p = 10.0 ** (int(e) if e else 0)
    if "." in m:
        return 10.0 ** -len(m.split(".")[1]) * p
    if approx:
        z = len(m) - len(m.rstrip("0"))
        return 10.0 ** min(z, len(m) - 1) * p
    return p


def _eval(e):
    out = []
    m = {"×": "*", "·": "*", "x": "*", "÷": "/", "^": "**", "−": "-", "–": "-", "*": "*", "/": "/", "+": "+", "-": "-", "**": "**"}
    for t in _T.findall(e):
        out.append(m[t] if t in m else repr(_num(t)))
    s = "".join(out)
    if s.count("**") > 1 or len(s) > 300:
        return None
    try:
        v = eval(s, {"__builtins__": {}}, {})                            # numbers and + - * / ** only
        return float(v)
    except Exception:                                                    # noqa: BLE001
        return None


def _range(e):
    """Smallest and largest value of the expression over the decimals' rounding intervals (monotone in each operand: the corners)."""
    T = _T.findall(e)
    J = [i for i, t in enumerate(T) if "." in t]
    if not J or len(J) > 8:
        return None
    V = []
    for c in itertools.product((-.5, .5), repeat=len(J)):
        X = list(T)
        for i, h in zip(J, c):
            X[i] = f"{_num(T[i]) + h * _ulp(T[i], False):.17g}"
        V.append(_eval(" ".join(X)))
    return None if None in V else (min(V), max(V))


def _near(x, r, u):
    exact = abs(x / u - round(x / u)) < 1e-6                             # the value has no more digits than the written result
    return abs(x - r) <= (.5 if exact else 1.0) * u * (1 + 1e-6) + 1e-9 * abs(r)


def check(text):
    """(identities checked, [the wrong ones])."""
    n, bad = 0, []
    for m in _E.finditer(text or ""):
        a = m.start("e")
        left = text[max(0, a - 12):a]
        if left and (left[-1].isalnum() or left[-1] in "_.,$'\"[{)]}√"):
            continue
        ls = left.rstrip(" \t")
        if ls and (ls[-1] in _CUT or ls[-1] in ")]}" or _FN.search(ls)):
            continue
        if ls and ls[-1] == "(" and len(ls) > 1 and (ls[-2].isalnum() or ls[-2] in "_√)"):
            continue
        if _RIGHT.match(text[m.end():m.end() + 6]):
            continue
        v = _eval(m.group("e"))
        if v is None:
            continue
        r, u = _num(m.group("r")), _ulp(m.group("r"), m.group("q") != "=")
        n += 1
        ok = any(_near(v * p, r, u) for p in _P10)
        pc = text[m.end():m.end() + 2].lstrip().startswith("%")
        ok = ok or (pc and (_near((v - 1) * 100, r, u) or _near((1 - v) * 100, r, u)))
        g = None if ok else _range(m.group("e"))
        if g:
            ok = any(g[0] * p - .5 * u <= r * (1 + 1e-12) and r * (1 - 1e-12) <= g[1] * p + .5 * u for p in _P10) if r >= 0 else any(g[0] * p - .5 * u <= r <= g[1] * p + .5 * u for p in _P10)
        if not ok:
            bad.append(m.group(0).strip())
    return n, bad


if __name__ == "__main__":
    for t, w in (("3 * 4 = 12", 0), ("2.5 × 4.1 = 10.2", 0), ("2.5 × 4.1 = 10.9", 1), ("15/12 = 25% more", 0), ("4430*0.01131*1.617 = 80.9 kg", 1), ("4430*0.01131*1.617 = 81.1 kg", 0), ("0.2/0.422 = 0.73", 1), ("99.4 - 5*0.94 = 94.5", 1), ("0.2/0.59=340ns", 0), ("W = 3/4 = 0.75", 0), ("12.5 - 3.1 = 9.4 dB", 0), ("12.5 - 3.1 = 9.2 dB", 1), ("5*3 + 2 = 17", 0),
                 ("0.5 * 20 = 10m", 0), ("3/4 = 75%", 0), ("a*3 + 4 = 10", None), ("(3+4 = 8)", 1), ("sqrt(2*8) = 4", None), ("log 2 * 3 = 9", None), ("1234/5 ≈ 250", 0),
                 ("1234/5 = 250", 1), ("3 + 4 = 3.5 × 2", None), ("1,200 / 3 = 400", 0), ("10^3 / 2 = 500", 0), ("60-45 = 15", 0), ("T = 25 + 3.2 × 10 = 57", 0), ("25 + 3.2 × 10 = 59", 1),
                 ("0.8 kg − 0.2 = 0.7", None), ("5 - 8 = -3", 0), ("5 - 8 = −4", 1), ("2 * 3 = 6.", 0), ("GBW/3 - 1 = 7", None)):
        n, b = check(t)
        got = None if n == 0 else len(b)
        print("ok " if got == w else "BAD", t, n, b)
