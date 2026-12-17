"""Number formatting shared by tables.py and canonical_numbers.py (the website's number style):
errors in cm with 2 decimals (1 decimal at >= 10 cm); jitter in rad/s per 50 ms step with 3 decimals;
percentages as integers (1 decimal below 10 %); ratios with a multiplication sign; a real minus sign
and an en dash for ranges."""
import math

MINUS, DASH, TIMES = "\u2212", "\u2013", "\u00d7"


def _num(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def signed(s):
    return s.replace("-", MINUS)


def cm(x, plus=False):
    """error / length in cm: 2 decimals, 1 decimal at >= 10 cm"""
    if not _num(x):
        return DASH
    s = f"{x:.1f}" if abs(x) >= 9.995 else f"{x:.2f}"
    if plus and x > 0:
        s = "+" + s
    return signed(s)


def cm3(x):
    """small simulated errors (< 0.1 cm) keep 3 decimals so they are not shown as 0.00"""
    if not _num(x):
        return DASH
    return f"{x:.3f}" if abs(x) < 0.1 else cm(x)


def jit(x):
    return f"{x:.3f}" if _num(x) else DASH


def pct(x):
    if not _num(x):
        return DASH
    return f"{x:.1f}" if abs(x) < 9.95 else f"{x:.0f}"


def ratio(x):
    if not _num(x):
        return DASH
    if x >= 99.5:
        return f"{x:,.0f}{TIMES}"
    if x >= 9.95:
        return f"{x:.0f}{TIMES}"
    if x >= 1.995:
        return f"{x:.1f}{TIMES}"
    return f"{x:.2f}{TIMES}"


def rng(a, b, f=cm):
    return f"{f(a)}{DASH}{f(b)}"


def num(x, nd=2):
    return signed(f"{x:.{nd}f}") if _num(x) else DASH


def ms(x):
    return f"{x:.0f}" if _num(x) else DASH
