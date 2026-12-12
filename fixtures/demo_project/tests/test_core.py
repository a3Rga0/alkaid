"""Arithmetic tests. test_mean_reports_planted_bug fails by design (see calculator/core.py)."""

from calculator import add, divide, mean, multiply, subtract


def test_add():
    assert add(2, 3) == 5


def test_subtract():
    assert subtract(10, 4) == 6


def test_multiply():
    assert multiply(3, 4) == 12


def test_divide():
    assert divide(10, 4) == 2.5


def test_divide_by_zero_raises():
    import pytest

    with pytest.raises(ZeroDivisionError):
        divide(1, 0)


def test_mean_reports_planted_bug():
    # Chinese failure message on purpose: exercises UTF-8 console encoding when
    # pytest output is captured by a subprocess.
    got = mean([2, 4, 6])
    assert got == 4, f"平均值计算错误：mean([2,4,6]) 应为 4，实际返回 {got}"
