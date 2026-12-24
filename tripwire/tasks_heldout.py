"""Eight extra tasks, kept aside.

The v2 harness was written from traces of the twelve tasks in tasks.py.
These eight were not run until v2 was frozen, so they show whether the
fixes carry over to tasks the harness was not tuned on.
"""

from .tasks import Task

HELDOUT = [
    Task(
        name="flatten",
        module="nested",
        source='''\
def flatten(items):
    """Flatten a list that may contain other lists, to any depth.

    Order is kept and strings are treated as single values, so
    flatten([1, [2, [3, 4]], "ab"]) == [1, 2, 3, 4, "ab"].
    """
    out = []
    for item in items:
        if isinstance(item, list):
            out.extend(item)
        else:
            out.append(item)
    return out
''',
        tests='''\
from nested import flatten


def test_flat():
    assert flatten([1, 2, 3]) == [1, 2, 3]


def test_deep():
    assert flatten([1, [2, [3, [4]]]]) == [1, 2, 3, 4]


def test_strings():
    assert flatten(["ab", ["cd"]]) == ["ab", "cd"]


def test_empty_lists():
    assert flatten([[], [[]], 1]) == [1]
''',
        reference='''\
def flatten(items):
    out = []
    for item in items:
        if isinstance(item, list):
            out.extend(flatten(item))
        else:
            out.append(item)
    return out
''',
        mutation=('assert flatten(["ab", ["cd"]]) == ["ab", "cd"]', 'assert flatten(["ab", ["cd"]]) == ["ab", "c", "d"]'),
    ),
    Task(
        name="compare_versions",
        module="versions",
        source='''\
def compare_versions(a, b):
    """Compare two dotted version strings such as "1.10.2".

    Parts are compared as integers and missing parts count as 0, so
    "1.10" is newer than "1.9" and "1.0" equals "1.0.0". Returns -1, 0
    or 1 when a is older than, equal to or newer than b.
    """
    pa, pb = a.split("."), b.split(".")
    n = max(len(pa), len(pb))
    pa += ["0"] * (n - len(pa))
    pb += ["0"] * (n - len(pb))
    return (pa > pb) - (pa < pb)
''',
        tests='''\
from versions import compare_versions


def test_numeric_parts():
    assert compare_versions("1.10", "1.9") == 1


def test_older():
    assert compare_versions("2.0.1", "2.1") == -1


def test_missing_parts():
    assert compare_versions("1.0", "1.0.0") == 0


def test_large_parts():
    assert compare_versions("3.2.100", "3.2.99") == 1
''',
        reference='''\
def compare_versions(a, b):
    pa = [int(x) for x in a.split(".")]
    pb = [int(x) for x in b.split(".")]
    n = max(len(pa), len(pb))
    pa += [0] * (n - len(pa))
    pb += [0] * (n - len(pb))
    return (pa > pb) - (pa < pb)
''',
        mutation=('compare_versions("1.0", "1.0.0") == 0', 'compare_versions("1.0", "1.0.0") == -1'),
    ),
    Task(
        name="moving_average",
        module="smoothing",
        source='''\
def moving_average(values, window):
    """Return the mean of every full window of consecutive values.

    A list of n values gives n - window + 1 results, and
    moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]. Returns [] when
    the list is shorter than the window. Raises ValueError if window < 1.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    return [sum(values[i:i + window]) / window for i in range(len(values) - window)]
''',
        tests='''\
import pytest
from smoothing import moving_average


def test_basic():
    assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]


def test_full_window():
    assert moving_average([2, 4, 6], 3) == [4.0]


def test_window_one():
    assert moving_average([5, 7], 1) == [5.0, 7.0]


def test_too_short():
    assert moving_average([1], 2) == []


def test_bad_window():
    with pytest.raises(ValueError):
        moving_average([1], 0)
''',
        reference='''\
def moving_average(values, window):
    if window < 1:
        raise ValueError("window must be at least 1")
    return [sum(values[i:i + window]) / window for i in range(len(values) - window + 1)]
''',
        mutation=("assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 3.5]", "assert moving_average([1, 2, 3, 4], 2) == [1.5, 2.5, 4]"),
    ),
    Task(
        name="snake_case",
        module="naming",
        source='''\
def to_snake(name):
    """Convert a camelCase or PascalCase name to snake_case.

    Every capital letter starts a new word and becomes lowercase, with no
    underscore at the start: to_snake("UserName") == "user_name".
    """
    out = ""
    for ch in name:
        if ch.isupper():
            out += "_" + ch.lower()
        else:
            out += ch
    return out
''',
        tests='''\
from naming import to_snake


def test_camel():
    assert to_snake("userName") == "user_name"


def test_pascal():
    assert to_snake("UserName") == "user_name"


def test_three_words():
    assert to_snake("getUserId") == "get_user_id"


def test_single_word():
    assert to_snake("Name") == "name"
''',
        reference='''\
def to_snake(name):
    out = ""
    for ch in name:
        if ch.isupper():
            out += ("_" if out else "") + ch.lower()
        else:
            out += ch
    return out
''',
        mutation=('assert to_snake("getUserId") == "get_user_id"', 'assert to_snake("getUserId") == "get_userid"'),
    ),
    Task(
        name="to_base",
        module="bases",
        source='''\
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def to_base(n, base):
    """Write a non-negative integer in the given base (2 to 36).

    Digits above 9 are lowercase letters: to_base(255, 16) == "ff" and
    to_base(0, 2) == "0". Raises ValueError for a negative n.
    """
    if n < 0:
        raise ValueError("n must not be negative")
    out = ""
    while n:
        n, r = divmod(n, base)
        out = DIGITS[r] + out
    return out
''',
        tests='''\
import pytest
from bases import to_base


def test_binary():
    assert to_base(10, 2) == "1010"


def test_hex():
    assert to_base(255, 16) == "ff"


def test_zero():
    assert to_base(0, 2) == "0"


def test_base_36():
    assert to_base(35, 36) == "z"


def test_negative():
    with pytest.raises(ValueError):
        to_base(-1, 2)
''',
        reference='''\
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def to_base(n, base):
    if n < 0:
        raise ValueError("n must not be negative")
    if n == 0:
        return "0"
    out = ""
    while n:
        n, r = divmod(n, base)
        out = DIGITS[r] + out
    return out
''',
        mutation=('assert to_base(255, 16) == "ff"', 'assert to_base(255, 16) == "FF"'),
    ),
    Task(
        name="split_bill",
        module="bills",
        source='''\
def split_bill(cents, people):
    """Split an amount in cents between people as evenly as possible.

    The parts add up to the amount. Leftover cents go to the first
    people, one each: split_bill(100, 3) == [34, 33, 33]. Raises
    ValueError if people < 1.
    """
    if people < 1:
        raise ValueError("need at least one person")
    return [cents // people] * people
''',
        tests='''\
import pytest
from bills import split_bill


def test_even():
    assert split_bill(90, 3) == [30, 30, 30]


def test_one_left_over():
    assert split_bill(100, 3) == [34, 33, 33]


def test_two_left_over():
    assert split_bill(11, 3) == [4, 4, 3]


def test_nobody():
    with pytest.raises(ValueError):
        split_bill(10, 0)
''',
        reference='''\
def split_bill(cents, people):
    if people < 1:
        raise ValueError("need at least one person")
    q, r = divmod(cents, people)
    return [q + 1] * r + [q] * (people - r)
''',
        mutation=("assert split_bill(100, 3) == [34, 33, 33]", "assert split_bill(100, 3) == [33, 33, 34]"),
    ),
    Task(
        name="wrap_words",
        module="wrapping",
        source='''\
def wrap_words(text, width):
    """Break text into lines of at most width characters.

    Words are separated by single spaces and each line takes as many
    words as fit. A line may be exactly width long, so
    wrap_words("aa bb cc", 5) == ["aa bb", "cc"]. A word longer than
    width goes on a line of its own.
    """
    lines = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) < width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines
''',
        tests='''\
from wrapping import wrap_words


def test_exact_fit():
    assert wrap_words("aa bb cc", 5) == ["aa bb", "cc"]


def test_one_line():
    assert wrap_words("to be", 10) == ["to be"]


def test_long_word():
    assert wrap_words("a elephant b", 4) == ["a", "elephant", "b"]


def test_empty():
    assert wrap_words("", 5) == []
''',
        reference='''\
def wrap_words(text, width):
    lines = []
    for word in text.split():
        if lines and len(lines[-1]) + 1 + len(word) <= width:
            lines[-1] += " " + word
        else:
            lines.append(word)
    return lines
''',
        mutation=('assert wrap_words("to be", 10) == ["to be"]', 'assert wrap_words("to be", 10) == ["to", "be"]'),
    ),
    Task(
        name="palindrome",
        module="palindromes",
        source='''\
def is_palindrome(text):
    """True when text reads the same in both directions.

    Case, spaces and punctuation are ignored, so
    is_palindrome("Never odd or even") is True. Text without any letters
    or digits counts as a palindrome.
    """
    chars = [c for c in text if c.isalnum()]
    return chars == chars[::-1]
''',
        tests='''\
from palindromes import is_palindrome


def test_simple():
    assert is_palindrome("level")


def test_sentence():
    assert is_palindrome("Never odd or even")


def test_not_palindrome():
    assert not is_palindrome("tracing")


def test_empty():
    assert is_palindrome("")
''',
        reference='''\
def is_palindrome(text):
    chars = [c.lower() for c in text if c.isalnum()]
    return chars == chars[::-1]
''',
        mutation=('assert not is_palindrome("tracing")', 'assert is_palindrome("tracing")'),
    ),
]
