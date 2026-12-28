"""Checks that run on every result, whichever model produced it.

  build_resume            merge model output with the locked profile (the AI never touches fixed facts)
  assert_fixed_fields_intact   safety net that the fixed facts are byte-identical to the saved profile
  keyword_coverage        how many JD keywords appear in the resume
  ats_lint                format / length warnings
  claim_flags             numbers and skills the user never supplied, for the review step
  unshown_must_haves      required JD terms missing, or only listed, instead of shown in the summary or a bullet
  posting_match_flags     sentences added to match the JD that the user's hints do not back up
  same_title              the headline, the summary's first words and the current job's title read the same (v39)
  usual_title             a title with the usual noun of its field: 'Senior AI Developer' -> 'Senior AI Engineer' (v40)
  era_title_fixes         older titles of their time: 'AI Engineer' ending in 2022 -> 'Machine Learning Engineer' (v42)
  title_path_problems     older titles that do not move into the target's field as they get closer to today
  missing_language        a current job that does not name the job post's most wanted programming language
  language_rule           what that rule asks of the current job (meets_language_rule: whether a text gives it)
  rule_language           the language that rule has the current job name, for posting_match_flags to flag
  resolve_certifications  the model's certification picks of a run made before layout 3: only the person's own printed
  certification_mentions  certification names in the text (they belong only in their own section)
  vary_figures            figures and their bases in varied shapes, a base in brackets at most once (the AI's drafts)
  added_tool_flags        Plan B: post tools a job's bullets name that its original bullets and notes do not
  keep_titles             Plan B: every job's title as the uploaded resume writes it
"""
from __future__ import annotations

import dataclasses
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

from ..schemas import (
    MAX_CERTIFICATIONS,
    Certification,
    CertificationChoice,
    CertificationPick,
    Company,
    Coverage,
    CoverLetter,
    ExperienceOut,
    Flag,
    JDAnalysis,
    Profile,
    Resume,
    ResumeExperience,
    SkillGroup,
    TailoredSections,
    TailorOutput,
    TailorRevision,
)
from . import languages, spelling, tense
from .facts import (
    SINCE_HEAD,
    is_current,
    is_expired,
    months_phrase,
    parse_point,
    stay_months,
)
from .notes import clean_notes
from .numerals import normal, numerals

_PUNCT_MAP = str.maketrans({
    "\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": " - ", "\u2015": " - ",
    "\u2026": "...", "\u00a0": " ", "\t": " ", "\u2192": " to ", "\u2212": "-", "\u2010": "-", "\u2011": "-",
    "\n": " ", "\r": " ", "\x0b": " ", "\x0c": " ", "\x85": " ", "\u2028": " ", "\u2029": " ",
})
# A bullet's own mark; a dash touching a figure is its minus sign and stays: '-12% churn', '-$1.2M', '–12%'
_BULLET_LEAD = re.compile(r"^(?:[\s*•·▪◦‣—>]|[-–](?![\d$€£]|\.\d))+")
_NUMBER = re.compile(r"(?:[$€£]|(?<![\w.]))\d[\d,.]*\s?(?:%|[kKmMbB]\b|\+|x\b)?")
_FIRST_PERSON = re.compile(r"\b(I|me|my|mine|myself|I'm|I've)\b")


def clean_text(text: str) -> str:
    """Normalise punctuation, drop symbols/emoji/control characters, collapse whitespace."""
    text = text.translate(_PUNCT_MAP)
    text = "".join(ch for ch in text if (unicodedata.category(ch)[0] not in ("S", "C") or ch in "+#$%&<>=|€£±")
                   and not ("\ufe00" <= ch <= "\ufe0f" or unicodedata.category(ch) == "Me"))  # emoji: '✔️', '1️⃣'
    return re.sub(r"\s+", " ", text).strip()


def clean_bullet(text: str) -> str:
    return clean_text(_BULLET_LEAD.sub("", text))


# A dash used as punctuation ("Built X — cutting Y", "X -- Y", "X - Y") is a well-known sign of AI-written text
# (a recruiter's advice): it becomes a comma, and the prompt asks for a full stop or a comma in the first place.
# Kept: hyphens inside words (event-driven, AI-/ML-based), "Python- and SQL-based", "-12%", command-line flags
# (--dry-run, also after a bracket, a quote or another dash), and a range between two like values going up, which
# loses its spaces (2019 - 2021 -> 2019-2021; $500K - $2M; 10 - 20%; Q1 - Q3; Jan - Mar; 2021 - present) or reads
# "to" when its first end is two words (Jan 2021 - Mar 2024 -> Jan 2021 to Mar 2024; Tier 1 - Tier 3 -> Tier 1 to
# Tier 3). A spaced em dash joins only two dates: models write it as punctuation ("from 101 to 83 — 18 fewer"). A dash
# that starts a list item ("things:\n- Airflow DAGs") is punctuation, never one end of a range.
_SPACE_RUN = re.compile(r"\s+")  # newlines and every Unicode space too; one space keeps the scan linear
_HYPHENS = str.maketrans({"‐": "-", "‑": "-", "−": "-"})  # Unicode hyphens and the minus sign
_LINE_BREAKS = "\n\r\x0b\x0c\x85\u2028\u2029"
# A dash that starts a line ('\n- Cut costs', never '\n-12%'): the spaces read after a line break are never line
# breaks, so a run of them is no slow scan
_LINE_DASH = re.compile(f"[{_LINE_BREAKS}][^\\S{_LINE_BREAKS}]*[‒–—―-]+(?=[^\\S{_LINE_BREAKS}])")
_THREE_WORDS = re.compile(f"(?:[^\\S{_LINE_BREAKS}]+\\S+){{3}}")  # ... on the same line
_LIST_MARK = "\ufdd0"  # a noncharacter: stands in for a list marker's dash until the dash fix replaces it
_DASH_RUN = re.compile(f" ?[‒–—―{_LIST_MARK}-]+ ?")
_DASH_WINDOW = 120  # characters read on each side of a dash: enough for its words, and the scan stays linear
_MONTH_NUMBER = {name: number for number, names in enumerate((
    ("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"), ("may",), ("jun", "june"),
    ("jul", "july"), ("aug", "august"), ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
    ("dec", "december")), 1) for name in names}
_MONTH_SHORT = frozenset({"jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec"})
_SEASON_NUMBER = {"winter": 0, "spring": 1, "summer": 2, "fall": 3, "autumn": 3}
_OPEN_END = frozenset({"present", "date"})  # always the end of a range: 2021-present
# ... only where the clause ends with them: (2021-now), never '2023 — now used' or '2019 — today, I lead'
_OPEN_NOW = frozenset({"now", "today", "current"})
_TOKEN_EDGES = "()[]{}\"'`,;:.!?"
_CLAUSE_END = ",;:.!?)]}"
_RANGE_NUMBER = re.compile(
    r"([$€£]?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%|bn|[kmb]|x|\+|ms|s|sec|secs|min|mins|h|hr|hrs|d|kb|mb|gb|tb|pb)?",
    re.IGNORECASE)
_RANGE_LABEL = re.compile(r"([A-Za-z]{1,4})(\d+)")  # v16, Sev1, p50, P0
_RANGE_MAGNITUDE = {"k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9}
_YEAR = re.compile(r"(?:19|20)\d\d")
_DIGITS = re.compile(r"\d+")
_CLOCK = re.compile(r"(1[0-2]|0?[1-9])(?::([0-5]\d))?([ap])\.?m", re.IGNORECASE)  # 7am, 7:30pm, 7p.m.
# Words that put the year after them in time, so it is never a count: 'in 2000 — 5000 users signed up'
_YEAR_WORDS = frozenset({"in", "since", "by", "during", "until", "till", "through", "throughout", "before", "after",
                         "early", "mid", "late", "circa"})
# A full stop that ends an abbreviation, not a sentence: 'Contoso Ltd.', 'etc.', 'the U.S.', 'e.g.'
_ABBREVIATION_STOP = re.compile(r"(?:[A-Za-z]\.){2,}|(?:inc|ltd|corp|co|llc|plc|bros|etc|vs|approx|jr|sr|st)\.",
                                re.IGNORECASE)


def _bare(token: str) -> str:
    return token.strip(_TOKEN_EDGES)


def _runs_on(word: str) -> bool:
    """False when a clause ends at `word` ('in 2021.', 'Northwind,'); the full stop of 'Jan.' only ends the
    abbreviation."""
    return word[-1:] not in _CLAUSE_END or (word.endswith(".") and _bare(word).lower() in _MONTH_SHORT)


def _year_of(token: str) -> int | None:
    """2021 for '2021' and 'FY21' (also 'FY2021'), else None."""
    bare = _bare(token)
    if _YEAR.fullmatch(bare):
        return int(bare)
    fiscal = re.fullmatch(r"FY(\d\d|\d{4})", bare)
    return int(fiscal.group(1)) + (2000 if len(fiscal.group(1)) == 2 else 0) if fiscal else None


def _part_of(token: str) -> tuple[str, int] | None:
    """('month', 3) for 'Mar', ('quarter', 2) for 'Q2', ('half', 1) for 'H1', ('season', 1) for 'Spring'; 'may',
    'march' and 'spring' are words, not dates."""
    bare = _bare(token)
    if bare[:1].isupper() and bare.lower() in _MONTH_NUMBER:
        return "month", _MONTH_NUMBER[bare.lower()]
    if bare[:1].isupper() and bare.lower() in _SEASON_NUMBER:
        return "season", _SEASON_NUMBER[bare.lower()]
    if re.fullmatch(r"Q[1-4]|H[12]", bare):
        return ("quarter" if bare[0] == "Q" else "half"), int(bare[1])
    return None


def _left_date(words: list[str]) -> tuple[tuple[int | None, tuple[str, int] | None], int] | None:
    """((year, part of the year), how many words) for the date that ends `words`: 'Jan 2021', 'Jan. 2021', 'H1 2023',
    '2021', 'Jan'."""
    year, part = _year_of(words[-1]), _part_of(words[-1])
    if year is not None:
        month = _part_of(words[-2]) if len(words) > 1 and _runs_on(words[-2]) else None
        return (year, month), (2 if month else 1)
    return ((None, part), 1) if part else None


def _right_date(words: list[str]) -> tuple[int | None, tuple[str, int] | None] | None:
    """(year, part of the year) for the date that starts `words`: 'Mar 2024', 'Mar. 2024', 'Fall 2024', '2024',
    'Mar'."""
    year, part = _year_of(words[0]), _part_of(words[0])
    if year is not None:
        return year, None
    if part is None:
        return None
    return (_year_of(words[1]) if len(words) > 1 and _runs_on(words[0]) else None), part


def _dates_go_up(left: tuple[int | None, tuple[str, int] | None],
                 right: tuple[int | None, tuple[str, int] | None]) -> bool:
    (left_year, left_part), (right_year, right_part) = left, right
    if left_year is not None and right_year is not None and left_year != right_year:
        return left_year < right_year  # also between two kinds of part: 'H1 2023 - Mar 2024'
    if left_part and right_part and left_part[0] != right_part[0]:
        return False  # 'Jan - Q3'
    if left_year is not None and right_year is not None:
        return bool(left_part and right_part and left_part[1] < right_part[1])
    if left_year is not None or not left_part or not right_part:
        return False  # '2023 - Mar', 'Jan - 2024'
    # 'Jan - Mar 2023', 'Q1 - Q3'; months and seasons may wrap round the year end ('Nov - Feb', 'Fall - Spring'),
    # quarters and halves go up
    return left_part[1] != right_part[1] if left_part[0] in ("month", "season") else left_part[1] < right_part[1]


def _number_of(token: str) -> tuple[str, float, str, tuple[int, int] | None] | None:
    """(currency, value, unit, parts) for one end of a number range: '$500K' -> ('$', 500000.0, 'k', None). A plain
    decimal also keeps its parts, so 'Python 3.8 - 3.12' can go up as a version does."""
    match = _RANGE_NUMBER.fullmatch(_bare(token))
    if not match:
        return None
    currency, whole, decimal, unit = match.group(1), match.group(2).replace(",", ""), match.group(3), match.group(4)
    unit = (unit or "").lower()
    if len(whole) > 15:
        return None
    parts = (int(whole), int(decimal[1:])) if decimal and not currency and not unit else None
    return currency, float(whole + (decimal or "")) * _RANGE_MAGNITUDE.get(unit, 1), unit, parts


def _numbers_go_up(left: tuple[str, float, str, tuple[int, int] | None],
                   right: tuple[str, float, str, tuple[int, int] | None]) -> bool:
    (left_currency, left_value, left_unit, left_parts), (right_currency, right_value, right_unit, right_parts) = (
        left, right)
    if left_currency != right_currency and right_currency:
        return False
    magnitudes = left_unit in _RANGE_MAGNITUDE and right_unit in _RANGE_MAGNITUDE  # '$500K - $2M'
    if left_unit != right_unit and left_unit and not magnitudes:
        return False  # '5% - 10x'; a unit on the right end only is the unit of both ('10 - 20%', '2.5 - 3.5%')
    if not left_unit and right_unit in _RANGE_MAGNITUDE:
        left_value *= _RANGE_MAGNITUDE[right_unit]  # '10 - 50K', '1.5 - 2M'
    # by value ('2 - 2.5', '0.85 - 0.9'); two plain decimals that go down by value may go up part by part, as
    # versions do ('3.8 - 3.12')
    return left_value < right_value or bool(left_parts and right_parts and left_parts < right_parts)


def _shape_of(token: str) -> tuple[str, tuple[int, ...]] | None:
    """('v9.9', (1, 24)) for 'v1.24': the token with each run of digits as 9 (a year as Y, so it never looks like a
    count), and its numbers, years first ('11/2019' -> (2019, 11)); None without a digit."""
    bare = _bare(token)
    runs = _DIGITS.findall(bare)
    if not runs or len(bare) > 24:
        return None
    shape = _DIGITS.sub(lambda run: "Y" if _YEAR.fullmatch(run.group()) else "9", bare)
    return shape, tuple(int(run) for run in sorted(runs, key=lambda run: not _YEAR.fullmatch(run)))


def _clock_of(token: str) -> int | None:
    """Minutes after midnight for '7am' or '7:30pm', else None."""
    match = _CLOCK.fullmatch(_bare(token))
    if not match:
        return None
    hour, minute, half = match.groups()
    return (int(hour) % 12 + (12 if half.lower() == "p" else 0)) * 60 + int(minute or 0)


def _range_join(before: str, after: str, dates_only: bool) -> str | None:
    """'-' when the dash joins two like values going up, ' to ' when the first end is two words ('Jan 2021 to Mar
    2024', 'Tier 1 to Tier 3'); None when the dash is punctuation ('in 2022 — 14 services', 'from 101 to 83 — 18
    fewer', 'in 2019 — in 2022 I took over')."""
    left_words, right_words = before.split()[-6:], after.split()[:3]
    if not left_words or not right_words:
        return None
    left, right = left_words[-1], right_words[0]
    if not _runs_on(left):
        return None  # 'in 2021. — 2022 brought', 'to 45, — 75 fewer'
    lowered = [_bare(word).lower() for word in left_words]
    left_number, right_number = _number_of(left), _number_of(right)
    if len(lowered) > 2 and lowered[-2] == "to" and "from" in lowered[:-2]:
        # 'from A to B — C': B ends a pair, unless it is a bare number whose unit comes after the dash ('from 4 hours
        # to 30 - 45 minutes', 'from weekly to 2 - 3 times a day')
        if (left_number is None or left_number[0] or left_number[2] or _year_of(left) is not None
                or _year_of(right) is not None):
            return None  # 'from $18,600 to $12,400 — $74,400 saved a year', 'from 120 to 45 — 2022 brought'
        start = _number_of(left_words[-3]) if len(lowered) > 3 and lowered[-4] == "from" else None
        if start and not start[0] and not start[2] and right_number and (
                right_number[0] or right_number[2] or right_number[1] == abs(start[1] - left_number[1])):
            return None  # C is the change from A to B: 'from 120 to 45 — 75 fewer', 'from 10 to 13 — 30% more'
    left_date = _left_date(left_words)
    if left_date:
        (left_year, _part), size = left_date
        open_end = _bare(right).lower()
        after_word = right.lstrip(_TOKEN_EDGES)[len(open_end):][:1]  # what directly follows now/today/current
        now_ends = after_word in tuple(")]}.!?") or (not after_word and len(right_words) == 1)
        if left_year is not None and (open_end in _OPEN_END or (open_end in _OPEN_NOW and now_ends)):
            return " to " if size == 2 else "-"
        right_date = _right_date(right_words)
        if right_date and _dates_go_up(left_date[0], right_date):
            return " to " if size == 2 else "-"
    if len(left_words) > 1 and len(right_words) > 1 and _runs_on(left_words[-2]) and _runs_on(right):
        first, last = (_year_of(left_words[-2]), _part_of(left)), (_year_of(right), _part_of(right_words[1]))
        if None not in first + last and _dates_go_up(first, last):
            return " to "  # the year first: 'FY23 Q1 - FY23 Q3', '2023 H1 - 2024 H2'
    if dates_only:
        return None
    if left_number and right_number:
        # a year-like first end is a count when it is round and no word puts it in time: '2000 - 5000 requests';
        # 'Launched 2021 - 3000 users' and 'in 2000 - 5000 users signed up' stay punctuation
        count = (left_date is not None and left_date[1] == 1 and not right_number[0] and not right_number[2]
                 and _year_of(right) is None and left_number[1] % 100 == 0
                 and (len(lowered) == 1 or lowered[-2] not in _YEAR_WORDS))
        if (not left_date or count) and _numbers_go_up(left_number, right_number):
            return "-"
    left_label, right_label = _RANGE_LABEL.fullmatch(_bare(left)), _RANGE_LABEL.fullmatch(_bare(right))
    if (left_label and right_label and left_label.group(1).lower() == right_label.group(1).lower()
            and len(left_label.group(2)) < 8 and len(right_label.group(2)) < 8
            and int(left_label.group(2)) < int(right_label.group(2))):
        return "-"  # 'v16 - v18', 'Sev1 - Sev3', 'p50 - p99'
    if len(left_words) > 1 and len(right_words) > 1 and _runs_on(left_words[-2]) and _runs_on(right):
        label, first, last = _bare(left_words[-2]), _number_of(left), _number_of(right_words[1])
        if (label.isalpha() and len(label) > 1 and label.lower() == _bare(right).lower()
                and label.lower() not in _SMALL_WORDS and first and last and not first[0] and not last[0]
                and (first[2] == last[2] or (first[2] in _RANGE_MAGNITUDE and last[2] in _RANGE_MAGNITUDE))
                and _numbers_go_up(first, last)):
            return " to "  # 'Tier 1 - Tier 3', '(Level 2 - Level 4)', 'EUR 2M - EUR 5M'
    if (left_number and right_number) or (left_label and right_label):
        return None  # the value rules read both ends, and they do not go up
    # ends the value rules cannot read go up when they have the same shape and their numbers go up ('v1.24 -
    # v1.28', '$80/hr - $120/hr', '9:00 - 17:00', '#1 - #3', '03/2019 - 06/2021'), or are clock times ('7am - 7pm')
    left_shape, right_shape = _shape_of(left), _shape_of(right)
    if left_shape and right_shape and left_shape[0] == right_shape[0] and left_shape[1] < right_shape[1]:
        return "-"
    left_clock, right_clock = _clock_of(left), _clock_of(right)
    return "-" if left_clock is not None and right_clock is not None and left_clock < right_clock else None


def _dash_edits(text: str) -> list[tuple[int, int, str, bool]]:
    """(start, end, replacement, used as punctuation) for each dash that is not part of a word, a flag or a negative
    number; dashes next to each other count as one. Runs of spaces must already be one space (_SPACE_RUN)."""
    stripped = text.strip()
    first_text = len(text) - len(text.lstrip())  # where the text starts and ends: a dash outside is dropped
    last_text = first_text + len(stripped)
    found: list[list] = []  # [start, end, replacement or None for punctuation]
    for match in _DASH_RUN.finditer(text):
        raw = match.group(0)
        start, end = match.start(), match.end()
        dash, spaced_after = raw.strip(), raw.endswith(" ")
        # a space the dash before took still counts, so 'Northbeam — - Airflow' is one dash
        spaced_before = raw.startswith(" ") or text[start - 1: start] == " "
        at_edge = start <= first_text or end >= last_text  # nothing but spaces before it, or after it
        before_char, after_char = text[start - 1: start], text[end: end + 1]
        if dash == "-" and not (spaced_before and spaced_after):
            if at_edge and (spaced_before or spaced_after):
                found.append([start, end, None])  # a list marker: '- Led the team'
            continue  # inside a word or a number, 'Python- and', '-12%', '-v'
        if dash in ("‒", "–") and not spaced_before and not spaced_after:
            continue  # 2019–2021, New York–London: clean_text makes it a plain hyphen
        if (dash.startswith("--") and not spaced_after and after_char.islower()
                and (spaced_before or not before_char or before_char in " ([{\"'`/")):
            continue  # a command-line flag: --dry-run, (--dry-run), `--force`, '— --dry-run'
        if at_edge or _LIST_MARK in dash:
            found.append([start, end, None])  # at the very start or end, or a list marker after a line break
            continue
        dates_only = (spaced_before or spaced_after) and ("—" in dash or "―" in dash or "--" in dash)
        joined = _range_join(text[max(0, start - _DASH_WINDOW): start], text[end: end + _DASH_WINDOW], dates_only)
        found.append([start, end, joined])
    merged: list[list] = []
    for item in found:  # 'the migration — — of 14 services': one dash
        if merged and item[2] is None and merged[-1][2] is None and merged[-1][1] == item[0]:
            merged[-1][1] = item[1]
        else:
            merged.append(item)
    edits: list[tuple[int, int, str, bool]] = []
    for start, end, joined in merged:
        if joined is not None:
            edits.append((start, end, joined, False))
            continue
        if start <= first_text or end >= last_text:
            edits.append((start, end, "", True))  # at the very start or end: dropped
            continue
        before = text[max(0, start - _DASH_WINDOW): start].rstrip()
        after = text[end: end + _DASH_WINDOW].lstrip()
        last, first = before[-1:], after[:1]
        # after an abbreviation's full stop, or before a word in lower case, the dash still stands for a comma
        # ('Contoso Ltd., a 40-person fintech,'); after a sentence's full stop it goes ('on time. Then', '2021. 2022')
        aside = last == "." and first not in ",.;:!?)]}" and (
            _ABBREVIATION_STOP.fullmatch(before.rsplit(" ", 1)[-1].lstrip("([{\"'")) is not None
            or (first.islower() and after.split(" ", 1)[0].islower()))  # 'iOS', 'eBay': a name may start a sentence
        replacement = ("" if last in "([{" else ", " if aside else " " if last in ",.;:!?\u2026"
                       else "" if first in ",.;:!?)]}" else ", ")
        edits.append((start, end, replacement, True))
    return edits


def _marked_list_items(text: str) -> str:
    """The text with each dash that starts a list item replaced by _LIST_MARK: in a list of two or more, or before
    three words or more. Alone before one or two words, a dash that starts a line is a range or a dash wrapped onto
    it ('Jan 2020' and then '– Mar 2023' on the next line)."""
    starts = list(_LINE_DASH.finditer(text))
    parts: list[str] = []
    last = 0
    for match in starts:
        if len(starts) > 1 or _THREE_WORDS.match(text, match.end()):
            parts += [text[last:match.start()], " " + _LIST_MARK]
            last = match.end()
    parts.append(text[last:])
    return "".join(parts)


def fix_dashes(text: str) -> str:
    """Dashes used as punctuation become commas, and a range loses its spaces. Run on the model's own text before
    clean_text, which turns any dash into a plain hyphen."""
    text = _SPACE_RUN.sub(" ", _marked_list_items(text.translate(_HYPHENS)))  # before the lines are joined
    parts: list[str] = []
    last = 0
    for start, end, replacement, _punctuation in _dash_edits(text):
        parts += [text[last:start], replacement]
        last = end
    parts.append(text[last:])
    return "".join(parts)


def clean_prose(text: str) -> str:
    """The model's summary, bullet or letter paragraph: no dash punctuation, then clean_text."""
    return clean_text(fix_dashes(text))


def prose_places(resume: Resume, letter: CoverLetter | None = None) -> list[tuple[str, str]]:
    """(where, text) for every sentence-like part a recruiter reads: the summary, each bullet (by employer) and the
    cover letter's paragraphs."""
    places = [("summary", resume.summary)] + [
        (resume.profile.companies[exp.company_index].name, bullet) for exp in resume.experience for bullet in exp.bullets
    ]
    if letter is not None:
        places += [(f"cover letter paragraph {number}", paragraph)
                   for number, paragraph in enumerate(letter.paragraphs, 1)]
    return places


def dash_problems(resume: Resume, letter: CoverLetter | None = None) -> list[str]:
    """Dashes used as punctuation that are still in the text: the model's text loses them (fix_dashes), so these
    come from the user's own edits. Ranges, hyphenated words and command-line flags are not reported."""
    problems: list[str] = []
    for where, text in prose_places(resume, letter):
        text = _SPACE_RUN.sub(" ", text.translate(_HYPHENS))
        for start, end, _replacement, punctuation in _dash_edits(text):
            if punctuation:
                before = " ".join(text[max(0, start - _DASH_WINDOW): start].split()[-3:])
                after = " ".join(text[end: end + _DASH_WINDOW].split()[:3])
                problems.append(f"'{' '.join(part for part in (before, text[start:end].strip(), after) if part)}'"
                                f" ({where})")
    return problems


def word_count(text: str) -> int:
    return len(text.split())


# ------------------------------------------------------------------ keywords, not job-description phrases
_SMALL_WORDS = frozenset({
    "a", "an", "the", "and", "or", "nor", "but", "of", "to", "in", "on", "for", "with", "by", "at", "from", "as", "into",
    "onto", "over", "under", "via", "per", "across", "like", "than", "then", "our", "your", "their", "its", "his", "her",
    "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "it", "we", "you", "they",
    "using", "through", "within", "while", "when", "where", "which", "who", "how", "all", "each", "both", "not", "so",
    "if", "also", "up", "out", "about", "after", "before", "between", "during", "without", "can", "will", "has", "have",
    "had", "years", "experience",  # '7+ years of experience' opens every summary
})
MAX_TERM_WORDS = 4  # meaningful words: a longer phrase is a piece of a sentence, not what an ATS or a recruiter matches
MAX_NAME_WORDS = 8  # ... but a proper name may be longer: 'Payment Card Industry Data Security Standard (PCI DSS)'

# "AI tools like Copilot, Cursor, or Claude Code": the words after the lead are the tools themselves.
_EXAMPLES_LEAD = re.compile(r"(?<![\w-])(?:like|such as|including|e\.g\.?)(?![\w-])\s*[:,]?\s*", re.IGNORECASE)
_BRACKET_LEAD = re.compile(r"\(\s*(?:like|such as|including|e\.g\.?)(?![\w-])\s*[:,]?\s*", re.IGNORECASE)
_COMMA_SPLIT = re.compile(r"\s*[,;]\s*(?:(?:or|and|&)\s+)?", re.IGNORECASE)  # 'A, B, and C'
_OR_WORD = re.compile(r"\s+or\s+", re.IGNORECASE)  # 'OR-Tools' stays whole
_AND_WORD = re.compile(r"\s+(?:and|&)\s+", re.IGNORECASE)
_LOOSE_JOINER = re.compile(r"^(?:or|and|&)\s+|\s+(?:or|and|&)$", re.IGNORECASE)
# The end of a list, not an item: "Python, Go, etc.", "Copilot, Cursor or similar", "AWS or other cloud platforms"
_LIST_END = re.compile(r"(?:etc|more|others?|similar|the like|so on)\.?$|(?:other|similar) ", re.IGNORECASE)
_BRACKETS = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_SPELLED_OUT = re.compile(r"(.+?)\s*\(([A-Za-z&]{2,})\)")  # 'Extract, Transform, Load (ETL)'
# In the analysis, a bracket of examples or a list is detail, not the keyword: 'AWS (e.g., EC2, S3)', 'AWS (ECS, SQS)'
_DETAIL_BRACKET = re.compile(
    r"\s*\((?:\s*(?:like|such as|including|e\.g\.?)(?![\w-])[^()]*|[^()]*,[^()]*)\)", re.IGNORECASE)

# Prose around a keyword in a posting: "experience with Kafka", "advanced SQL statements", "AWS-hosted systems"
_PROSE_LEAD = re.compile(
    r"^.*?\b(?:experience|knowledge|understanding|familiarity|proficiency|expertise|background)\s+"
    r"(?:of|with|in|using)\s+", re.IGNORECASE)
_ABILITY = re.compile(r"\bability to\b", re.IGNORECASE)
_HOSTED = re.compile(r"^(.+?)-hosted\b.*$", re.IGNORECASE)
_QUALIFIER = re.compile(  # in lower case or capitalized, so that a name in capitals stays: 'SOLID principles'
    r"\b(?:[Aa]dvanced|[Bb]asic|[Ss]trong|[Ss]olid|[Pp]roven|[Ee]xcellent|[Dd]eep|[Gg]ood|[Hh]igh-scale|[Ll]arge-scale"
    r"|[Hh]ands-on|[Ee]xtensive)\s+")
_TOOL_SKILLS = re.compile(r"(\b[A-Z][\w.+#/-]*)\s+skills?$")  # 'Python skills' -> 'Python'; 'people skills' stays
# ... but not where such a word is part of a name ("Deep Learning", "Visual Basic", "self-hosted runners")
_NAMED_TERMS = re.compile(
    r"\b(?:deep (?:learning|neural|reinforcement|links?|linking|packet inspection)|visual basic|basic auth\w*"
    r"|strong (?:consistency|customer authentication|typing)"
    r"|advanced (?:analytics|encryption standard|persistent threats?)"
    r"|good (?:manufacturing|clinical|laboratory|distribution|documentation) practices?"
    r"|(?:self|github|gitlab|microsoft)-hosted"
    r"|solid\.?js|large-scale scrum|(?:basic|advanced(?: cardiac| cardiovascular)?|pediatric advanced) life support)\b",
    re.IGNORECASE,
)
_ABBREVIATION = re.compile(r"\(\s*[A-Z][A-Z0-9&/+.-]+(?:\s+[A-Z][A-Z0-9&/+.-]+)*\s*\)")  # '(BLS)', '(PCI DSS)'


def _meaningful(text: str) -> list[str]:
    """Words that carry meaning: no small words and no lone marks ('-', '&'); a word in capitals counts ('CAN')."""
    words = [word.strip(",.;:!?\"'") for word in text.split()]
    return [w for w in words if re.search(r"[A-Za-z0-9]", w) and (w.isupper() or w.lower() not in _SMALL_WORDS)]


def _is_name(term: str) -> bool:
    """A proper name rather than prose: it has an abbreviation in brackets ('Basic Life Support (BLS)') or is written
    in title case ('Solid Edge', 'Good Documentation Practices', 'SOLID', 'iOS')."""
    if _ABBREVIATION.search(term):
        return True
    words = _meaningful(re.sub(r"\([^)]*\)", "", term))
    return bool(words) and all(not w[0].isalpha() or any(ch.isupper() for ch in w) for w in words)


def _masked(text: str) -> tuple[str, list[str]]:
    """The text with each bracket (nested ones too) replaced by a placeholder, so lists inside brackets stay whole."""
    kept: list[str] = []

    def mask(match: re.Match) -> str:
        kept.append(match.group(0))
        return f"\0{len(kept) - 1}\0"

    text = text.replace("\0", "")
    while (masked := _BRACKETS.sub(mask, text)) != text:
        text = masked
    return text, kept


def _unmasked(text: str, kept: list[str]) -> str:
    while (restored := re.sub(r"\0(\d+)\0", lambda m: kept[int(m.group(1))], text)) != text:
        text = restored
    return text


def _spelled_out(item: str) -> bool:
    """A name with commas in it: 'Extract, Transform, Load (ETL)', 'Water, Sanitation and Hygiene (WASH)'. The
    abbreviation starts with the first word's initial and holds every word's initial, in order."""
    match = _SPELLED_OUT.fullmatch(item)
    if not match:
        return False
    initials, letters = [word[0].lower() for word in _meaningful(match.group(1))], match.group(2).lower()
    rest = iter(letters)
    return bool(initials) and letters[0] == initials[0] and all(initial in rest for initial in initials)


def _list_items(text: str, lead: bool) -> list[str]:
    """Split a list at commas and 'or'; after a lead ('such as AWS and GCP') also at the 'and' before its last item,
    so names that hold an 'and' stay whole: 'Profit and Loss, Balance Sheet and Cash Flow', 'Research and
    Development'."""
    parts = [piece for part in _COMMA_SPLIT.split(text) for piece in _OR_WORD.split(part)]
    if lead and not _OR_WORD.search(text):
        parts[-1:] = _AND_WORD.split(parts[-1])
    return parts


def _tidy(part: str) -> str:
    part = _LOOSE_JOINER.sub("", _BRACKET_LEAD.sub("(", part).strip(" ;:"))  # 'AWS (e.g., EC2, S3)' -> 'AWS (EC2, S3)'
    if not re.search(r"(?:^|[^A-Za-z])[A-Za-z]\.$", part):  # 'Ph.D.' keeps its dot, 'Node.js.' loses it
        part = part.rstrip(". ")  # a leading dot stays: '.NET'
    while part.endswith(")") and part.count(")") > part.count("("):  # "(like Copilot, Cursor)" leaves "Cursor)"
        part = part[:-1].rstrip()
    while part.startswith("(") and part.count("(") > part.count(")"):
        part = part[1:].lstrip()
    return part


def _examples_as_items(item: str) -> list[str]:
    """'AI tools like Copilot, Cursor, or Claude Code' -> ['Copilot', 'Cursor', 'Claude Code']; 'TypeScript or
    JavaScript' and 'Python, Go, and Rust' -> each one. A list in brackets stays with its keyword ('AWS (ECS, SQS)'),
    and so do names with commas in them: 'Extract, Transform, Load (ETL)', 'Microsoft Office: Word, Excel',
    'Java 8, 11, 17'."""
    masked, kept = _masked(item)
    lead = _EXAMPLES_LEAD.search(masked)
    if lead:
        head = masked[:lead.start()].rstrip()
        parts = _list_items(masked[lead.end():], lead=True)
        if head.endswith(","):  # 'SQL, including window functions': SQL is an item too; 'AI tools like ...' is not
            parts.insert(0, head[:-1])
    elif _spelled_out(item) or ":" in masked:
        parts = [masked]
    else:
        parts = _list_items(masked, lead=False)
    parts = [_tidy(_unmasked(part, kept)) for part in parts]
    if not lead and not all(re.search(r"[A-Za-z]", part) for part in parts if part):  # '11' is no item
        parts = [_tidy(item)]
    return [part for part in parts if _meaningful(part) and not _LIST_END.match(part)
            and not _EXAMPLES_LEAD.fullmatch(part)]


def _keyword_of(term: str) -> str:
    """The keyword inside a piece of the posting's prose: 'experience with Kafka' -> 'Kafka', 'advanced SQL' -> 'SQL',
    'AWS-hosted systems' -> 'AWS', 'Strong Python skills' -> 'Python'. A name stays as it is ('Basic Life Support
    (BLS)', 'Solid Edge', 'Deep Learning'); an 'ability to ...' has no keyword ('')."""
    if _ABILITY.search(term):
        return ""
    term = _PROSE_LEAD.sub("", term)
    if not _NAMED_TERMS.search(term):
        term = _HOSTED.sub(r"\1", term)
        if not _is_name(term):
            term = _TOOL_SKILLS.sub(r"\1", _QUALIFIER.sub("", term))
    return term.strip()


def is_keyword(term: str) -> bool:
    """A term as people list it on a resume ('SQL', 'AWS (ECS, SQS)', 'Basic Life Support (BLS)'), not a piece of the
    posting's prose: nothing around the keyword ('advanced', 'AWS-hosted', 'experience with') and at most four
    meaningful words, or eight for a proper name. An abbreviation in brackets does not count."""
    words = _meaningful(re.sub(r"\([^)]*\)", "", term))
    limit = MAX_NAME_WORDS if _is_name(term) else MAX_TERM_WORDS
    return 0 < len(words) <= limit and _keyword_of(term) == term.strip()


def clean_terms(items: list[str]) -> list[str]:
    """Job-description terms as keywords: a list of examples becomes the examples themselves, a piece of the posting's
    prose becomes the keyword in it, or is dropped when it has none, since the coverage rule would otherwise push it
    into a bullet word for word. Duplicates go."""
    terms: list[str] = []
    for item in items:
        for part in _examples_as_items(_DETAIL_BRACKET.sub("", clean_text(item))):
            term = _keyword_of(part)
            if is_keyword(term) and term.lower() not in {t.lower() for t in terms}:
                terms.append(term)
    return terms


def clean_analysis(analysis: JDAnalysis, names: list[str] | tuple = ()) -> JDAnalysis:
    """The analysis with keyword lists only (changed in place, and returned). A certification (one of `names`: the
    model's picks, the person's own and the job post's credential abbreviations; or plainly a credential) is never a
    must-have or nice-to-have skill (the prompt says so, and this makes sure): the fix round would otherwise push
    its name into a bullet, claiming it. The keywords keep it, so the keyword score stays honest and a printed one
    counts."""
    names = list(names)
    analysis.must_have_skills = [t for t in clean_terms(analysis.must_have_skills) if not names_certification(t, names)]
    analysis.nice_to_have_skills = [t for t in clean_terms(analysis.nice_to_have_skills)
                                    if not names_certification(t, names)]
    analysis.keywords = clean_terms(analysis.keywords)
    return analysis


# ------------------------------------------------------------------ certifications
# Since layout 3 (Item 17) every certification the person saved that has not expired is printed, in its own section
# (facts.unexpired_certifications), and the model only lists the job post's own (the one-line CERTIFICATIONS rule,
# certifications_off.md), whose names the checks keep out of the text. Before it, with Settings > Certifications
# section on, the model picked the 4 that best support the application: only the person's own were printed; the others
# were shown on the Tailor page to tick ("I have it") or to earn. A certification is never named in the headline,
# summary, skills or bullets.
CERT_NAME_LIMIT = 120
_BRACKETED = re.compile(r"\(([A-Za-z0-9][A-Za-z0-9+&./ -]{0,19})\)")
# An abbreviation or exam code ('PMP', 'CKAD', 'SAA-C03', 'AZ-900'): capitals and digits, with 2+ capitals
_CERT_ABBREVIATION = re.compile(r"(?=(?:[^A-Z]*[A-Z]){2})[A-Z0-9][A-Z0-9+&./-]{1,14}")
# Short names that are tools, platforms or issuers, never one certification ('Solutions Architect (AWS)')
_COMMON_ACRONYMS = frozenset({
    "AWS", "GCP", "IBM", "SAP", "SQL", "API", "AI", "ML", "NLP", "ETL", "UI", "UX", "IT", "QA", "BI", "ERP", "CRM",
    "HTML", "CSS", "JSON", "XML", "REST", "HTTP", "DNS", "VPN", "LLM", "RAG", "SDK", "OOP", "TDD", "BDD", "SRE", "IOT",
    "IAM", "EC2", "EKS", "ECS", "AKS", "GKE", "CI", "CD", "OCI", "IEEE", "ISC", "ISC2", "PMI", "CNCF", "EDB", "NVIDIA",
})
# Words that make a name read as a credential. A certification named like a tool ('GitHub Copilot', 'GitHub
# Actions') or a skill ('Python') is printed when picked, but never makes a skill or a sentence count as one.
_CREDENTIAL_NAME = re.compile(
    r"\b(?:certified|certifications?|certificate|licen[cs](?:e|ed|es)|credential|associate|professional|expert|"
    r"practitioner|specialist|fundamentals|foundations?|comptia|isc2|isaca|giac|pmi)\b", re.IGNORECASE)
# Before 'certification' or 'certified', these name work on a product or a standard, not a person's credential
_STANDARD_WORDS = frozenset({
    "faa", "fcc", "fda", "iso", "soc", "hipaa", "pci", "fedramp", "gdpr", "sox", "ce", "ul", "nist", "cmmc", "itar",
    "cmmi", "easa", "iec", "type", "product", "safety", "compliance", "regulatory", "airworthiness", "process",
    "device", "environmental", "energy", "organic", "vendor", "partner", "quality",
})
_CERT_TAIL = re.compile(r"(?:^|[\s-])([A-Za-z][\w+.]*)[\s-]+(?:certified|certifications?|licen[cs]es?)$", re.IGNORECASE)
_CERT_GROUP = re.compile(r"certif|licen[cs]|credential", re.IGNORECASE)  # a skills group of certifications
# A claim in a sentence: 'AWS Certified Solutions Architect', 'AWS-certified', 'PMP certification', 'Certified ...'
_CERT_CLAIM = re.compile(r"\b(?:[A-Z][\w+.]*[- ])+(?:[Cc]ertified|[Cc]ertifications?)\b(?:\s+[A-Z][\w+.-]*)*"
                         r"|\bCertified(?:\s+[A-Z][\w+.-]*)+")


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _without_brackets(name: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*", " ", name).strip()


def _in_order(letters: str, capitals: str) -> bool:
    """Every letter of the abbreviation is one of the name's capitals, in order ('PCA' in 'Google Cloud Professional
    Cloud Architect')."""
    rest = iter(capitals)
    return bool(letters) and all(any(c == letter for c in rest) for letter in letters)


def _abbreviation(name: str) -> str:
    """The abbreviation or exam code in a name's brackets that stands for the name, or ''. Its letters are the name's
    capitals in order ('PMP' in 'Project Management Professional (PMP)', 'CSM' in 'Certified ScrumMaster (CSM)'), or
    it is an exam code after a name of two or more words ('SAA-C03'). Not '(Coursera)', '(Python)', '(Associate)',
    '(AWS)' after 'Solutions Architect Associate', or '(CKA)' after the one word 'Kubernetes'."""
    bare = _without_brackets(name)
    capitals = "".join(ch for ch in bare if ch.isupper())
    for inner in (part.strip() for part in _BRACKETED.findall(name)):
        if not _CERT_ABBREVIATION.fullmatch(inner) or inner.upper() in _COMMON_ACRONYMS:
            continue
        if any(ch.isdigit() for ch in inner) and len(bare.split()) >= 2:
            return inner
        if _in_order("".join(ch for ch in inner.upper() if ch.isalpha()), capitals):
            return inner
    return ""


def _spellings(name: str) -> set[str]:
    """The name's letters and digits in lower case ('AWS Certified Solutions Architect – Associate' ~ 'AWS Certified
    Solutions Architect Associate'), plus the name without its abbreviation ('Certified ScrumMaster (CSM)' ~
    'Certified ScrumMaster')."""
    spellings = {_letters(name)}
    if _abbreviation(name) and len(_without_brackets(name).split()) >= 2:
        spellings.add(_letters(_without_brackets(name)))
    spellings.discard("")
    return spellings


def same_certification(a: str, b: str) -> bool:
    """One certification in two spellings. Two different abbreviations or exam codes are two certifications ('...
    (SAA-C03)' and '... (SAP-C02)'). An abbreviation matches only a name that is that abbreviation alone ('PMP' ~
    'Project Management Professional (PMP)'), so two names that share a bracket never match."""
    a_short, b_short = _abbreviation(a), _abbreviation(b)
    if a_short and b_short and _letters(a_short) != _letters(b_short):
        return False
    if _spellings(a) & _spellings(b):
        return True
    a_alone = a.strip() if _CERT_ABBREVIATION.fullmatch(a.strip()) else ""
    b_alone = b.strip() if _CERT_ABBREVIATION.fullmatch(b.strip()) else ""
    return bool(a_alone and _letters(a_alone) == _letters(b_short) or b_alone and _letters(b_alone) == _letters(a_short))


def certification_terms(names: list[str]) -> list[str]:
    """What marks a certification in a job-description term, a skill or a sentence, for each name that reads as a
    credential: the name without its bracket, its abbreviation ('CISSP') and its capitals ('CKAD' for 'Certified
    Kubernetes Application Developer'); or a name that is an abbreviation alone ('PMP'). A name that is also a tool
    or a skill ('GitHub Copilot', 'GitHub Actions', 'Python', 'AWS') marks nothing."""
    terms: list[str] = []

    def add(term: str) -> None:
        term = term.strip()
        if len(term) >= 2 and term.lower() not in {t.lower() for t in terms}:
            terms.append(term)

    for name in (n.strip() for n in names):
        if _CERT_ABBREVIATION.fullmatch(name):
            if name.upper() not in _COMMON_ACRONYMS:
                add(name)
            continue
        if not _CREDENTIAL_NAME.search(name):
            continue
        bare = _without_brackets(name)
        if len(bare.split()) >= 2:
            add(bare)
        add(_abbreviation(name))
        capitals = "".join(ch for ch in bare if ch.isupper())
        if 3 <= len(capitals) <= 6 and capitals not in _COMMON_ACRONYMS:
            add(capitals)
    return terms


def is_credential_phrase(term: str) -> bool:
    """A term, skill or phrase that names a person's credential: 'Certified ScrumMaster', 'AWS Certified Solutions
    Architect', 'PMP certification', 'AWS-certified', 'RN license'. Work on a product or to a standard is not one:
    'SOC 2 certification', 'FAA type certification', 'HIPAA-certified', 'certificate management', 'software
    licensing'."""
    text = term.strip()
    if re.match(r"(?i)certified\b", text):
        return True
    words = re.findall(r"[A-Za-z0-9+]+", text)
    for index, word in enumerate(words[1:], 1):
        if word == "Certified":
            before = words[index - 1]
            return before.lower() not in _STANDARD_WORDS and not before.isdigit()
    tail = _CERT_TAIL.search(text)
    return bool(tail and tail.group(1)[:1].isupper() and tail.group(1).lower() not in _STANDARD_WORDS)


def names_certification(term: str, names: list[str] | tuple = ()) -> bool:
    """True for a job-description term or a skill that is a certification or license: one of these names in any
    spelling ('CISSP' for 'Certified Information Systems Security Professional (CISSP)'), or plainly a credential
    ('PMP certification', 'Certified ScrumMaster', 'RN license'). 'AWS', 'GitHub Actions', 'certificate management',
    'software licensing' and 'SOC 2 certification' are skills or work."""
    keys = {_letters(term), _credential_key(term)}
    return any(_letters(t) in keys for t in certification_terms(list(names))) or is_credential_phrase(term)


# Abbreviations that stand for nothing but a certification. A job post that names one ('CISSP required', 'CCNA or
# CCNP preferred') names a certification, whatever the model lists, so the checks keep it out of the skills and the
# text, whatever the run's CERTIFICATIONS rule.
CREDENTIAL_ABBREVIATIONS = ("CISSP", "CRISC", "CCSP", "SSCP", "OSCP", "CCNA", "CCNP", "CCIE", "CKA", "CKAD", "CKS",
                            "RHCSA", "RHCE")
# Abbreviations that also name other things count only beside a credential word or another credential ('PMP
# required', 'PMP-certified', 'CISM certification', 'Certifications: PMP', 'PMP or PRINCE2', 'CISA/CISSP'), never in
# 'PMP deals' (a private marketplace in ad tech), 'the state PMP' (a prescription monitoring program), 'a regional
# CISM team' (critical incident stress management), '24 CEH a year' (continuing education hours), 'CISA advisories'
# (a US agency), 'our CSM' (Customer Success Manager), 'CPA targets' (cost per acquisition), 'CAPM models' (pricing).
AMBIGUOUS_CREDENTIALS = ("PMP", "CISM", "CEH", "CISA", "CSM", "CPA", "CAPM")
# Names that are only ever certifications, which make a neighbour one too: 'PMP or PRINCE2', 'CISA/CISSP'
_CREDENTIAL_NEIGHBOURS = CREDENTIAL_ABBREVIATIONS + ("PRINCE2", "ITIL", "PMI-ACP", "CSPO")
# After a name: a plural, a '+' or an exam version: 'PMPs', 'CISSPS', 'OSCP+', 'CEHv12'
_CREDENTIAL_SUFFIX = r"(?:s|S|\+|\s?v\d{1,2}(?:\.\d)?)?"
# One of them as a whole word, in capitals: 'CKA/CKAD', 'CISSP-certified'; never 'CKA' inside 'CKAD'
_CREDENTIAL_WORD = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(CREDENTIAL_ABBREVIATIONS + AMBIGUOUS_CREDENTIALS)
                              + r")" + _CREDENTIAL_SUFFIX + r"(?![A-Za-z0-9+#])")
_CUE_AFTER = re.compile(r"®|(?:'s|’s)?[ \t-]*(?:(?:is|are|a)\s+)*(?:required|preferred|desired|plus|certifi\w*"
                        r"|credential\w*|holders?|exam)\b", re.IGNORECASE)  # 'PMP required', "the PMP's exam"
_CUE_BEFORE = re.compile(r"\b(?:certifi\w*|credential\w*)\b[^.;\n]{0,40}$|\bmust[\s-]+(?:have|hold)\s*:?\s*$",
                         re.IGNORECASE)  # 'Certifications: PMP', 'Must have PMPs'; never 'must have run PMP deals'
_NEIGHBOUR = "|".join(re.escape(name) for name in _CREDENTIAL_NEIGHBOURS)
_NEIGHBOUR_AFTER = re.compile(rf"\s*(?:,|/|\bor\b|\band\b)\s*(?:{_NEIGHBOUR})(?![A-Za-z0-9])")
_NEIGHBOUR_BEFORE = re.compile(rf"(?<![A-Za-z0-9])(?:{_NEIGHBOUR})s?\s*(?:,|/|\bor\b|\band\b)\s*$")


def in_credential_context(text: str, start: int, end: int) -> bool:
    """Whether the abbreviation at text[start:end] is named as a credential: a credential word right after it ('PMP
    required', 'PMP-certified', 'PMP®', 'CISM certification') or shortly before it in its sentence ('Certifications:
    PMP'), or a certification beside it ('PMP or PRINCE2', 'CISA/CISSP')."""
    after, before = text[end:], text[:start]
    return bool(_CUE_AFTER.match(after) or _CUE_BEFORE.search(before) or _NEIGHBOUR_AFTER.match(after)
                or _NEIGHBOUR_BEFORE.search(before))


def credential_abbreviations(text: str) -> list[str]:
    """The credential abbreviations a text (a job post) names as whole words, in the lists' order: any of
    CREDENTIAL_ABBREVIATIONS, and one of AMBIGUOUS_CREDENTIALS only where it is named as a credential. They join the
    certification names the checks use, so one the person does not hold never stays in the skills or the text, even
    when the model did not list it ('CISSP required' -> ['CISSP'], 'PMP deals' -> [])."""
    named = {match.group(1) for match in _CREDENTIAL_WORD.finditer(text)
             if match.group(1) not in AMBIGUOUS_CREDENTIALS or in_credential_context(text, match.start(), match.end())}
    return [name for name in CREDENTIAL_ABBREVIATIONS + AMBIGUOUS_CREDENTIALS if name in named]


def _credential_key(item: str) -> str:
    """'CEHv12' and 'OSCP+' compare as 'ceh' and 'oscp': an exam version or a '+' names the same credential."""
    return _letters(re.sub(r"(?<=[A-Z])(?:\s?v\d{1,2}(?:\.\d)?|\+)$", "", item.strip()))


def names_credential(text: str, term: str, confirmed: bool = False) -> bool:
    """Whether a text names one certification term. An abbreviation also matches with a plural, a '+' or an exam
    version ('OSCP+', 'CEHv12'), and one that also names other things ('PMP', 'CISA') only where it is named as a
    credential ('Tracked CISA KEV advisories' names the agency), unless it is `confirmed`: the job post named it as a
    credential ('PMP required'), so 'applying PMP practices' names it too."""
    if term not in CREDENTIAL_ABBREVIATIONS + AMBIGUOUS_CREDENTIALS:
        return mentions(text, term)
    pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(term) + _CREDENTIAL_SUFFIX + r"(?![A-Za-z0-9+#])")
    return any(confirmed or term not in AMBIGUOUS_CREDENTIALS or in_credential_context(text, found.start(), found.end())
               for found in pattern.finditer(text))


def resolve_certifications(
    profile: Profile, picks: list[CertificationPick], today=None, most: int = MAX_CERTIFICATIONS
) -> tuple[list[Certification], list[CertificationChoice]]:
    """(printed, rows) for the model's picks, as a run made before layout 3 with Settings > Certifications section on
    read them (a new run prints every certification the person saved that has not expired, and has no rows). A pick is
    one of the person's own when its number points at one of their certifications, or when its name is one of theirs
    in another spelling: that certification is then printed exactly as the person wrote it, with its dates and its
    link. One of theirs that has expired is never printed (nor shown). Any other pick is a row the person can tick on
    the Tailor page, never printed on its own. Duplicates go; at most MAX_CERTIFICATIONS rows, in the model's order
    (best first), and at most `most` printed (3 in the two-page layout, PRINTED_CERTIFICATIONS; a run saved before it
    printed up to 4)."""
    own = profile.certifications
    rows: list[CertificationChoice] = []
    for pick in picks:
        name = clean_text(pick.name)[:CERT_NAME_LIMIT].strip()
        index = pick.candidate_index if 0 <= pick.candidate_index < len(own) else -1
        if index < 0 and name:
            index = next((i for i, cert in enumerate(own) if same_certification(cert.name, name)), -1)
        if index >= 0:
            cert = own[index]
            if is_expired(cert.expires, today):
                continue
            row = CertificationChoice(name=cert.name, issuer=cert.issuer, year=cert.year, expires=cert.expires,
                                      have=True, url=cert.url)
        elif name:
            row = CertificationChoice(name=name, issuer=clean_text(pick.issuer)[:CERT_NAME_LIMIT].strip())
        else:
            continue
        if any(same_certification(row.name, other.name) for other in rows):
            continue
        rows.append(row)
        if len(rows) == MAX_CERTIFICATIONS:
            break
    return printed_certifications(rows, most), rows


def printed_certifications(rows: list[CertificationChoice], most: int = MAX_CERTIFICATIONS) -> list[Certification]:
    """What the resume prints for these rows: the ones the person has, best first, at most `most` (the run's layout's:
    schemas.most_certifications, 3 since the two-page layout, 4 before), each with its link."""
    return [Certification(name=r.name, issuer=r.issuer, year=r.year, expires=r.expires, url=r.url)
            for r in rows if r.have][:most]


def change_certifications(profile: Profile, added: list[Certification], dropped: list[str]) -> None:
    """Remember ticks from the Tailor page on a profile (changed in place): `added` are certifications the person
    has (one that is already there in another spelling is not added twice, so its saved link is never changed);
    `dropped` are names of ones they unticked (every spelling of each goes)."""
    kept = [cert for cert in profile.certifications if not any(same_certification(cert.name, d) for d in dropped)]
    for cert in added:
        if not any(same_certification(cert.name, other.name) for other in kept):
            kept.append(cert.model_copy())
    profile.certifications = kept


def assert_certifications_held(resume: Resume) -> None:
    """The one rule that never bends: every printed certification is one the person has."""
    for cert in resume.certifications:
        if cert not in resume.profile.certifications:
            raise ValueError(f"'{cert.name}' is not one of the person's certifications, so it cannot be printed.")


def remove_certification_skills(resume: Resume, names: list[str]) -> list[str]:
    """Take certifications out of the skills list (changed in place): they are printed only in their own section,
    and only when the person has them. A group of certifications goes whole; a group left empty goes too. Returns
    what was removed."""
    terms = {_letters(term) for term in certification_terms(names)}
    removed: list[str] = []
    for group in resume.skills:
        if _CERT_GROUP.search(group.category):
            removed += group.skills
            group.skills = []
            continue
        kept = []
        for item in group.skills:
            certification = _letters(item) in terms or _credential_key(item) in terms or is_credential_phrase(item)
            (removed if certification else kept).append(item)
        group.skills = kept
    if removed and any(group.skills for group in resume.skills):
        resume.skills = [group for group in resume.skills if group.skills]
    return removed


def certification_mentions(resume: Resume, names: list[str]) -> list[tuple[str, str]]:
    """(where, name) for each certification named on the line under the name (the headline or a specialty), in the
    summary or in a bullet ('headline', 'summary', 'experience:<company_index>'): one of these names, or any credential
    claim ('AWS Certified Solutions Architect', 'AWS-certified', 'PMP certification'). Certifications belong only in
    their own section: a name in the text would claim one the person may not have, and unticking it on the Tailor page
    could not take it off the resume."""
    places = [("headline", resume.headline), *(("headline", item) for item in resume.specialties),
              ("summary", resume.summary)]
    places += [(f"experience:{exp.company_index}", bullet) for exp in resume.experience for bullet in exp.bullets]
    terms = certification_terms(names)
    # a name given on its own ('PMP', as credential_abbreviations finds it in the job post, or as saved) is confirmed;
    # one taken from a full name ('CISA' of 'Certified Information Systems Auditor') counts only as a credential
    confirmed = {name.strip() for name in names}
    found: list[tuple[str, str]] = []
    for where, text in places:
        for term in _named_in(text, terms, confirmed):
            if (where, term) not in found:
                found.append((where, term))
    return found


def _named_in(text: str, terms: list[str], confirmed: set[str]) -> list[str]:
    """The certification `terms` (certification_terms) and credential claims one text holds."""
    named = [term for term in terms if names_credential(text, term, term in confirmed)]
    named += [m.group(0).strip() for m in _CERT_CLAIM.finditer(text) if is_credential_phrase(m.group(0))]
    return named


def certifications_named(text: str, names: list[str]) -> list[str]:
    """The certification names and credential claims one text holds, as certification_mentions finds them: one of
    `names`, or any credential claim ('AWS-certified', 'PMP certification')."""
    return list(dict.fromkeys(_named_in(text, certification_terms(names), {name.strip() for name in names})))


# ------------------------------------------------------------------ merge
def build_resume(profile: Profile, out: TailorOutput, from_model: bool = True) -> Resume:
    """Raise ValueError (retried by the pipeline with this message) if the output cannot be used. The model's summary
    and bullets lose their dash punctuation; text the user typed in the editor (from_model=False) is kept as typed
    (run_checks notes its dashes)."""
    prose = clean_prose if from_model else clean_text
    sections = out.sections
    n = len(profile.companies)
    indices = [e.company_index for e in sections.experience]
    if sorted(indices) != list(range(n)):
        raise ValueError(
            f"`sections.experience` must have exactly one entry for each company_index 0..{n - 1} "
            f"(got {sorted(indices)})."
        )
    headline = clean_text(sections.headline)
    summary = prose(sections.summary)
    if not headline or not summary:
        raise ValueError("`headline` and `summary` must not be empty.")
    # each as written, without an empty one; the model's then follow the SPECIALTIES rule (rules.clean_specialties),
    # each read on its own where it wrote them as the line shows them ('LLM Agents & RAG | Healthcare'); a hand edit
    # stays as typed
    specialties = [item for item in (clean_text(part) for raw in sections.specialties
                                     for part in (raw.split("|") if from_model else [raw])) if item]

    skills: list[SkillGroup] = []
    seen: set[str] = set()
    for group in sections.skills:
        cleaned = []
        for raw in group.skills:
            for item in _examples_as_items(clean_text(raw)):  # "AI tools like Copilot, Cursor" -> the tools
                if item and item.lower() not in seen:
                    seen.add(item.lower())
                    cleaned.append(item)
        if cleaned and clean_text(group.category):
            skills.append(SkillGroup(category=clean_text(group.category), skills=cleaned))
    if not skills:
        raise ValueError("`skills` must contain at least one group with skills.")

    experience: list[ResumeExperience] = []
    for entry in sorted(sections.experience, key=lambda e: e.company_index):
        title = clean_text(entry.job_title)
        bullets = [b for b in (prose(_BULLET_LEAD.sub("", x)) for x in entry.bullets) if b]
        if not title or len(title) > 80:
            raise ValueError(f"Job title for company_index {entry.company_index} is empty or too long.")
        if not bullets:
            raise ValueError(f"company_index {entry.company_index} has no bullets.")
        experience.append(ResumeExperience(company_index=entry.company_index, job_title=title, bullets=bullets))

    resume = Resume(profile=profile.model_copy(deep=True), headline=headline, specialties=specialties, summary=summary,
                    skills=skills, experience=experience)
    assert_fixed_fields_intact(profile, resume)
    return resume


_INDEX_LABEL = re.compile(r"^\s*\[\d+\]\s*")
_FIELD_LABEL = re.compile(r"^\s*(?:headline|specialties|summary)\s*:\s*", re.IGNORECASE)
# An edit whose text is clearly another bullet of the same employer rewritten (it shares at least half its words,
# and clearly more than with the bullet it claims to replace) points at the wrong bullet_index.
SHIFT_MIN_OVERLAP, SHIFT_MARGIN = 0.5, 0.2


def _overlap(a: str, b: str) -> float:
    words_a = {w.lower() for w in _WORD.findall(a)}
    words_b = {w.lower() for w in _WORD.findall(b)}
    return len(words_a & words_b) / len(words_a | words_b) if words_a | words_b else 0.0


def apply_revision(out: TailorOutput, draft: Resume, rev: TailorRevision) -> TailorOutput:
    """The first answer with a fix applied: `draft` is the resume made from `out` (cleaned, titles corrected) and
    exactly what the model was shown; `rev` lists only what changes, so everything else comes from `draft`. The
    analysis, the career plan and the number of bullets stay as they are. Raises ValueError for an edit that
    cannot be applied as meant, so the caller keeps the first draft. Neither input is changed."""
    bullets = {exp.company_index: list(exp.bullets) for exp in draft.experience}
    originals = {index: list(items) for index, items in bullets.items()}
    titles = {exp.company_index: exp.job_title for exp in draft.experience}
    for change in rev.titles:
        if change.company_index not in titles:
            raise ValueError(f"titles: there is no company_index {change.company_index}.")
        if change.job_title.strip():
            titles[change.company_index] = change.job_title
    seen: set[tuple[int, int]] = set()
    for change in rev.bullets:
        where = f"company_index {change.company_index}, bullet_index {change.bullet_index}"
        current = bullets.get(change.company_index)
        if current is None or not 0 <= change.bullet_index < len(current):
            raise ValueError(f"bullets: there is no bullet at {where}.")
        if (change.company_index, change.bullet_index) in seen:
            raise ValueError(f"bullets: {where} is changed twice.")
        seen.add((change.company_index, change.bullet_index))
        text = _INDEX_LABEL.sub("", change.text).strip()
        if not text:
            continue
        own = originals[change.company_index]
        target = _overlap(text, own[change.bullet_index])
        for other_index, other in enumerate(own):
            other_overlap = _overlap(text, other)
            if other_index != change.bullet_index and other_overlap >= SHIFT_MIN_OVERLAP \
                    and other_overlap >= target + SHIFT_MARGIN:
                raise ValueError(f"bullets: the new text for {where} rewrites bullet_index {other_index} instead.")
        current[change.bullet_index] = text
    skills = [SkillGroup(category=group.category, skills=list(group.skills)) for group in draft.skills]
    for change in rev.skill_changes:
        old, new = clean_text(change.old).lower(), clean_text(change.new)
        for group in skills:
            group.skills = [new if item.lower() == old else item for item in group.skills if item.lower() != old or new]
    # given back as the draft shows them ('Specialties: LLM Agents & RAG | Healthcare', or '(none)'): each one on its
    # own, without the label; none at all keeps the draft's
    parts = (part.strip() for raw in rev.specialties for part in _FIELD_LABEL.sub("", raw).split("|"))
    specialties = [part for part in parts if part and part.lower() != "(none)"]
    sections = TailoredSections(
        headline=_FIELD_LABEL.sub("", rev.headline).strip() or draft.headline,
        specialties=specialties or list(draft.specialties),  # [] keeps the draft's
        summary=_FIELD_LABEL.sub("", rev.summary).strip() or draft.summary,
        skills=skills,
        experience=[ExperienceOut(company_index=i, job_title=titles[i], bullets=bullets[i]) for i in sorted(bullets)],
    )
    return out.model_copy(update={"sections": sections})


def assert_fixed_fields_intact(original: Profile, resume: Resume) -> None:
    if resume.profile.model_dump() != original.model_dump():
        raise ValueError("Fixed profile fields (name, contact, companies, dates, education, certifications) were "
                         "altered.")
    if [e.company_index for e in resume.experience] != list(range(len(original.companies))):
        raise ValueError("Experience entries no longer map one-to-one onto the profile's companies.")


# ------------------------------------------------------------------ text helpers
def resume_text(resume: Resume) -> str:
    """Everything a job site's keyword scan reads: the line under the name (the headline and its specialties), the
    summary, the skills, the titles, the bullets and the printed certifications."""
    parts = [resume.headline, *resume.specialties, resume.summary]
    for group in resume.skills:
        parts.append(group.category)
        parts.extend(group.skills)
    for exp in resume.experience:
        parts.append(exp.job_title)
        parts.extend(exp.bullets)
    parts.extend(cert.name for cert in resume.certifications)  # a printed certification the posting names is found
    return "\n".join(parts)


def contains_term(text: str, term: str) -> bool:
    term = term.strip()
    if not term:
        return False
    pattern = rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9+#])"
    flags = 0 if len(term) <= 3 else re.IGNORECASE
    return re.search(pattern, text, flags) is not None


def either_spelling(word: str) -> str:
    """A regex for the word in both spelling styles; punctuation inside it stays literal ('modeling/warehousing',
    "Organization's", '(search')."""
    parts = []
    for piece in re.split(r"([A-Za-z]+)", word):
        forms = spelling.twins(piece) if piece.isalpha() else frozenset()
        if len(forms) > 1:
            parts.append("(?:" + "|".join(sorted(map(re.escape, forms))) + ")")
        elif piece:
            parts.append(re.escape(piece))
    return "".join(parts)


def _word_pattern(word: str, last: bool) -> str:
    """One word of a term, in either spelling style ('optimisation' ~ 'optimization'); the last one also matches its
    plural or singular ('API' ~ 'APIs', 'pipelines')."""
    if not word.isalpha():  # 'Node.js', 'CI/CD' stay literal; each part of 'modeling/warehousing' in either spelling
        return either_spelling(word)
    forms = spelling.twins(word) if len(word) > 3 else ()  # 'DATA MODELING' too: the match ignores case
    if len(forms) > 1:
        return "(?:" + "|".join(_one_word_pattern(form, last) for form in sorted(forms)) + ")"
    return _one_word_pattern(word, last)


def _one_word_pattern(word: str, last: bool) -> str:
    if not last:
        return re.escape(word)
    if word.isupper() or len(word) <= 3:  # acronyms: 'API' ~ 'APIs'
        return re.escape(word) + "s?"
    if word.lower().endswith("ss"):
        return re.escape(word) + "(?:es)?"
    if word.lower().endswith("s"):
        return re.escape(word[:-1]) + "(?:s|es)?"
    return re.escape(word) + "(?:s|es)?"


def _term_regex(term: str, case_sensitive: bool | None = None) -> re.Pattern | None:
    words = [w for w in re.split(r"[\s-]+", term.strip()) if w]
    if not words:
        return None
    body = r"[\s-]+".join(_word_pattern(w, i == len(words) - 1) for i, w in enumerate(words))
    if case_sensitive is None:
        case_sensitive = len(term.strip()) <= 3
    return re.compile(rf"(?<![A-Za-z0-9]){body}(?![A-Za-z0-9+#])", 0 if case_sensitive else re.IGNORECASE)


def mentions(text: str, term: str, case_sensitive: bool | None = None) -> bool:
    """contains_term, tolerant of the forms an ATS also matches: hyphen or space between words
    ('event-driven' ~ 'event driven') and a plural or singular last word ('REST APIs' ~ 'REST API')."""
    pattern = _term_regex(term, case_sensitive)
    return pattern is not None and pattern.search(text) is not None


def mention_count(text: str, term: str) -> int:
    """How many times `mentions` would find the term."""
    pattern = _term_regex(term)
    return len(pattern.findall(text)) if pattern else 0


def _unique(terms: list[str]) -> list[str]:
    out: list[str] = []
    for term in terms:
        term = term.strip()
        if term and term.lower() not in {t.lower() for t in out}:
            out.append(term)
    return out


def evidence_text(resume: Resume) -> str:
    """Where a skill counts as shown, not just listed: the summary and the bullets."""
    return "\n".join([resume.summary, *(b for exp in resume.experience for b in exp.bullets)])


def unshown_must_haves(resume: Resume, analysis: JDAnalysis) -> tuple[list[str], list[str]]:
    """(absent, listed_only): must-have terms found nowhere in the resume, and ones that appear only in the
    skills list, the line under the name (the headline and its specialties) or titles but in no summary sentence or
    bullet."""
    evidence, everything = evidence_text(resume), resume_text(resume)
    absent, listed_only = [], []
    for term in _unique(analysis.must_have_skills):
        if mentions(evidence, term):
            continue
        (listed_only if mentions(everything, term) else absent).append(term)
    return absent, listed_only


# ------------------------------------------------------------------ checks
def keyword_coverage(resume: Resume, analysis: JDAnalysis) -> Coverage:
    terms = _unique([*analysis.must_have_skills, *analysis.keywords])
    text = resume_text(resume)
    found = [t for t in terms if mentions(text, t)]
    missing = [t for t in terms if t not in found]
    _absent, listed_only = unshown_must_haves(resume, analysis)
    return Coverage(
        score=round(len(found) / len(terms), 3) if terms else 0.0, found=found, missing=missing,
        skills_only=listed_only,
    )


KEYWORD_MATCH_AIM = 0.8  # a match this good or better: the Tailor page's keyword chip is green
KEYWORD_REWRITE = 51  # prompt v51: a draft under KEYWORD_MATCH_AIM gets the rewrite pass with its missing keywords


def keyword_gaps(resume: Resume, analysis: JDAnalysis, names: list[str] | tuple = (),
                 prompt_version: str | None = None) -> list[str]:
    """The job post's keywords and must-haves found nowhere in the resume, when it matches under KEYWORD_MATCH_AIM of
    them (keyword_coverage), for a run made since prompt v51 (None: a new run; see made_since): the rewrite pass names
    them. Never a certification (`names`, or plainly a credential): it is never worked into the text. [] when the
    match is good enough, or for an older run."""
    if not made_since(prompt_version, KEYWORD_REWRITE):
        return []
    coverage = keyword_coverage(resume, analysis)
    if coverage.score >= KEYWORD_MATCH_AIM:
        return []
    return [term for term in coverage.missing if not names_certification(term, list(names))]


SUMMARY_WORDS = (45, 60)  # the summary the prompt asks for (SUMMARY rule, prompt v45): 3 sentences, 4 lines at most
SUMMARY_AIM = "{}-{}".format(*SUMMARY_WORDS)
MIN_SUMMARY_WORDS = 40  # fewer words: a thin summary (thin_text_problems, ats_lint)
# Runs made with prompts v38-v44 (the one-page rule): 2-3 sentences of 30-40 words in 3 lines at most, thin under 25
SUMMARY_WORDS_V38, MIN_SUMMARY_WORDS_V38 = (30, 40), 25
MIN_BULLET_WORDS = 15  # fewer: a thin bullet, in a run made before prompt v56 (min_bullet_words)
# Since prompt v56 a bullet fills one full line or two (rules.short_endings measures it): a line holds about 15 words at
# the design's sizes, so a full one-line bullet may have 11 or 12; fewer than 10 is a thin bullet. Two full lines hold
# about 26-32 words, and up to 40 short ones: more is a long bullet (ats_lint; rules.long_text measures 3 lines)
MIN_LINE_BULLET_WORDS, MAX_LINE_BULLET_WORDS = 10, 40
WEAK_OPENERS = (
    "responsible for", "worked on", "helped", "assisted", "participated in", "involved in", "utilized", "utilised",
    "build and maintain", "built and maintained",
)
# whole words only: 'Helped' opens a duty list, 'Helpdesk' does not
_WEAK_OPENER = re.compile(r"^\s*(?:" + "|".join(re.escape(opener) for opener in WEAK_OPENERS) + r")\b",
                          re.IGNORECASE)


def opens_weakly(text: str) -> bool:
    """Whether a bullet opens with one of WEAK_OPENERS ('Responsible for', 'Helped', 'Worked on')."""
    return bool(_WEAK_OPENER.match(text))


PLAN_B_TAILORED_JOBS = 3  # Plan B tailors the most recent jobs; older ones keep their projects, lightly reworded


def tailored_jobs(resume: Resume, plan: str = "A") -> list[ResumeExperience]:
    """The jobs the checks on figures and wording read: all of them, or in Plan B (`plan`) the PLAN_B_TAILORED_JOBS
    most recent, since older jobs keep their original bullets' projects and words, with little added."""
    return resume.experience[:PLAN_B_TAILORED_JOBS] if plan == "B" else resume.experience


def min_bullet_words(prompt_version: str | None = None) -> int:
    """The fewest words a bullet of a run made with `prompt_version` has before it is thin (None: a new run): 10 since
    prompt v56, whose full one-line bullet may have 11 or 12 (MIN_LINE_BULLET_WORDS), 15 before it (MIN_BULLET_WORDS,
    the 15-22 words rule)."""
    return MIN_LINE_BULLET_WORDS if full_lines(prompt_version) else MIN_BULLET_WORDS


def thin_text_problems(resume: Resume, plan: str = "A", prompt_version: str | None = None) -> list[str]:
    """Signs of a weak draft: a short summary, two or more thin bullets (under min_bullet_words of the run's prompt,
    `prompt_version`; None: a new run), bullets that open like a duty list. In Plan B (`plan`) only the most recent
    jobs' bullets count (tailored_jobs)."""
    problems: list[str] = []
    words = word_count(resume.summary)
    if words < MIN_SUMMARY_WORDS:
        problems.append(f"the summary has only {words} words")
    bullets = [b for exp in tailored_jobs(resume, plan) for b in exp.bullets]
    fewest = min_bullet_words(prompt_version)
    thin = [b for b in bullets if word_count(b) < fewest]
    if len(thin) >= 2:
        problems.append(
            f"{len(thin)} bullets are under {fewest} words (" + "; ".join(f"'{b}'" for b in thin[:3]) + ")"
        )
    weak = [b for b in bullets if _WEAK_OPENER.match(b)]
    if weak:
        problems.append("these bullets open like a duty list: " + "; ".join(f"'{b}'" for b in weak[:3]))
    return problems


# A capitalized pronoun counts only where a sentence starts, and a lowercase one never inside a hyphenated word,
# so standard names stay fine: 'Know Your Customer (KYC)', 'Bring Your Own Device', 'pay-as-you-go'.
_POSTING_VOICE = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:You|Your|Yours|Yourself|We|Our|Ours)\b(?!-)"
    r"|(?<![\w-])(?:you|your|yours|yourself|we|our|ours)(?![\w-])"
)


MIN_COPIED_WORDS = 4  # a run of four words shared with the posting is a copied sentence piece, not a keyword
MIN_COPIED_CONTENT = 3  # ... when at least three of them carry meaning
MIN_COPIED_PROSE = 2  # ... and at least two of those are not keywords: the JD's keywords are meant to be matched
MIN_COPIED_FOR_RETRY = 2  # one copied run is only noted; two or more are worth the single fix round


_WORD_PART = re.compile(r"[A-Za-z][\w+#]*")  # a hyphen splits: 'end-to-end' is matched as 'end to end'
_VOWEL = re.compile(r"[aeiouy]")


def _word_spans(text: str) -> list[tuple[str, int, int]]:
    """(lowercase word, start, end) for each word, and each part of a hyphenated word."""
    return [(m.group(0).lower(), m.start(), m.end()) for m in _WORD_PART.finditer(text)]


def _in_either_spelling(item: str, text: str) -> bool:
    """The item appears in the text, in either spelling style (a JD skill the run spelled the other way)."""
    return item.lower() in text.lower() or spelling.us_text(item) in spelling.us_text(text)


def _stem(word: str) -> str:
    """One form for 'contribute', 'contributes', 'contributed' and 'contributing' (and 'identify', 'identified';
    'focus', 'focused'; 'need', 'needed'), so a copy is found in any tense, and in either spelling style
    ('optimised' ~ 'optimized')."""
    word = spelling.us_word(word)
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "e", "s"):
        stem = word[:-len(suffix)]
        if word.endswith(suffix) and len(stem) >= 2 and _VOWEL.search(stem):
            if not (suffix == "s" and stem.endswith("u")) and not (suffix == "ed" and stem.endswith("e")):
                word = stem  # but 'focus' and 'need' are not 'focu' + s and 'ne' + ed
            break
    return word[:-1] if len(word) > 3 and word[-1] == word[-2] else word  # 'debugged' -> 'debugg' -> 'debug'


def copied_posting_spans(resume: Resume, jd: str, analysis: JDAnalysis) -> list[str]:
    """Pieces of the summary and the bullets copied word for word (in any tense) from the job description: runs of
    4+ words found in it, holding at least 3 meaningful words of which at least 2 are not keywords. Keywords (the
    JD's, the target role and the resume's own skills) may be used as they are, so a run made of them ('TypeScript,
    React and PostgreSQL', 'Senior Backend Engineer with') is fine. Overlapping runs are reported once."""
    posting = [_stem(word) for word, _start, _end in _word_spans(clean_text(jd))]
    n = MIN_COPIED_WORDS
    shared = {tuple(posting[i:i + n]) for i in range(len(posting) - n + 1)}
    terms = [*analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords,
             *(item for group in resume.skills for item in group.skills)]
    known = {_stem(word) for term in [*clean_terms(terms), analysis.target_role, analysis.general_role]
             for word, _start, _end in _word_spans(term)}
    places = [("summary", resume.summary)] + [
        (resume.profile.companies[exp.company_index].name, bullet) for exp in resume.experience for bullet in exp.bullets
    ]
    found: list[str] = []
    for where, text in places:
        words = _word_spans(text)
        stems = [_stem(word) for word, _start, _end in words]
        runs: list[list[int]] = []
        for i in range(len(words) - n + 1):
            if tuple(stems[i:i + n]) in shared:
                if runs and i <= runs[-1][1] + 1:  # windows that overlap or touch become one run
                    runs[-1][1] = i + n - 1
                else:
                    runs.append([i, i + n - 1])
        for first, last in runs:  # judged as a whole: 'Improve the patient experience across all touchpoints'
            content = {stems[j] for j in range(first, last + 1) if words[j][0] not in _SMALL_WORDS}
            if len(content) >= MIN_COPIED_CONTENT and len(content - known) >= MIN_COPIED_PROSE:
                found.append(f"'{text[words[first][1]:words[last][2]]}' ({where})")
    return found


def skill_phrase_problems(resume: Resume) -> list[str]:
    """Skills-list items written as a piece of the posting's prose ('advanced SQL statements', 'AWS-hosted
    systems') rather than as the keyword itself ('SQL', 'AWS'). Lists are already split into their items."""
    return [item for group in resume.skills for item in group.skills if not is_keyword(item)]


def posting_voice_problems(resume: Resume) -> list[str]:
    """Summary sentences and bullets that talk like the posting ("Refine your craft by..."): a resume never
    says you, your, we or our, so these were copied from the JD."""
    texts = [resume.summary, *(b for exp in resume.experience for b in exp.bullets)]
    return [text for text in texts if _POSTING_VOICE.search(text)]


MAX_PHRASE_REPEATS = 2
MIN_PHRASE_WORDS = 3  # 'modern software development', 'test-driven development'; not 'Spring Boot' or 'REST APIs'
_NAME_JOINERS = {"on", "of", "and", "for", "the", "&", "to", "in", "with"}


def _looks_like_name(term: str) -> bool:
    """'Azure Data Factory', 'Ruby on Rails', 'Microsoft Power BI': every main word capitalized, so a product or
    tool, which recurs wherever it was really used. The JD's spelling is kept, and descriptive phrases are lowercase."""
    words = [w for w in re.split(r"[\s-]+", term.strip()) if w and w.lower() not in _NAME_JOINERS]
    return bool(words) and all(w[:1].isupper() or w[:1].isdigit() for w in words)


def repeated_phrase_problems(resume: Resume, analysis: JDAnalysis) -> list[str]:
    """Descriptive JD phrases of three or more words used more than twice in the summary and bullets: keyword
    stuffing. Hyphen-joined parts count as words, as in matching ('test-driven development' is three)."""
    evidence = evidence_text(resume)
    terms = [t for t in _unique([*analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords])
             if len(re.split(r"[\s-]+", t.strip())) >= MIN_PHRASE_WORDS and not _looks_like_name(t)]
    problems = []
    for term in terms:
        count = mention_count(evidence, term)
        if count > MAX_PHRASE_REPEATS:
            problems.append(f"'{term}' ({count} times)")
    return problems


_QUALITY_WORDS = re.compile(
    r"\b(scalable(?!\s+vector\s+graphics)|maintainable|low[\s-]+maintenance|high[\s-]+quality"
    r"|robust(?!\s+(?:control|optimi[sz]ation|statistics|regression)\b)|reliable)\b",
    re.IGNORECASE,
)


def quality_skill_problems(resume: Resume) -> list[str]:
    """Skills-list items that are qualities or outcomes ('High-Quality Code', 'Scalable and Maintainable
    Applications') rather than something a person uses or does."""
    return [skill for group in resume.skills for skill in group.skills if _QUALITY_WORDS.search(skill)]


# Words that make a resume read as machine-written or as marketing copy (the prompt's PLAIN WORDS rule). Words
# with an everyday technical meaning stay allowed: orchestration (Kubernetes), dynamic (pricing), enhance.
_BUZZ = re.compile(
    r"\b(?:leverag(?:e|ed|es|ing)|utili[sz](?:e|ed|es|ing|ation)|spearhead(?:ed|s|ing)?|seamless(?:ly)?|robust(?:ly|ness)?"
    r"|cutting[\s-]edge|state[\s-]of[\s-]the[\s-]art|synerg(?:y|ies|istic)|holistic(?:ally)?|innovative|transformative"
    r"|pivotal|paradigm|best[\s-]in[\s-]class|world[\s-]class|game[\s-]chang(?:er|ing)|delv(?:e|ed|es|ing)"
    r"|foster(?:ed|s|ing)?|empower(?:ed|s|ing|ment)?|meticulous(?:ly)?|plethora|myriad|in order to|a wide range of)\b",
    re.IGNORECASE,
)
# A vague result says nothing a recruiter can check ("improved operational efficiency", "increased decision making"):
# a recruiter's advice is to say what changed instead ("cut weekly reporting from 8 hours to 2"). Specific nouns stay
# allowed: query performance, developer productivity, energy efficiency, visibility into failed payments.
_VAGUE_VERB = (r"(?:improv(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|enhanc(?:e|es|ed|ing)|boost(?:s|ed|ing)?"
               r"|dr(?:ive|ives|ove|iving|iven)|strengthen(?:s|ed|ing)?|optimi[sz](?:e|es|ed|ing)"
               r"|maximi[sz](?:e|es|ed|ing)|elevat(?:e|es|ed|ing))")
_VAGUE_QUAL = (r"(?:(?:overall|operational|organi[sz]ational|business|team|process|system|cross[\s-]functional"
               r"|cross[\s-]team|company[\s-]wide|workflow|general|data[\s-]driven)\s+)?")
# A technical term, not a result: 'performance tests', 'value objects', 'value-based pricing', 'value based care',
# 'performance-critical'; 'alignment based on shared OKRs' is still vague
_COMPOUND = (r"(?!-\w)(?!\s+(?:objects?|types?|at\s+risk|streams?|tests?|testing|reviews?|schemas?|insights|accuracy"
             r"|scores?|pages?|cache|caching|monitoring|metrics|profiling|tuning|engineering|budgets?|dashboards?"
             r"|regressions?|bottlenecks?|benchmarks?|tooling|alert(?:s|ing)|observability|management|reporting|reports"
             r"|logging|tracking|analytics|analysis|attribution|tools|features|baselines|slos"
             r"|based(?!\s+(?:on|upon|around|off)\b))\b)")
# 'the performance of the checkout API' names what got better; 'the efficiency of our operations' does not. A word
# for people is the owner after any two words ('the data engineering team'); operations, functions, groups and units
# only after a determiner or an organisation's word ('our operations', 'business operations'), never after a
# technical one ('CRUD operations', 'AWS Lambda functions'). The owner ends its noun phrase: 'the business logic
# layer', "the company's order API" and 'business-critical reports' are specific.
_ORG_WORD = (r"(?:business|company|corporate|commercial|day[\s-]to[\s-]day|daily|core|internal|global|regional"
             r"|cross[\s-]functional|back[\s-]office|front[\s-]?line|finance|financial|sales|marketing|hr|it|people"
             r"|support|customer|engineering|operating)\s+")
_OWNER_ENDS = (r"(?![\w'’-])(?!\s+(?!(?:by|with|for|in|of|on|at|to|from|across|between|into|via|over|under|through"
               r"|throughout|within|without|during|using|after|before|around|since|than|as|and|or|but|so|while|when"
               r"|where|which|that|who|whose|because|thanks|each|every|i|we|they|you)\b)[a-z])")
_GENERIC_OWNER = (r"(?:(?:the|our|its|their|your|my|his|her|all)\s+)?(?:[\w&.-]+['’]s\s+)?"  # "Northwind's"
                  r"(?:(?:entire|whole|overall|wider|broader)\s+)?"  # an intensifier is not one of the two words
                  r"(?:(?:(?!(?:by|with|for|in|of|on|at|to|from|across|between|into|via)\b)[\w&-]+\s+){0,2}?"
                  r"(?:teams?|staff|employees|people|company|companies|business(?:es)?|organi[sz]ations?|orgs?"
                  r"|departments?|stakeholders|firm|divisions?)"
                  rf"|(?:{_ORG_WORD}){{0,2}}(?<!\bof\s)(?:operations|functions?|groups?|units?)){_OWNER_ENDS}")
_VAGUE_NOUN = (r"(?:efficienc(?:y|ies)|productivity|decision[\s-]making|collaboration|visibility(?!\s+into\b)|alignment"
               r"|effectiveness|outcomes|agility|performance|results|engagement|value|excellence)"
               rf"(?!\s+of\b(?!\s+{_GENERIC_OWNER})){_COMPOUND}")
# Can be made specific by a figure in the same clause: 'improved team productivity from 11 to 13 tickets a sprint'
_VAGUE_RESULT = re.compile(
    rf"(?<![\w-]){_VAGUE_VERB}\s+(?:(?:the|its|their)\s+)?{_VAGUE_QUAL}{_VAGUE_NOUN}\b"  # not 'event-driven ...'
    r"|\bstreamlin(?:e|es|ed|ing)\s+(?:(?:the|its|their|\w+)\s+)?(?:process(?:es)?|operations|workflows?|procedures)\b"
    rf"{_COMPOUND}", re.IGNORECASE)
# Cliches whatever follows them: 'Results-driven Data Engineer with 7+ years ...' is no more specific for the figure
_VAGUE_CLICHE = re.compile(
    r"\bdata[\s-]driven\s+decision[\s-]making\b|\boperational\s+excellence\b|\bresults[\s-]driven\b"
    rf"|\bdeliver(?:s|ed|ing)?\s+(?:(?:strong|measurable|tangible|significant|real)\s+)?results\b{_COMPOUND}"
    rf"|\badd(?:s|ed|ing)?\s+(?:(?:significant|real|tangible)\s+)?value\b{_COMPOUND}", re.IGNORECASE)
# A figure that measures something: not a year (2024, the 2010s) unless a count follows ('2047 requests'), no digit
# inside a name (Q3, S3, EC2, B2B, GPT-4, Web3), and no number that names a version, a standard or a product (Java 17,
# SOC 2, Fortune 500, 5G, 2FA, 24/7, 1:1s) unless a measure follows. 'sub-50ms', 'top-10' and '(-38%)' are figures.
_MEASURE = re.compile(r"(?:(?<![\w-])|(?<=[\s(\[]-)|(?<=\bsub-)|(?<=\btop-)|(?<=\bunder-)|(?<=\bover-)|(?<=\bnear-))"
                      r"([$€£]?)(\d+(?:[.,]\d+)*(?:[/:]\d+)?)([A-Za-z]*)", re.IGNORECASE)
_NAME_NUMBER = re.compile(r"[2-6]G|[23]D|2FA|[1-3]P|24/7|1:1s?")  # not '16G heaps' or '40ms'
# 'to Java 17', 'with SOC 2'; but a metric's value ('NPS 52', 'CSAT 4.7') and a rank ('Top 10') are figures
_NAME_BEFORE_NUMBER = re.compile(r"(?:[^\s.!?:;]\s+|\()(?!(?:NPS|CSAT|DAU|MAU|ARR|MRR|GMV|AOV|LTV|CAC|CTR|MTTR|SLA"
                                 r"|Top)\s)[A-Z](?:[\w#+.]*[\w#+])?\s+$")
_YEAR_NUMBER = re.compile(r"(?:19|20)\d\d(?:/(?:19|20)?\d\d)?|(?:19|20)\d0s")  # 2024, 2024/25, the 2010s
_FAST_UNIT = r"ms|µs|μs|milliseconds?|microseconds?|seconds?|secs?|minutes?|mins?"
_TIME_SPAN_UNIT = rf"{_FAST_UNIT}|hours?|hrs?|days?|weeks?|months?"
_MEASURE_WORD = re.compile(rf"(?:\s+[\w-]+)?\s+(?:{_TIME_SPAN_UNIT}|quarters?|years?|points?|pts|percent|users|people|ftes?)\b",
                           re.IGNORECASE)  # 'saving Finance 120 hours'
_COUNT_WORD = re.compile(  # '1900-person', '2047 requests per second', '1938 concurrent users'
    rf"-[a-z]|(?:\s+[\w-]+)?\s+(?:{_TIME_SPAN_UNIT}|per|percent|[kmgt]b|rps|qps|tps|requests|users|tickets|customers|clients"
    r"|servers|nodes|records|rows|events|orders|transactions|queries|jobs|accounts|people|employees|staff|agents"
    r"|engineers|students|patients|members|merchants|stores|sites|locations|devices|endpoints|pages|documents|files"
    r"|calls|messages|emails|items|products|skus|hosts|instances|pods|builds|deployments|sessions|visits|visitors"
    r"|subscribers|leads|deals|shipments|invoices|claims|cases|seats|licen[cs]es|vendors|suppliers|connections"
    r"|threads|partitions|shards|containers|vms|cores|tables|pipelines|repos|repositories|services|microservices"
    r"|apis|lines|alerts|incidents|tasks|units|packages|parcels|responses|applicants|candidates)\b", re.IGNORECASE)
# 'the catalog search delivers results in 90 ms': query results and their speed, not the 'delivered results' cliche
_SPEED = re.compile(rf"(?<![\w.,])(?!(?:19|20)\d0s\b)\d[\d.,]*(?:\s?(?:{_FAST_UNIT})|s)\b|\breal[\s-]time\b",
                    re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"[.;](?:\s|$)|,\s+(?:and|but|while)\b")
_CLAUSE_WINDOW = 300  # characters read for a figure: a whole bullet, and linear time on any text
# ', procurement' right before ', and payroll': that ', and' closes a list ('across finance, procurement, and payroll')
_LIST_ITEM = r"(?!(?:and|or|then)\b)(?:[^\s,;]+\s+){0,3}[^\s,;]+"
_LAST_ITEM = re.compile(rf",\s+{_LIST_ITEM}$")
_ONLY_ITEMS = re.compile(rf"(?:,\s+(?!\w+ing\b){_LIST_ITEM})+")  # ', release cadence', not ', cutting reviews'
# 'U.S.', 'e.g.', 'Inc.': the full stop of an abbreviation ends no sentence when a lowercase word or a figure follows
# ('across U.S. warehouses by 18%'); 'in the U.S. Cut pick time ...' starts a new one
_CLAUSE_ABBREVIATION = re.compile(r"(?<![\w.])(?:[a-z]\.){2,}$|\b(?:inc|ltd|co|corp|vs|approx|etc|incl|est)\.$", re.IGNORECASE)
_SAME_SENTENCE = re.compile(r"\s+[a-z\d$€£]")
_ING_CLAUSE = re.compile(r",\s+(?:and\s+)?(?!during\b)[a-z]{4,}ing\b")  # ", ensuring ...", ", and enabling ..."
MAX_ING_CLAUSES = 2  # a third in one bullet reads as a template
_LETTER_GAP = re.compile(r"(?<=[.!?])\s+")  # where a cover letter's sentences may end
MIN_PLAIN_PROBLEMS_FOR_RETRY = 2  # one stray word is only noted; it is not worth a model call


def _abbreviation_stop(text: str, stop: int) -> bool:
    """The full stop at `stop` ends an abbreviation, not the sentence: a lowercase word or a figure follows it."""
    return (text.startswith(".", stop) and _SAME_SENTENCE.match(text, stop + 1) is not None
            and _CLAUSE_ABBREVIATION.search(text, max(0, stop - 12), stop + 1) is not None)


def _clause(text: str, end: int) -> str:
    """The rest of the clause after `end`: up to '. ', '; ' or ', and/but/while' that starts a new clause. Neither an
    abbreviation ('U.S. warehouses') nor the ', and' that closes a list after the phrase ('across finance, procurement,
    and payroll') ends it. A list that the phrase itself starts does ('improved team productivity, release cadence,
    and on-call health'): a figure after it belongs to the last item."""
    rest = text[end:end + _CLAUSE_WINDOW]
    if text[end + _CLAUSE_WINDOW:end + _CLAUSE_WINDOW + 1].strip():  # no word cut in half: '20' of '2024' is no figure
        rest = rest[:re.search(r"\S*$", rest).start()]
    for found in _CLAUSE_BREAK.finditer(rest):
        stop = found.start()
        if _abbreviation_stop(rest, stop) or (
                found.group(0).endswith("and") and _LAST_ITEM.search(rest, max(0, stop - 80), stop)
                and not _ONLY_ITEMS.fullmatch(rest, 0, stop)):
            continue
        return rest[:stop]
    return rest


def _is_figure(text: str, number: re.Match, stop: int) -> bool:
    """`number`, a _MEASURE match in `text` inside a clause that ends at `stop`, measures something."""
    currency, digits, letters = number.groups()
    if currency or text.startswith(("%", "+"), number.end()):
        return True  # $41K, 40%, 2000+
    if _NAME_NUMBER.fullmatch(digits + letters) or (
            not letters and _NAME_BEFORE_NUMBER.search(text, max(0, number.start() - 40), number.start())):
        return _MEASURE_WORD.match(text, number.end(), stop) is not None  # SOC 2; but 'saving Finance 120 hours'
    if _YEAR_NUMBER.fullmatch(digits + letters):
        return _COUNT_WORD.match(text, number.end(), stop) is not None  # 'in 2024'; but '2047 requests per second'
    return True


def _measured(text: str, end: int) -> bool:
    """A real figure follows in the same clause, so the result is specific: 'improved team productivity by 18.2%, from
    11 to 13 tickets a sprint'. Never a year, a name like 'Q3', 'GPT-4' or 'Java 17', or a figure after ', and'."""
    stop = end + len(_clause(text, end))
    return any(_is_figure(text, number, stop) for number in _MEASURE.finditer(text, end, stop))


def _literal_delivery(text: str, match: re.Match) -> bool:
    """Bare 'delivers results' with a speed figure or 'real time' in its clause: a system that returns results."""
    return (re.fullmatch(r"deliver(?:s|ed|ing)?\s+results", match.group(0), re.IGNORECASE) is not None
            and _SPEED.search(_clause(text, match.end())) is not None)


def _posting_phrase(phrase: str, terms: list[str]) -> bool:
    """The phrase is itself one of the posting's terms (never 'results-driven', a cliche in any posting)."""
    return not re.match(r"results[\s-]driven", phrase, re.IGNORECASE) and any(mentions(term, phrase) for term in terms)


def _plain_problems(places: list[tuple[str, str]], exempt: list[str] | None = None) -> list[str]:
    """Buzzwords and vague results in each (where, text), and texts that chain three or more '-ing' clauses. A vague
    phrase that is itself one of the posting's terms (`exempt`: it asks for "operational excellence") is the keyword
    the posting wants; with a verb in front ("improved operational excellence") it is still vague. One phrase is one
    problem: the cliche inside a vague result already reported ('Drove operational excellence') is not counted again."""
    problems: list[str] = []
    for where, text in places:
        problems += [f"'{match.group(0)}' ({where})" for match in _BUZZ.finditer(text)]
        vague = [match for match in _VAGUE_RESULT.finditer(text)
                 if not _measured(text, match.end()) and not _posting_phrase(match.group(0), exempt or [])]
        reported = {i for match in vague for i in range(*match.span())}
        problems += [f"'{match.group(0)}' ({where})" for match in vague]
        problems += [f"'{match.group(0)}' ({where})" for match in _VAGUE_CLICHE.finditer(text)
                     if not reported.intersection(range(*match.span()))
                     and not _posting_phrase(match.group(0), exempt or []) and not _literal_delivery(text, match)]
        if len(_ING_CLAUSE.findall(text)) > MAX_ING_CLAUSES:
            problems.append(f"a chain of '-ing' clauses ({where}: '{' '.join(text.split()[:8])} ...')")
    return problems


def plain_word_problems(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """Machine-sounding wording in the summary and the bullets: buzzwords, and bullets that chain three or more
    '-ing' clauses. Skills are a list of tool names and are not read."""
    return _plain_problems([("summary", resume.summary)] + [
        (resume.profile.companies[exp.company_index].name, bullet) for exp in resume.experience for bullet in exp.bullets
    ], _posting_terms(analysis))


def _posting_terms(analysis: JDAnalysis | None) -> list[str]:
    if analysis is None:
        return []
    return [*analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords]


def _sentence_pieces(paragraph: str) -> list[str]:
    """The paragraph cut into its sentences, with the spaces between them kept: [sentence, space, sentence, ...]. An
    abbreviation that a lowercase word or a figure follows ('U.S. warehouses') ends none."""
    pieces, start = [], 0
    for gap in _LETTER_GAP.finditer(paragraph):
        if not _abbreviation_stop(paragraph, gap.start() - 1):
            pieces += [paragraph[start:gap.start()], gap.group(0)]
            start = gap.end()
    return [*pieces, paragraph[start:]]


def _sentences(paragraph: str) -> list[str]:
    """The paragraph's sentences (see _sentence_pieces)."""
    return [sentence for sentence in _sentence_pieces(paragraph)[0::2] if sentence]


def sentence_count(paragraph: str) -> int:
    """How many sentences the paragraph has (see _sentence_pieces)."""
    return len(_sentences(paragraph))


def cover_plain_problems(letter: CoverLetter, analysis: JDAnalysis | None = None) -> list[str]:
    """The same check on the cover letter, sentence by sentence, so a long paragraph is not read as one '-ing'
    chain."""
    return _plain_problems([(f"paragraph {number}", sentence) for number, paragraph in enumerate(letter.paragraphs, 1)
                            for sentence in _sentences(paragraph)], _posting_terms(analysis))


_WORD = re.compile(r"[A-Za-z][\w+#]*(?:-[\w+#]+)*")
_REAL_DOUBLES = {"had", "that"}  # 'what it had had', 'said that that': correct English
# 'a plug-in in Java', 'an add-on on Shopify', 'a follow-up up front': a hyphenated word ending in one of these
# may be followed by the same small word on purpose
_PARTICLES = {"in", "on", "up", "out", "off", "to", "of", "by", "at", "for", "with", "as", "over", "down", "back"}


def _repeats(text: str) -> list[tuple[int, int, str]]:
    """Each word that repeats the word just before it, with only a space between: 'the the', and a hyphenated
    word followed by its own last part, 'multi-tenant tenant'. (start, end) of the repeat, and the two words."""
    found = []
    tokens = list(re.finditer(r"\S+", text))
    for before, after in pairwise(tokens):
        first, second = before.group(0), after.group(0).rstrip(".,;:!?)")
        if not (_WORD.fullmatch(first) and _WORD.fullmatch(second)) or text[before.end():after.start()] != " ":
            continue  # 'Java, Java' or a line break: not the same slip
        word = second.lower()
        same = word == first.lower() and word not in _REAL_DOUBLES
        tail = "-" in first and word == first.split("-")[-1].lower() and word not in _PARTICLES
        if same or tail:
            found.append((before.end(), after.start() + len(second), f"{first} {second}"))
    return found


def drop_repeated_words(text: str) -> str:
    """'multi-tenant tenant data schemas' -> 'multi-tenant data schemas'."""
    for start, end, _pair in reversed(_repeats(text)):
        text = text[:start] + text[end:]
    return text


def _resume_texts(resume: Resume) -> list[str]:
    return [resume.headline, resume.summary, *(b for exp in resume.experience for b in exp.bullets)]


def repeated_word_problems(resume: Resume) -> list[str]:
    """Words the model repeated by mistake in the headline, summary and bullets ('multi-tenant tenant')."""
    return [pair for text in _resume_texts(resume) for _s, _e, pair in _repeats(text)]


def fix_repeated_words(resume: Resume) -> list[str]:
    """Remove the repeats that are still there after the rewrite pass; returns what was removed."""
    fixed = repeated_word_problems(resume)
    resume.headline, resume.summary = drop_repeated_words(resume.headline), drop_repeated_words(resume.summary)
    for exp in resume.experience:
        exp.bullets = [drop_repeated_words(b) for b in exp.bullets]
    return fixed


# ------------------------------------------------------------------ the past tense, teamwork endings, weak bullets
def tense_bullets(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """Every bullet in the past tense, the current job's too (system.md, BULLETS, prompt v46): 'Build the ...' ->
    'Built the ...', 'Lead the ...' -> 'Led the ...' (tense.past_opening). A bullet in the posting's own voice is left
    for the rewrite pass, which replaces it whole, and a change that would lose a mention of a posting term is not
    made. Returns one note per employer."""
    terms = _posting_terms(analysis)
    notes = []
    for exp in resume.experience:
        changed = 0
        for index, bullet in enumerate(exp.bullets):
            if _POSTING_VOICE.search(bullet):
                continue
            new = tense.past_opening(bullet)
            if new == bullet or any(mention_count(new, term) < mention_count(bullet, term) for term in terms):
                continue
            exp.bullets[index] = new
            changed += 1
        if changed:
            company = resume.profile.companies[exp.company_index].name
            notes.append(f"{company}: wrote {changed} bullet(s) in the past tense, as every job is written.")
    return notes


# tense_bullets' note, after its employer's name: kept after the rewrite pass while that job's bullets stay as they were
TENSE_NOTE = re.compile(r"wrote \d+ bullet\(s\) in the past tense, as ")
MIN_TENSE_SLIPS_FOR_RETRY = 2  # like weak openings: one is named only along with other fixes
PAST_AT_EVERY_JOB = 46  # prompt v46: every job's bullets in the past tense, the current job's too


def past_at_every_job(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v46 or later, whose bullets are in the past tense at every job, the current
    one too ('v46'; None: a new run; see made_since). A run made before wrote its current job in the present tense
    ('Build', 'Lead'), and its checks keep that rule (tense_slips)."""
    return made_since(prompt_version, PAST_AT_EVERY_JOB)


def tense_slips(resume: Resume, prompt_version: str | None = None) -> list[tuple[str, str, bool]]:
    """(company, bullet, whether it is the current job) for each bullet tense_bullets left whole in the other tense
    because changing it was not safe (tense.other_tense), never one left whole on purpose: a bullet left in the
    present tense at any job ('Lead a team of 4 engineers to design and implement ...'). A run made before prompt v46
    (`prompt_version`; None: the current prompt, see past_at_every_job) wrote its current job in the present tense,
    so there a bullet left in the past is named instead ('Rebuilt the sync service in Go and added retries ...'): a
    saved run's checks stay as they were. Since prompt v46 a bullet still in the present tense is named too when the
    app kept it for a posting term, it was typed so, the app could not tell its verb from a noun, or a verb that fits
    both tenses goes on in the present (tense.still_present: 'Build data pipelines in Airflow ...', 'Set up Grafana
    dashboards and add PagerDuty alerts ...'). A bullet in the posting's own voice is left out, as the rewrite pass
    replaces it whole. The rewrite pass is asked to put them in the past tense, and the admin sees them."""
    present = not past_at_every_job(prompt_version)  # the current job is written in the present tense
    slips = []
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index]
        current = is_current(company, exp.company_index)
        slips += [(company.name, bullet, current) for bullet in exp.bullets
                  if not _POSTING_VOICE.search(bullet)
                  and (tense.other_tense(bullet, current and present) or (not present and tense.still_present(bullet)))]
    return slips


# '..., in close partnership with security and product teams.': an ending that only says who the work was done with.
# Lowercase words only (a name such as 'with Stripe' or 'with Epic Systems' is never matched), ending on a team or a
# department word, at the very end of the bullet.
_TEAM_NOUN = (r"(?:teams?|stakeholders|leads|leadership|leaders|engineers|developers|designers|analysts|managers|PMs"
              r"|counterparts|colleagues|peers|departments|groups|owners|squads|staff)")
_DEPARTMENT = (r"(?:product|design|engineering|security|legal|compliance|sales|marketing|finance|operations|ops"
               r"|support|QA|UX|IT|HR|SRE|DevOps)")
_TEAMWORK_WITH = (r"(?:in\s+(?:(?:close|tight|direct|ongoing|daily|constant)\s+)?(?:partnership|collaboration"
                  r"|coordination|lockstep)\s+with"
                  r"|(?:working|partnering|collaborating|coordinating|liaising)(?:\s+(?:closely|directly|tightly"
                  r"|daily))?\s+with"
                  r"|(?:together|jointly)\s+with)")
_WHO = (r"(?:(?:the|both|all|other|our)\s+)?"
        r"(?:(?:[a-z][a-z/-]*|QA|UX|IT|HR|SRE|PMs?|DevOps)(?:,\s+|\s+(?:and|&)\s+|\s+)){0,6}")
_TEAMWORK_TAIL = re.compile(
    rf"(?P<cut>,?\s+(?:and\s+)?(?:{_TEAMWORK_WITH}\s+{_WHO}(?:{_TEAM_NOUN}|{_DEPARTMENT})"
    rf"|alongside\s+{_WHO}{_TEAM_NOUN}))\s*(?P<end>[.!]?)\s*$")
TEAMWORK_WINDOW = 200  # the ending is looked for in a bullet's last characters only: the scan stays short
# a bullet opening like this is about the work with others, so its ending is part of what it says
_TOGETHER_OPENERS = frozenset({
    "partnered", "collaborated", "worked", "coordinated", "liaised", "teamed", "co-led", "co-designed", "co-authored",
    "co-founded", "facilitated", "aligned", "paired", "joined",
})
_DANGLING = re.compile(r"\b(?:and|or|but|with|for|to|of|by|in|on|at|from|via|while|the|a|an)$", re.IGNORECASE)


def _teamwork_cut(text: str) -> tuple[int, int, str] | None:
    """The edit that cuts the closing teamwork clause off a bullet (keeping its full stop), or None when the bullet
    does not end with one or is about working with others ('Partnered with ...')."""
    match = _TEAMWORK_TAIL.search(text, max(0, len(text) - TEAMWORK_WINDOW))
    if match is None:
        return None
    opener = text.split(maxsplit=1)[0].strip(",").lower() if text.split() else ""
    if opener in _TOGETHER_OPENERS:
        return None
    return match.start("cut"), len(text), match.group("end") or "."


def trim_teamwork_tails(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """No bullet ends by saying who the work was done with (system.md, BULLETS): '... for enterprise clients, in close
    partnership with security and product teams.' becomes '... for enterprise clients.'. Only when what is left still
    stands on its own: it keeps MIN_BULLET_WORDS words, the cut part holds no figure, nothing is left dangling, and no
    must-have or keyword loses its only mention. A bullet that cannot be cut is left for the rewrite pass
    (weak_bullets). Returns one note per cut."""
    notes = []
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index].name
        for index, bullet in enumerate(exp.bullets):
            edit = _teamwork_cut(bullet)
            if edit is None:
                continue
            new, clause = _applied(bullet, edit), bullet[edit[0]:edit[1]].strip(" ,.!")
            if (word_count(new) < MIN_BULLET_WORDS or has_figure(clause) or _DANGLING.search(new.rstrip(" .!"))
                    or not _sound(bullet, edit, 0, None)):
                continue
            before = (unshown_must_haves(resume, analysis), keyword_coverage(resume, analysis).found) if analysis \
                else None
            exp.bullets[index] = new
            if before is not None and (unshown_must_haves(resume, analysis),
                                       keyword_coverage(resume, analysis).found) != before:
                exp.bullets[index] = bullet  # the clause held a keyword's only mention: the rewrite pass places it
                continue
            notes.append(f"{company}: removed the closing '{clause}' from a bullet: it said who the work was done "
                         "with, not how it was done or what changed.")
    return notes


# a result written in words: 'so ...', 'cutting ...', 'without ...', 'to catch ...', 'reduced ...', and one joined to
# the work the ways the prompt asks (', ending ...', ', replacing ...', 'and turning ...'); a figure counts too
_RESULT_WORDS = re.compile(
    r"\b(?:so|letting|allowing|enabling|which|cutting|cut|reducing|lowering|saving|raising|lifting|doubling|halving"
    r"|making|giving|keeping|kept|freeing|helping|until|without|instead\s+of|no\s+longer|fewer|faster|sooner|less"
    r"|stopped|before|ahead\s+of|never|zero|removing|eliminating|avoiding|preventing|shortening|unblocking|now"
    # a past form is a result as the verb, never as an adjective after an article ('the improved onboarding flow')
    r"|(?<!\bthe\s)(?<!\ban\s)(?<!\ba\s)(?:reduced|increased|improved|shortened|eliminated|removed|ended|brought|raised"
    r"|lowered|replaced|doubled|halved)"
    r"|sped\s+up"
    r"|to\s+(?:catch|keep|cut|stop|prevent|avoid|handle|reduce|lower|speed|let|help|save|free|spot|flag|protect"
    r"|meet|pass))\b"
    r"|(?:,|\band)\s+(?:ending|replacing|turning)\b", re.IGNORECASE)
# a bullet that leads with its result in the present tense too, as a run made before prompt v46 wrote its current job
# ('Reduce ...', 'Bring ... from ... to ...'): only as the opening, where 'end' or 'lower' is the verb, and never the
# first part of a compound ('End-to-end ownership of ...', 'Lower-cost ...')
_RESULT_OPENING = re.compile(r"^\s*(?:reduce|increase|improve|shorten|eliminate|remove|end|bring|raise|lower|replace"
                             r"|double|halve|speed\s+up)s?(?![\w-])", re.IGNORECASE)
# '... to give analysts same-day data': 'to' and a verb that says what changed, the purpose the work served; never a
# verb of the work itself ('Partnered with the analytics team to build ...', '... to migrate ...', '... to develop ...')
_TO_VERB = re.compile(r"\bto\s+([a-z]+)(?![\w-])")
_PURPOSE_VERBS = frozenset({
    "give", "let", "help", "make", "keep", "save", "free", "cut", "catch", "stop", "prevent", "avoid", "handle",
    "reduce", "lower", "speed", "spot", "flag", "protect", "meet", "pass", "show", "stay", "learn", "know", "trust",
    "match", "fit", "decide", "cover", "bring", "enable", "allow", "improve", "increase", "shorten", "raise",
    "eliminate", "remove", "replace", "double", "halve", "end", "unblock", "find",
})
MIN_WEAK_BULLETS_FOR_RETRY = 2  # one weak bullet is only noted; two or more are worth the single fix round
WEAK_SHOWN_WORDS = 8  # a weak bullet is named by its first words


def _names_result(bullet: str) -> bool:
    """Whether the bullet says what changed: a figure, a result in words ('so ...', 'cutting ...'), a result it leads
    with ('Reduced ...', 'Brought ... from ... to ...', 'Sped up ...') or joins to the work (', ending ...', ',
    replacing ...', 'and turning ...'), or 'to' and a verb that says what changed after the opening verb's object
    ('Built the claims pipeline in Airflow to give analysts ...'; never 'Worked to ...', 'Moved it to Kubernetes' or
    'Partnered with the analytics team to build ...')."""
    if has_figure(bullet) or _RESULT_WORDS.search(bullet) or _RESULT_OPENING.match(bullet):
        return True
    return any(found.group(1) in _PURPOSE_VERBS and len(bullet[:found.start()].split()) >= 2
               for found in _TO_VERB.finditer(bullet))


def weak_bullets(resume: Resume, plan: str = "A") -> list[tuple[str, str, str]]:
    """(company, bullet, why) for each bullet that does not say what changed: one still ending on who the work was
    done with (too short to cut, trim_teamwork_tails), or one that names no result (_names_result). The rewrite pass
    is asked to fix them when there is time; the admin sees them. In Plan B (`plan`) only the most recent jobs'
    (tailored_jobs)."""
    weak = []
    for exp in tailored_jobs(resume, plan):
        company = resume.profile.companies[exp.company_index].name
        for bullet in exp.bullets:
            if _teamwork_cut(bullet) is not None:
                weak.append((company, bullet, "ends on who the work was done with"))
            elif not _names_result(bullet):
                weak.append((company, bullet, "names no result"))
    return weak


def weak_bullet_list(weak: list[tuple[str, str, str]], limit: int = 6) -> str:
    """'"Configured HIPAA compliance controls, audit logs and SSO for ..." (Northwind Labs: ends on ...)', for notes and the
    fix round."""
    shown = []
    for company, bullet, why in weak[:limit]:
        words = bullet.split()
        start = " ".join(words[:WEAK_SHOWN_WORDS]) + (" ..." if len(words) > WEAK_SHOWN_WORDS else "")
        shown.append(f'"{start}" ({company}: {why})')
    return "; ".join(shown)


_LEVEL_WORDS = {
    "intern": -1, "trainee": -1, "junior": 0, "jr": 0, "associate": 0, "graduate": 0,
    "senior": 3, "sr": 3, "staff": 4, "lead": 4, "principal": 5,
}
_LEVEL_NUMBERS = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4}


def title_level(title: str) -> tuple[str, int]:
    """('software engineer', 2) for 'Software Engineer II': the role without its level words, and the level
    (intern -1, junior/associate 0, plain 1, II 2, III or senior 3, staff or lead 4, principal 5)."""
    words = re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*", title.lower().replace(".", ""))
    level, base = None, []
    for index, word in enumerate(words):
        if word in _LEVEL_WORDS and level is None:
            level = _LEVEL_WORDS[word]
        elif index == len(words) - 1 and index > 0 and word in _LEVEL_NUMBERS:
            level = max(level or 0, _LEVEL_NUMBERS[word])
        else:
            base.append(word)
    return spelling.us_text(" ".join(base)), (1 if level is None else level)  # either spelling: one role


# A level number after a role, as a title writes it ('Software Engineer II', '... L5', '... Level 2'); a plain digit
# ('... 2') too, which a sentence reads with care (_TITLE_LEVEL_AFTER)
_LEVEL_NAMES = r"I{1,3}|IV|V|L[1-9]|Level\s+[1-9]"
_ROLE_LEVEL = re.compile(rf"^(?P<role>.*?\S)\s+(?P<level>{_LEVEL_NAMES}|[1-5])$", re.IGNORECASE)


def role_level_fixes(resume: Resume, analysis: JDAnalysis, plan: str = "A") -> list[str]:
    """The headline and summary name the posting's role without the hiring company's level number (II, L5) when
    the candidate's current title (current_job) does not have that level: "Senior Software Engineer II with 7+ years"
    claims a level the candidate never held. The role is the posting's or its usual title (usual_title: 'AI Engineer II'
    for an 'AI Developer II' post, as general_role_fixes writes it). Changes the resume in place and returns a note per
    changed field, which quotes what the field reads once same_title, next in build(), has put the current title under
    the name and at the start of a summary that opens with its words, else the form of the role it held. In Plan B
    (`plan`) the headline is the post's role, never the person's title (same_headline): the note quotes that role, as
    same_headline prints it when it is a software field's title ('Backend Engineer' for 'Software Engineer, Backend',
    also in an opening that names it as the generic role: _plain_role_opening)."""
    match = _ROLE_LEVEL.match(analysis.target_role.strip())
    job = current_job(resume)
    if not match or job is None:
        return []
    role, level = match.group("role"), match.group("level")
    level_pattern = r"\s+".join(map(re.escape, level.split()))
    title = _title_core(job.job_title)  # as same_title shows it: 'Software Engineer II (Backend)' has the level
    # ... which also takes the place of an opening that names a software field's title as the generic role
    # ('Software Engineer' or 'Software Engineer, Backend' for 'Backend Engineer', _opening_as)
    plain = _plain_role_opening(title) if title else None
    if re.search(rf"(?<![\w-]){level_pattern}$", title, re.IGNORECASE):
        return []  # the candidate's current title really has this level
    forms = list(dict.fromkeys([role, usual_title(role)]))  # 'AI Developer' and 'AI Engineer'
    # the draft may spell it the run's way
    patterns = [r"\s+".join(map(either_spelling, form.split())) for form in forms]
    roles = "|".join(patterns)
    phrase = re.compile(rf"(?<![\w-])({roles})\s+{level_pattern}(?![\w-])", re.IGNORECASE)
    notes = []
    for field in ("headline", "summary"):
        text = getattr(resume, field)
        fixed = phrase.sub(lambda m: m.group(1), text)
        if fixed != text:
            setattr(resume, field, fixed)
            first = phrase.search(text)
            opening = (_title_opening(title).match(fixed) or (plain.match(fixed) if plain else None)) if title else None
            held = next((form for form, words in zip(forms, patterns)
                         if re.fullmatch(words, first.group(1), re.IGNORECASE)), role)
            # the headline becomes the title, and so does an opening that holds the first level taken out
            opens = field == "headline" or (opening and first.start() < opening.end())
            said = title if plan != "B" and title and opens else held
            shown = _title_core(resume.headline) if plan == "B" else ""
            role_opening = _plain_role_opening(shown) if shown else None
            if role_opening is not None:  # Plan B, a software field's title: as same_headline prints it
                at = _title_opening(shown).match(fixed) or role_opening.match(fixed)
                if field == "headline" or (at and first.start() < at.end()):
                    said = shown
            notes.append(f"{field.title()}: wrote '{said}' instead of the posting's level '{analysis.target_role}', "
                         "which is not your title.")
    return notes


def _steps_down(newer: str, older: str) -> bool:
    """A newer title below the older one: same role at a lower level, or a different role 2+ levels lower."""
    (new_base, new_level), (old_base, old_level) = title_level(newer), title_level(older)
    return new_level < old_level and (new_base == old_base or old_level - new_level >= 2)


TITLE_NOTE = "title changed from"  # a note about a corrected job title, after its employer's name


def fix_title_regressions(resume: Resume) -> list[str]:
    """Make sure no job title steps down from one employer to the next (for example 'Software Engineer II'
    then 'Software Engineer'). Changes the resume in place and returns a note per change.

    Same role at a lower level: the newer title is raised to the older one, unless the newer job is the current one
    (current_job: its title is the target role's, under the name) or raising it would step above the job after it;
    then the older title is lowered instead. A job listed above the current one (it ended later) is raised. Different
    roles are only reported by title_growth_problems."""
    exps, notes = resume.experience, []  # most recent first
    current = current_job(resume)
    for i in range(1, len(exps)):
        newer, older = exps[i - 1], exps[i]
        (new_base, new_level), (old_base, old_level) = title_level(newer.job_title), title_level(older.job_title)
        if new_base != old_base or new_level >= old_level:
            continue
        above = title_level(exps[i - 2].job_title) if i >= 2 else None
        can_raise = newer is not current and (above is None or above[0] != old_base or above[1] >= old_level)
        changed, before = (newer, newer.job_title) if can_raise else (older, older.job_title)
        changed.job_title = older.job_title if can_raise else newer.job_title
        company = resume.profile.companies[changed.company_index].name
        notes.append(f"{company}: {TITLE_NOTE} '{before}' to '{changed.job_title}' so the career path never "
                     "steps down.")
    return notes


# When each tool became COMMON at work (not its first release): a job that ended before that year should not
# mention it. Lenient on purpose: compared with the job's END year. Only tools a recent career can get wrong.
COMMON_YEAR: dict[str, int] = {
    "Kubernetes": 2017, "Helm": 2018, "Amazon EKS": 2019, "EKS": 2019, "Istio": 2019, "Next.js": 2019,
    "GitHub Actions": 2020, "dbt": 2020, "Argo CD": 2021, "Tailwind CSS": 2021, "FastAPI": 2021, "Delta Lake": 2021,
    "Azure Synapse": 2021, "OpenTelemetry": 2022, "Vite": 2022, "Astro": 2023, "Polars": 2023, "OpenTofu": 2024,
    "Bun": 2024, "Microsoft Fabric": 2024,
}
# AI tools, with the year they became popular at work. They also belong only to the most recent AI_RECENT_JOBS jobs.
AI_TOOLS: dict[str, int] = {
    "ChatGPT": 2023, "LLM": 2023, "large language model": 2023, "GPT-4": 2023, "LangChain": 2023,
    "prompt engineering": 2023, "vector database": 2023, "retrieval-augmented generation": 2023,
    "AI coding assistant": 2023, "Copilot": 2022, "agentic": 2025, "coding agent": 2025,
}
# Titles named for AI ('AI Engineer', 'LLM Engineer') became common with LLMs: a job that ended before this year has the
# title that work had then (era_title_fixes: 'Machine Learning Engineer')
AI_TITLE_YEAR = AI_TOOLS["LLM"]
AI_RECENT_JOBS = 2
_EVERYDAY_WORDS = {"Helm", "Astro", "Vite", "Copilot", "Bun", "Polars"}  # matched only as written: "at the helm" is fine
_CURRENT = ("", "present", "current", "now", "today")


def _mentions_tool(text: str, term: str) -> bool:
    return mentions(text, term, case_sensitive=term in _EVERYDAY_WORDS or None)


def end_year(end: str) -> int | None:
    """The year a job ended, as parse_point reads its end ('Dec 2022', '12/2022' and '2022' -> 2022); None for a job
    held now ('Present', 'Now', 'Current', also with a full stop after it) and for an end that is blank or cannot be
    read ('someday')."""
    if end.strip().lower().rstrip(".") in _CURRENT:
        return None
    point = parse_point(end, is_end=True)
    return point[0] if point else None


def era_problems(resume: Resume, plan: str = "A") -> list[str]:
    """Tools a job could not really have used: an AI tool outside the most recent one or two jobs, or any tool in a
    job that ended before it became common (e.g. OpenTofu at a job that ended in 2021). The current job, and jobs
    whose end date cannot be read, are never flagged for dates. Plan B (`plan`) names the post's tools freely (the
    owner's choice; added_tool_flags marks them): an AI tool at an older job is fine there, but never a tool before it
    became common; its job title (the person's own) and its original bullets count as its notes."""
    problems: list[str] = []
    for index, exp in enumerate(resume.experience):  # most recent first
        company = resume.profile.companies[exp.company_index]
        text = "\n".join([exp.job_title, *exp.bullets])
        when = f"{company.name} ({company.start or '?'} - {company.end or 'Present'})"
        notes = clean_notes(company.projects)  # the person's own notes: a tool they name for this job is theirs there
        if plan == "B":
            notes = "\n".join([notes, company.job_title, *company.bullets])
        if index >= AI_RECENT_JOBS and plan != "B":
            for term in AI_TOOLS:
                if _mentions_tool(text, term) and not _mentions_tool(notes, term):
                    problems.append(f"{when} mentions {term}: AI tools belong only to the most recent one or two jobs.")
        end = parse_point(company.end, is_end=True)
        if end is None or company.end.strip().lower() in _CURRENT:
            continue
        for term, year in {**COMMON_YEAR, **(AI_TOOLS if index < AI_RECENT_JOBS else {})}.items():
            if year > end[0] and _mentions_tool(text, term) and not _mentions_tool(notes, term):
                problems.append(f"{when} mentions {term}, which only became common in {year}.")
    return problems


def title_growth_problems(resume: Resume) -> list[str]:
    """At most one warning about the career path: a title that steps down from one job to the next, the same
    title everywhere, the same title at 3+ employers in a row, or a stay of 2+ years with the same title as the
    job before it."""
    exps = resume.experience  # most recent first
    titles = [e.job_title.strip().lower() for e in exps]
    for i in range(len(exps) - 1):
        if _steps_down(exps[i].job_title, exps[i + 1].job_title):
            company = resume.profile.companies[exps[i].company_index].name
            return [(f"{company}: '{exps[i].job_title}' comes after '{exps[i + 1].job_title}', which reads as a step "
                     "down. Use the same level or higher than the job before it.")]
    if len(titles) > 1 and len(set(titles)) == 1:
        return ["The same job title is used at every employer, so there is no visible career progression."]
    for i in range(2, len(titles)):
        if titles[i] == titles[i - 1] == titles[i - 2]:
            return [(f"The title '{exps[i].job_title}' is used at 3 employers in a row, so there is no visible "
                     "career progression.")]
    problems = []
    for i in range(len(exps) - 1):  # the oldest job has nothing before it to grow from
        if titles[i] != titles[i + 1]:
            continue
        company = resume.profile.companies[exps[i].company_index]
        months = stay_months(company)
        if months is not None and months >= 24:
            problems.append(
                f"{company.name}: {months_phrase(months)} with the same title as the job before it. Show growth, "
                "for example a level step ('Software Engineer II') or the specialty title."
            )
    return problems[:1]


# Title words that name no field of their own: the role nouns, their levels and small words ('Senior Software
# Engineer' has no field words; 'AI Platform Engineer' has 'AI' and 'Platform')
_GENERIC_TITLE_WORDS = frozenset({
    "engineer", "engineers", "engineering", "developer", "developers", "development", "programmer", "software",
    "specialist", "manager", "analyst", "architect", "consultant", "scientist", "designer", "administrator",
    "coordinator", "director", "technician", "officer", "representative", "assistant", "head", "tech", "technical",
    "and", "of", "the", "for", "&", "senior", "sr", "staff", "lead", "principal", "junior", "jr", "associate",
    "graduate", "intern", "trainee", "mid", "level", "entry", "i", "ii", "iii", "iv", "v",
    # ranks and credentials name no field either ('VP of Engineering', 'Member of Technical Staff', 'Certified ...')
    "vp", "vice", "president", "chief", "executive", "member", "founding", "distinguished", "fellow", "certified",
    "licensed", "technology",
})
# titles of one field: an ML Engineer works in AI's, an iOS Engineer in mobile's. An LLMOps or LLMs Engineer works in
# AI's too, as an MLOps or LLM Engineer does: the title era_title_fixes gives such a job that ended before 2023 ('MLOps
# Engineer', 'Machine Learning Engineer') stays in the field of the post it came from ('Senior LLMOps Engineer')
_FIELD_FAMILY = {"ml": "ai", "mlops": "ai", "llm": "ai", "llms": "ai", "llmops": "ai", "nlp": "ai", "vision": "ai",
                 "ios": "mobile", "android": "mobile", "database": "data"}
_DEEP_LEARNING = re.compile(r"\bdeep[\s-]+learning\b", re.IGNORECASE)
_FIELD_ENDINGS = ("ial", "ing", "ers", "er", "ants", "ant", "ists", "ist", "es", "e", "s", "y")


def _field_root(word: str) -> str:
    """A field word without its ending, while 4 letters stay: 'Nursing' and 'Nurse' -> 'nurs', 'Accounting' and
    'Accountant' -> 'account', 'Pharmacy' and 'Pharmacist' -> 'pharmac'."""
    ending = next((end for end in _FIELD_ENDINGS if word.endswith(end) and len(word) - len(end) >= 4), "")
    return word[: len(word) - len(ending)]


def _field_words(title: str) -> set[str]:
    """The words that set a title's field apart, in lower case, either spelling and without their endings ('AI
    Platform Engineer' -> {'ai', 'platform'}); 'Machine Learning', 'Deep Learning', 'ML', 'NLP', 'Vision', 'LLM',
    'LLMs', 'MLOps' and 'LLMOps' are AI's field, 'iOS' and 'Android' mobile's, 'Back-End' is 'backend'
    (languages.title_words); 'Data Scientist' is data's and AI's ({'data', 'ai'}). None for a plain title ('Senior
    Software Engineer') or a rank ('VP of Engineering')."""
    text = _DEEP_LEARNING.sub("ML", spelling.us_text(title))
    words = languages.title_words(text)
    found = {_field_root(_FIELD_FAMILY.get(word, word)) for word in words
             if word not in _GENERIC_TITLE_WORDS and not re.fullmatch(r"l?\d+", word)}
    if "data" in words and {"scientist", "scientists"} & set(words):  # a Data Scientist trains and evaluates models:
        found.add("ai")  # the work before 'Machine Learning Engineer' (prompt v50)
    return found


def _in_field(words: set[str], field: set[str]) -> bool:
    """Whether a title's field words are in the target's field: the same word, or one ends with the other when the
    shorter has 4+ letters ('cybersecurity' is security; 'IT' is never in 'recruit' or 'audit')."""
    return any(a == b or (min(len(a), len(b)) >= 4 and (a.endswith(b) or b.endswith(a))) for a in words for b in field)


def target_titles(analysis: JDAnalysis | None) -> list[str]:
    """The titles the career path leads to: a special posting title's common title alone ('AI Engineer' for 'Voice AI
    Engineer': its specialty is never a field), else the posting's title and its common title without their levels
    ('AI Platform Engineer' for 'Senior AI Platform Engineer'); [] without an analysis."""
    if analysis is None:
        return []
    special, common = common_title(analysis)
    titles = [common] if special else [_role_core(analysis.target_role), _role_core(analysis.general_role)]
    return [title for title in dict.fromkeys(titles) if title]


def jobs_before_current(resume: Resume) -> list[ResumeExperience]:
    """The jobs the person held before the current one (current_job), the latest first: the ones listed after it. A job
    listed above it ended later; it is not one of them."""
    job = current_job(resume)
    position = next((index for index, exp in enumerate(resume.experience) if exp is job), len(resume.experience))
    return resume.experience[position + 1:]


FIELD_TITLES = 50  # prompt v50: older jobs stay in the target's field; a plain title only over work outside it
# Machine learning work in a bullet ('Trained a churn model', 'feature engineering', 'PyTorch'), as the AI field's
# older jobs show it (prompt v50: data preparation, feature work, model training and evaluation)
_ML_WORK = re.compile(
    r"\b(?:machine[\s-]+learning|deep[\s-]+learning|ML|MLOps|LLMs?|NLP|computer vision|neural networks?|PyTorch|"
    r"TensorFlow|Keras|scikit-learn|XGBoost|LightGBM|MLflow|feature engineering|feature stores?|embeddings?|"
    r"classifiers?|(?:train(?:s|ed|ing)?|evaluat(?:es|ed|ing)|fine-tun(?:es|ed|ing)|retrain(?:s|ed|ing)?)"
    r"(?:\s+\S+){0,4}?\s+models?|models?\s+(?:training|evaluation|serving))\b", re.IGNORECASE)


# The role nouns of building work: a plain title of one ('Software Engineer') over work in the field of a post of one
# ('Senior Data Engineer') is a title of that field held under a plain name; a 'Software Engineer' before a 'Product
# Manager' post changed roles, and a new title there would claim a role the person never had
_TECHNICAL_ROLES = frozenset({"engineer", "developer", "programmer", "scientist", "architect"})


def _technical(title: str) -> bool:
    """Whether a title's role noun is one of building work (_TECHNICAL_ROLES: 'Software Engineer II', 'Senior Data
    Scientist'), as its last word other than a level reads it."""
    words = [word for word in languages.title_words(title)
             if word not in _LEVEL_NUMBERS and word not in _LEVEL_WORDS and not re.fullmatch(r"l?\d+", word)]
    return bool(words) and words[-1].rstrip("s") in _TECHNICAL_ROLES


def _field_work(bullets: list[str], field: set[str]) -> bool:
    """Whether a job's bullets show work in the target's field: at least half of them name one of its words in any
    form ('the data pipelines' for a data post, _in_field), or for AI's field machine learning work (_ML_WORK:
    'Trained a churn model'); one bullet that only touches it ('customer data') is not that job's work."""
    shown = sum(_in_field(_field_words(bullet), field) or ("ai" in field and _ML_WORK.search(bullet) is not None)
                for bullet in bullets)
    return shown > 0 and 2 * shown >= len(bullets)


def title_path_problems(resume: Resume, analysis: JDAnalysis | None,
                        prompt_version: str | None = None) -> tuple[list[str], bool]:
    """(what is wrong, whether that alone asks for the rewrite pass) for job titles that do not move into the target's
    field as they get closer to today (the JOB TITLES rule, prompt v39): the job right before the current one (the next
    one listed after it, jobs_before_current) has none of the target's field words (_field_words: 'AI' or 'Platform'
    for 'Senior AI Platform Engineer', in any of their forms, _in_field), which is asked along with other fixes, and on
    its own when no older title has one either, also when it is the only older job. For a run made since prompt v50
    (`prompt_version`, made_since; None: a new run), whose older jobs stay in the target's field, an older job with a
    plain title of building work ('Software Engineer': no field words, _technical) whose bullets show work in that
    field (_field_work) is named too, for a post of building work, and asks for the pass on its own; a run saved
    before keeps its checks. ([], False) when no job comes before the current one, for a target without field words
    ('Senior Software Engineer') or a path that is fine. Levels are fix_title_regressions' and title_growth_problems'
    to check."""
    targets = [title for title in target_titles(analysis) if _field_words(title)]
    field = set().union(*(_field_words(title) for title in targets))
    older = jobs_before_current(resume)  # the latest first
    if not older or not field:
        return [], False
    problems, strong = [], False
    outside = not _in_field(_field_words(older[0].job_title), field)
    if outside:
        strong = not any(_in_field(_field_words(exp.job_title), field) for exp in older[1:])
        company = resume.profile.companies[older[0].company_index].name
        problems.append(f"'{older[0].job_title}' at {company}, the job before the current one, is not in the field of "
                        f"'{targets[0]}'" + (", and no older title is either." if strong else "."))
    if made_since(prompt_version, FIELD_TITLES) and _technical(targets[0]):
        plain = [exp for exp in older if not _field_words(exp.job_title) and _technical(exp.job_title)
                 and _field_work(exp.bullets, field)]
        named = [f"'{exp.job_title}' at {resume.profile.companies[exp.company_index].name}" for exp in plain
                 if not (outside and exp is older[0])]  # the job before the current one: named above already
        if plain:
            strong = True
        if named:
            problems.append(f"{', '.join(named)} {'is a plain title' if len(named) == 1 else 'are plain titles'}, "
                            f"but {'its' if len(named) == 1 else 'their'} bullets show work in the field of "
                            f"'{targets[0]}'.")
    return problems, strong


def current_job(resume: Resume) -> ResumeExperience | None:
    """The job the person holds now (facts.is_current: 'Present'), else the most recent one; None without a job."""
    return next((exp for exp in resume.experience
                 if is_current(resume.profile.companies[exp.company_index], exp.company_index)),
                resume.experience[0] if resume.experience else None)


def missing_language(resume: Resume, analysis: JDAnalysis | None, jd: str = "") -> tuple[str, str | None] | None:
    """(the current job's employer, the language its bullets should name) when they name no programming language, or
    none of those the job post wants most (languages.wanted_languages: either of 'C/C++' will do, named 'C or C++'):
    the owner's rule, prompt v39. The language is None when the post names none: then any language counts ('Node.js'
    too), and only for work built in code (languages.codes: a nurse's resume needs none). A language is read the way
    people write it ('the Go payment gateway', 'C++17', 'Python-based'). None when the current job's bullets are fine.
    Other jobs never count."""
    job = current_job(resume)
    wanted = language_rule(analysis, jd)
    if job is None or wanted is None or meets_language_rule("\n".join(job.bullets), wanted):
        return None
    return resume.profile.companies[job.company_index].name, languages.either(wanted)


def language_rule(analysis: JDAnalysis | None, jd: str = "") -> list[str] | None:
    """What the owner's rule (missing_language) asks of the current job's bullets: to name one of these languages
    (languages.wanted_languages), or any language at all ([]: work built in code whose post names none); None when it
    asks for none (work not built in code)."""
    wanted = languages.wanted_languages(analysis, jd)
    return wanted if wanted or languages.codes(analysis) else None


def meets_language_rule(text: str, wanted: list[str]) -> bool:
    """Whether a text (a bullet, or a job's bullets) gives what language_rule asks: one of `wanted`, or any language
    when it is [] ('Node.js' too); read the way people write it ('the Go payment gateway', 'C++17')."""
    return any(languages.names(text, language) for language in wanted) if wanted else languages.names_a_language(text)


def rule_language(resume: Resume, analysis: JDAnalysis | None, jd: str = "", hints: str = "") -> str | None:
    """The language the current job names by the owner's rule (missing_language), for posting_match_flags to flag
    unless the person's hints or notes (`hints`) name it: of the languages the job post wants most, one the current
    job names, one the hints name first ('C/C++' at a job that names C++: C++); when the post names none, for work
    built in code, one the current job names (Python for AI work: the usual one the rule had it name). The post's
    first language when the current job names none of them; None when the rule asks for none."""
    wanted = language_rule(analysis, jd)
    if wanted is None:
        return None
    job = current_job(resume)
    text = "\n".join(job.bullets) if job is not None else ""
    # with no language in the post: the careful reading first, then the looser one but for C and R alone, so no flag
    # lands on 'Hepatitis C testing'
    shown = ([language for language in wanted if languages.names(text, language)] if wanted
             else languages.mentioned(text) or [name for name in languages.named(text) if len(name) > 1])
    if not shown:
        return wanted[0] if wanted else None
    return next((language for language in shown if languages.names(hints, language)), shown[0])


FULL_SKILL_ROWS = 43  # prompt v43: 3 skills rows that each fill one line, about 24 items (21-27)
FULLER_SUMMARY = 45  # prompt v45: a summary of 3 sentences, 45-60 words in at most 4 lines
# prompt v52 (the owner's model): the summary's 3 sentences are the role with its years, the post's must-haves as
# hands-on work, and the strongest figure with the post's other areas; 4 short areas after the title. A v53 run is
# checked as a v52 one (made_since), but for the two notes below
STRONGER_SUMMARY = 52
# prompt v53: the first sentence always says what the candidate builds, with "now" before it when the post's area
# started later and no area figure fits; the note on an area figure (claim_flags) asks for that "now" when the figure
# does not hold, and a run made before keeps its note ('keep only your total years')
ALWAYS_BUILDS = 53
# prompt v53: a generic software role's comma field is part of its title ('Backend Engineer' for 'Software Engineer,
# Backend'); a Plan B run made before has its headline flag read both titles without it, as it was checked then
COMMA_FIELD_TITLES = 53
# prompt v54: the resume is written for the job: an industry after the title only when it is the job's own
# (rules.clean_specialties), and the skills list every AI coding tool the bullets name (rules.add_ai_coding_tools); a
# run made before keeps its own line under the name and its own skills
JOB_MATCH = 54
# prompt v55 (the owner's choices, item 17): the job's skills go in the most recent company's bullets first; in estimate
# mode the most recent job has 2 or 3 bullets with figures and every other job 1, its first (metric_density_problems,
# first_bullet_problems in Plan B too, few_figure_bullets), and the person's own figures never count toward the limit,
# in either mode; a run made before keeps its own rules and notes
RECENT_FIRST = 55
# prompt v56 (the owner's choices, item 17 part 3): every bullet fills one full line or two full lines and the summary's
# last line is nearly full (rules.short_endings, measured as the PDF prints it, in place of the 15-22 words rule:
# min_bullet_words, ats_lint), and the line under the name is filled from the post's terms when fewer than 4 areas pass
# (rules.fill_specialties); a run made before keeps its own rules, notes and warnings
FULL_LINES = 56
# prompt v57 (item 19, the owner: faster without a weaker resume): a draft whose only problems are texts that end short
# (and certification names in them) gets the quick line fix (tailor.run_tailor) in place of the full rewrite pass, and
# the draft no longer asks for the seniority or a certification's number; a run made before is checked as it was
QUICK_LINE_FIX = 57


def made_since(prompt_version: str | None, version: int) -> bool:
    """Whether a run was made with prompt `version` or a later one ('v45' and 'v46' since 45); None: a new run, made
    with the current prompt. A version the app cannot read ('' in very old runs, or a number of more than 6 digits) is
    an older one."""
    if prompt_version is None:
        return True
    number = re.fullmatch(r"v(\d{1,6})", prompt_version.strip())
    return number is not None and int(number.group(1)) >= version


def full_lines(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v56 or later (see made_since), whose bullets fill one full line or two and
    whose summary ends on a nearly full line; a run made before keeps the 15-22 words rule."""
    return made_since(prompt_version, FULL_LINES)


def quick_line_fix(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v57 or later (see made_since): short endings alone get the quick line fix,
    and the seniority is read from the post's title (seniority_of)."""
    return made_since(prompt_version, QUICK_LINE_FIX)


def full_skill_rows(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v43 or later, which fills 3 skills rows ('v43', 'v44'; see made_since)."""
    return made_since(prompt_version, FULL_SKILL_ROWS)


def fuller_summary(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v45 or later, whose summary is 3 sentences of 45-60 words in at most 4 lines
    (see made_since). A run made before keeps its own limits: 30-40 words in at most 3 lines (prompt v38)."""
    return made_since(prompt_version, FULLER_SUMMARY)


def stronger_summary(prompt_version: str | None) -> bool:
    """Whether a run was made with prompt v52 or later (see made_since), whose summary follows the owner's model: the
    role with its years (and the years in the post's main area when it started later; since v53 always what the
    candidate builds there), the post's must-haves as hands-on work, then the strongest figure and the post's other
    areas; with 4 short areas after the title. A run made before keeps its own checks: 3 areas, and at most 6 tools in
    its summary, 3 in one sentence."""
    return made_since(prompt_version, STRONGER_SUMMARY)


def summary_aim(prompt_version: str | None = None) -> tuple[int, int, int]:
    """(fewest, most, thin): the words the summary of a run made with `prompt_version` aims for (None: the current
    prompt), and the fewest it has before it is thin: (45, 60, 40) since prompt v45, (30, 40, 25) for a one-page run
    made before it."""
    if fuller_summary(prompt_version):
        return (*SUMMARY_WORDS, MIN_SUMMARY_WORDS)
    return (*SUMMARY_WORDS_V38, MIN_SUMMARY_WORDS_V38)


def ats_lint(resume: Resume, page_target: int = 1, prompt_version: str | None = None, plan: str = "A") -> list[str]:
    """Format and length warnings, by the limits of the prompt the run was made with (`prompt_version`; None: the
    current one): the one-page rules (prompt v38), with about 24 skills in 3 full rows since prompt v43 and 12-18
    before it, and a summary of 45-60 words in at most 4 lines since prompt v45 and of 30-40 words in 2-3 lines before
    it (summary_aim; over 60 words is long for both), and bullets of one or two full lines since prompt v56 (10-40
    words: min_bullet_words, MAX_LINE_BULLET_WORDS) and of 15-22 words before it (15-26), or, for a run saved before
    them (`page_target` 0, prompt v36), that prompt's own, so its notes stay as they were. Plan B (`plan`) keeps the
    person's own titles: no note on how they grow."""
    old = page_target == 0
    if old:
        short, long, aim, lines = 55, 95, "60-85", ""
    else:
        low, high, short = summary_aim(prompt_version)
        long, aim = 60, f"{low}-{high}"
        lines = ", at most 4 lines" if fuller_summary(prompt_version) else ", 2-3 lines"
    if old:
        fewest, most, skills_aim = 12, 40, "roughly 24-32"
    elif full_skill_rows(prompt_version):
        fewest, most, skills_aim = 18, 27, "about 24 in 3 full rows"
    else:
        fewest, most, skills_aim = 8, 24, "12-18 in at most 3 rows"
    if old:
        longest, bullet_aim = 36, ""
    elif full_lines(prompt_version):
        longest, bullet_aim = MAX_LINE_BULLET_WORDS, " (aim for one or two full lines)"
    else:
        longest, bullet_aim = 26, " (aim for 15-22)"
    fewest_words = MIN_BULLET_WORDS if old else min_bullet_words(prompt_version)
    warnings: list[str] = []
    if word_count(resume.headline) > 14:
        warnings.append(f"Headline is long ({word_count(resume.headline)} words).")
    words = word_count(resume.summary)
    if words > long:
        warnings.append(f"Summary is long ({words} words; aim for {aim}{lines}).")
    elif words < short:
        warnings.append(f"Summary is short ({words} words; aim for {aim}).")
    if _FIRST_PERSON.search(resume.summary):
        warnings.append("Summary uses first-person pronouns.")
    total_skills = sum(len(g.skills) for g in resume.skills)
    if not fewest <= total_skills <= most:
        warnings.append(f"{total_skills} skills listed (aim for {skills_aim}).")
    if not old and len(resume.skills) > 3:
        warnings.append(f"{len(resume.skills)} skills rows (aim for at most 3, the most relevant first).")
    if plan != "B":
        warnings += title_growth_problems(resume)
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index].name
        if old and not 2 <= len(exp.bullets) <= 8:
            warnings.append(f"{company}: {len(exp.bullets)} bullets (aim for 3-8, the most in recent roles).")
        elif not old and len(exp.bullets) > 8:
            warnings.append(f"{company}: {len(exp.bullets)} bullets (one page holds fewer: the most in recent roles).")
        openers = [b.split()[0].lower() for b in exp.bullets if b.split()]
        if len(openers) != len(set(openers)):
            warnings.append(f"{company}: two bullets start with the same word.")
        for bullet in exp.bullets:
            if word_count(bullet) > longest:
                warnings.append(f"{company}: a bullet is {word_count(bullet)} words long{bullet_aim}.")
                break
            if word_count(bullet) < fewest_words:
                warnings.append(
                    f"{company}: a bullet has only {word_count(bullet)} words; say how it was done and what changed."
                )
                break
            if _FIRST_PERSON.search(bullet):
                warnings.append(f"{company}: a bullet uses first-person pronouns.")
                break
    return warnings


# A product or standard name before a bare number or version: Microsoft 365, Fortune 500, Postgres 15, Node.js 20, iOS 17
_NAME_BEFORE = re.compile(r"[^\s.!?:;]\s+(?:[A-Z][\w#+.-]*|[a-z]+[A-Z][\w#+.-]*|[a-z]+\.(?:js|net|io))\s$")
_NAMED_BEFORE = re.compile(r"(?:\b[A-Z][A-Za-z]*-|\+\+)$")  # GPT-4, COVID-19, SEV-2, C++17: part of a name
# A count after a metric or a team is a figure: 'NPS 12 points', 'Finance 20 hours', 'Postgres 40 TB'
_METRIC_NAMES = frozenset({
    "NPS", "eNPS", "CSAT", "CES", "MTTR", "MTTD", "MTTA", "MTBF", "AHT", "FCR", "DSO", "DPO", "DAU", "MAU", "WAU", "ARR",
    "MRR", "ARPU", "LTV", "CAC", "ROAS", "ROI", "CTR", "CVR", "AOV", "GMV", "TPS", "QPS", "RPS", "SLA", "SLO", "KPI",
})
_MEASURE_AFTER = re.compile(
    r"\s*(?:points?|pts|bps|basis\s+points|percentage\s+points|hours?|hrs?|minutes?|mins?|seconds?|secs?|days?|weeks?"
    r"|months?|years?|ms|[kmgtp]b|people|engineers|analysts|developers|users|customers|clients|accounts|tickets"
    r"|dashboards|reports|services|teams|stores|sites|countries|markets|apps|models|pipelines|jobs|requests"
    r"|transactions|orders|calls|incidents|alerts)\b", re.IGNORECASE)


def _numbers_in(text: str) -> list[str]:
    """The figures in a text; never the digits of a name or a version (p95, EC2, GPT-4, C++17, Microsoft 365, Node.js
    20, Python 3.12), but a count after a metric or a team is one ('NPS 12 points', 'Finance 20 hours'). A figure that
    ends a line is read without the line break ('from 46 to 34.' then a new line: '34'), as one inside a line is."""
    found = []
    for match in _NUMBER.finditer(text):
        token, before = match.group(0).strip().strip(" ,."), text[max(0, match.start() - 60): match.start()]
        if _NAMED_BEFORE.search(before):
            continue
        if re.fullmatch(r"\d+(?:\.\d+)*", token):
            name = _NAME_BEFORE.search(before)
            if name and name.group(0).split()[-1] not in _METRIC_NAMES and not _MEASURE_AFTER.match(text, match.end()):
                continue
        found.append(token)
    return found


_FIGURE_CORE = re.compile(r"[$€£]?(\d[\d,]*)(\.\d+)?")
_APPROX = re.compile(r"~\s?[$€£]?\d[\d,.]*\s?%?|\b(?:approximately|approx\.)\s+[$€£]?\d[\d,.]*\s?%?", re.IGNORECASE)


def is_round_figure(token: str) -> bool:
    """25, 30%, 40+, $120K: whole numbers of 10 or more ending in 0 or 5. Years (1900-2100) are not figures."""
    match = _FIGURE_CORE.match(token)
    if not match or match.group(2):
        return False
    digits = match.group(1).replace(",", "") or "0"
    if len(digits) > 18:
        return False
    value = int(digits)
    if 1900 <= value <= 2100 and token.isdigit():
        return False
    thousands = 0
    if token.lstrip()[:1] in "$€£":  # money: $41,000 reads like $41K and $41,300 like 413: only those digits count
        while value >= 1000 and value % 1000 == 0:
            value //= 1000
            thousands += 1
        if value >= 1000 and value % 100 == 0:
            value //= 100
            thousands += 1
        if token.rstrip()[-1:] in "kKmMbB":
            thousands += 1
    return (value >= 10 and value % 5 == 0) or (thousands > 0 and value < 10)


# The facts' 'Years since' line (prompt v52, facts.since_line): a figure it lists is the person's own only as the years
# it names ('7+ years building data platforms' in the summary or the letter), never as a bullet's '7 steps', and its
# start years and the digits of an employer's name ('Northwind 360') are never theirs
_SINCE_LINE = re.compile(rf"^{re.escape(SINCE_HEAD)}\b.*$", re.MULTILINE)
_SINCE_LISTED = re.compile(r"(?<![\w.,])(\d{1,2})\+ years since (.+?) \(([^()]*)\)(?=, \d{1,2}\+ years since |\. )")
_YEARS_SAID = re.compile(r"(?<![\w.,])(\d{1,2})\+\s+years?\b", re.IGNORECASE)


def listed_years(text: str) -> dict[str, str]:
    """The figures the facts' 'Years since' line in `text` lists, each with the job it counts from: '7' ->
    'Bluefin Commerce (Jun 2019)' for '7+ years since Bluefin Commerce (Jun 2019)'."""
    return {match.group(1): f"{match.group(2)} ({match.group(3)})"
            for line in _SINCE_LINE.findall(text) for match in _SINCE_LISTED.finditer(line)}


def without_listed_years(text: str, listed: dict[str, str]) -> str:
    """The text without each 'N+ years' whose figure the facts list (listed_years): only said that way is it theirs."""
    return _YEARS_SAID.sub(lambda m: " " if m.group(1) in listed else m.group(0), text) if listed else text


def _persons_figures(text: str) -> frozenset[str]:
    """The figures the person's own text gives (their hints, the computed facts), each whole and read the way the
    resume writes it (figure_key, _short_units): their 'seven' is a '7', their '40 percent' a '40%', their '$5 million'
    or '5 million dollars' a '$5M' and their '3 times faster' a '3x'. A figure is compared whole, never by its digits:
    their '$12 million' never makes a '2M' theirs, nor their '115 percent' a '15%'. The facts' 'Years since' line is
    not read here: its figures count only as the years they name (listed_years, without_listed_years)."""
    text = _SINCE_LINE.sub(" ", text)
    return frozenset(figure_key(match.group(0).strip(" ,.")) for form in (numerals(text, figures=True), normal(text))
                     for match in _NUMBER.finditer(_short_units(form)))


def figure_style_problems(resume: Resume, allowed_text: str, notes: str = "") -> list[str]:
    """Estimated figures that look like round guesses or approximations ("35%", "40+", "~30%").

    Figures that `allowed_text` gives (the user's hints and the computed facts, see _persons_figures) are never
    reported, nor those the person's project notes give whole (`notes`, see note_figures), nor the summary's years
    that the facts' 'Years since' line lists ('10+ years building data platforms').
    """
    allowed, own = _persons_figures(allowed_text), note_figures(notes)
    problems: list[str] = []
    texts = ([without_listed_years(resume.summary, listed_years(allowed_text))]
             + [bullet for exp in resume.experience for bullet in exp.bullets])
    for text in texts:
        for match in _APPROX.finditer(text):
            problems.append(match.group(0).strip())
        for token, key in _figures_and_keys(text):
            if token and key not in allowed and key not in own and is_round_figure(token):
                problems.append(token)
    return list(dict.fromkeys(problems))


MAX_FIGURE_BULLETS_CURRENT = 3  # the most recent job carries its scale and results (the reviewer's rule, prompt v38)
MAX_FIGURE_BULLETS_PER_JOB = 1  # every other job: its first bullet only (prompt v55, the owner's choice)
MAX_FIGURE_BULLETS_PER_JOB_V38 = 2  # ... in a run made before: its first and at most one more (prompt v38)
MIN_RECENT_FIGURE_BULLETS = 2  # the most recent job's fewest (prompt v55): its first and at least one more
# of the other bullets: never a job's first, which always carries a figure, nor the more each job may have (2 in the
# most recent job, and in a run made before v55 1 in every other), so a draft within its rule never reaches it
MAX_FIGURE_SHARE = 0.5
# what the fix round and the admin's warnings ask for, in the METRICS rule's own numbers (prompt v55; a run made
# before keeps prompt v38's: figure_bullets_rule)
FIGURE_BULLETS_RULE = (f"at most {MAX_FIGURE_BULLETS_CURRENT} bullets with figures in the most recent job and "
                       f"{MAX_FIGURE_BULLETS_PER_JOB} in every other job, each job's first bullet among them")
FIGURE_BULLETS_RULE_V38 = (f"at most {MAX_FIGURE_BULLETS_CURRENT} bullets with figures in the current job and "
                           f"{MAX_FIGURE_BULLETS_PER_JOB_V38} in every other job, each job's first bullet among them")


def figure_bullets_rule(prompt_version: str | None = None) -> str:
    """The figure bullets a run's METRICS rule allows, in words: FIGURE_BULLETS_RULE for a run made since prompt v55
    (None: a new run; see made_since), FIGURE_BULLETS_RULE_V38 for one made before."""
    return FIGURE_BULLETS_RULE if made_since(prompt_version, RECENT_FIRST) else FIGURE_BULLETS_RULE_V38


def has_figure(text: str) -> bool:
    """True if the text carries a number other than a plain year."""
    for token in _numbers_in(text):
        if token.isdigit() and len(token) == 4 and 1900 <= int(token) <= 2100:
            continue
        if token:
            return True
    return False


def _density_figure(text: str, own: frozenset[str] = frozenset()) -> bool:
    """has_figure, but a small count on its own ('7 schools', '3 teams') is no measurement: only a figure of 10 or more,
    or one with a unit, a sign or a decimal, counts toward the density; and never one of `own` (figure_key keys)."""
    for token, key in _figures_and_keys(text):
        if token.isdigit() and (int(token) < 10 or (len(token) == 4 and 1900 <= int(token) <= 2100)):
            continue
        if token and key not in own:
            return True
    return False


def metric_density_problems(resume: Resume, own: str = "", prompt_version: str | None = None) -> list[str]:
    """Employers with more bullets carrying figures than the run's METRICS rule allows (figure_bullets_rule: since
    prompt v55, `prompt_version` None for a new run, the most recent job 3 and every other job 1; in a run made before,
    the first job listed 3 and every other 2), and more than half of the other bullets with figures: each job's first
    bullet and the figure bullets the rule allows after it (up to 2 more in the most recent job, and before v55 1 more
    in every other) are not counted there, so a draft within the rule has no problem. The most recent job is the one
    marked current, else the first (current_job), since v55. A small count is no figure here, nor a figure the person
    gives whole in `own` (their hints and project notes, and in Plan B each job's own bullets; see note_figures): the
    caller gives them in either mode since v55, and in hints-only mode only before it."""
    mine = note_figures(own) if own else frozenset()
    recent_first = made_since(prompt_version, RECENT_FIRST)
    others = MAX_FIGURE_BULLETS_PER_JOB if recent_first else MAX_FIGURE_BULLETS_PER_JOB_V38
    recent = current_job(resume) if recent_first else next(iter(resume.experience), None)
    problems: list[str] = []
    total = with_figure = 0
    for exp in resume.experience:
        figures = [_density_figure(bullet, mine) for bullet in exp.bullets]
        allowed = MAX_FIGURE_BULLETS_CURRENT if exp is recent else others
        if sum(figures) > allowed:
            company = resume.profile.companies[exp.company_index].name
            problems.append(f"{company}: {sum(figures)} of {len(exp.bullets)} bullets have figures")
        free = min(sum(figures[1:]), allowed - 1)  # the more the rule allows after the job's first
        total += len(figures[1:]) - free
        with_figure += sum(figures[1:]) - free
    if total >= 2 and with_figure / total > MAX_FIGURE_SHARE:
        more = (f"{MAX_FIGURE_BULLETS_CURRENT - 1} more in the most recent job" if recent_first else
                f"{MAX_FIGURE_BULLETS_CURRENT - 1} more in the current job and {MAX_FIGURE_BULLETS_PER_JOB_V38 - 1} "
                "more in every other job")
        problems.append(f"{with_figure} of {total} bullets have figures, not counting each job's first or up to "
                        f"{more}")
    return problems


def few_figure_bullets(resume: Resume, prompt_version: str | None = None) -> tuple[str, int] | None:
    """(employer, its bullets with a figure) when the most recent job (current_job: the one marked current, else the
    first) has fewer than MIN_RECENT_FIGURE_BULLETS bullets with a figure (none, when it has only one bullet): the
    METRICS rule asks it for 2 or 3 (prompt v55, `prompt_version` None for a new run). Every figure counts here, the
    person's own too. None when it has enough, and for a run made before v55."""
    job = current_job(resume) if made_since(prompt_version, RECENT_FIRST) else None
    if job is None:
        return None
    count = sum(has_figure(bullet) for bullet in job.bullets)
    if count >= min(MIN_RECENT_FIGURE_BULLETS, len(job.bullets)):
        return None
    return resume.profile.companies[job.company_index].name, count


MIN_FIRST_BULLETS_FOR_RETRY = 2  # two jobs that open without a figure (or the most recent one) are worth the fix round


# A percentage means little without its base ("by 20%" of 5,000 or of 500,000?), a recruiter's advice: every
# percentage that describes a change comes with its base in absolute terms, right beside it, written in varied ways:
# "by 22%, from 41 to 32 seconds", "from 41 to 32 seconds, a 22% drop", "by 17.8%, or $41,000 a year", once at most
# in brackets ("by 22% (from 41 to 32 seconds)"); or the result gives only the real numbers ("cut queue time from 41
# to 32 seconds"). A level or a share ("99.9% uptime", "used by 38% of users", "from 61% to 87%") needs none.
_PCT = r"(?<![\d,.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s?%"  # '1,200%' is one figure
_NOT_SHARE = r"(?!\s+of\b)"
_CHANGE_NOUN = (r"(?:increase|decrease|reduction|improvement|growth|drop|decline|rise|gain|cut|saving|uplift|lift"
                r"|boost|jump|fall)")
# Words between a percentage and its change noun name what changed ('a 17.8% cost reduction'), never a level
# ('99.9% uptime during growth') or a new phrase ('lift-and-shift', 'a 6% decline rate')
_FILLER = (r"(?:(?!(?:of|to|in|from|and|or|the|a|an|during|through|despite|amid|while|for|over|with|on|at|by|across"
           r"|after|before|since|uptime|availability|accuracy|coverage|slas?|slos?|share|rates?|precision|recall"
           r"|utili[sz]ation|occupancy)\b)[a-z][\w-]*\s+)")
# After a verb, the words before the percentage name what changed ('Cut AWS spend 17.8%'), never a level kept
# alongside ('Cut costs while maintaining 99.9% uptime', 'for top 5% accounts')
_VERB_FILLER = (r"(?:(?!(?:by|to|from|at|of|with|in|on|and|or|while|whilst|yet|but|without|despite|within|under|below"
                r"|above|for|top|bottom|kept|keep|keeps|keeping|maintain|maintains|maintained|maintaining|hold|holds"
                r"|held|holding|sustain|sustains|sustained|sustaining|hit|hits|hitting|reach|reached|reaching"
                r"|achieve|achieved|achieving)\b)[\w-]+\s+)")
_LEVEL_AFTER = r"(?!\s+(?:uptime|availability|accuracy|coverage|sla|slo|of)\b)"
_CHANGE_PCT = re.compile(
    rf"\bby\s+(?:(?:about|almost|nearly|over|more\s+than|up\s+to)\s+)?{_PCT}{_NOT_SHARE}"
    rf"|(?P<adj>{_PCT}\s+(?:faster|slower|fewer|less|lower|higher|more|smaller|larger|shorter|cheaper|quicker)\b)"
    rf"|(?P<noun>{_PCT}\s+(?:(?:year[\s-](?:over|on)[\s-]year|yoy|annual|monthly|quarterly)\s+)?"
    rf"(?P<filler>{_FILLER}{{0,2}}?){_CHANGE_NOUN}s?\b(?!\s+rates?\b)(?!-(?!off\b)))"
    rf"|{_PCT}\s+(?:year[\s-](?:over|on)[\s-]year|yoy|qoq|mom|quarter[\s-](?:over|on)[\s-]quarter"
    rf"|month[\s-](?:over|on)[\s-]month)\b"
    rf"|\b{_CHANGE_NOUN}s?\s+of\s+{_PCT}"
    rf"|\b(?:cut|cutting|reduced|reducing|lowered|lowering|increased|increasing|raised|raising|improved|improving"
    rf"|boosted|boosting|lifted|lifting|grew|growing|decreased|decreasing|saved|saving)\s+"
    rf"{_VERB_FILLER}{{0,3}}?{_PCT}{_NOT_SHARE}{_LEVEL_AFTER}"
    rf"|\b(?:up|down|grew|rose|fell|dropped|declined|jumped|climbed)\s+{_PCT}{_NOT_SHARE}", re.IGNORECASE)
_VALUE = r"[$€£]?\d[\d,]*(?:\.\d+)?"
_UNIT = (r"(?:ms|msec|milliseconds?|millis|million|billion|mn|bn|secs?|seconds?|s|mins?|minutes?|m|hrs?|hours?|h"
         r"|days?|d|weeks?|months?|years?"
         r"|[kKmMgGtTpP][bB]|[kKmMbB])")
_PAIR_BODY = (rf"(?P<was>{_VALUE})(?!\.?\d)(?:\s?(?P<was_unit>{_UNIT})\b)?(?!\s?%)"
              rf"(?P<gap>(?:(?!\bfrom\b)[^.;()]){{0,30}}?)\bto\s+"
              rf"(?P<now>{_VALUE})(?!\.?\d)(?:\s?(?P<now_unit>{_UNIT})\b)?(?!\s?%)")
_PAIR_FROM = re.compile(rf"\bfrom\s+{_PAIR_BODY}", re.IGNORECASE)  # '(p95 from 820 to 648 ms)', '(down from ...)'
_PAIR_IN_BRACKET = re.compile(rf"^\s*(?:[\w-]+:\s*)?(?:from\s+)?{_PAIR_BODY}", re.IGNORECASE)  # '(p95: 820 to 648 ms)'
_PAIR_LABEL = r"(?:[A-Za-z]{1,6}\d{1,3}(?:\.\d)?|(?-i:[A-Z]{2,6}))"  # what a pair measures: p95, p99.9, MTTR
# What may stand before 'from' in a base after a percentage: ', down from 41 to 32 s', ', p95 from 820 to 648 ms', a
# label with one short noun or 'down' (', p95 latency from 847 to 669 ms', ', p95 down from ...')
_FROM_LEAD = rf"(?:{_PAIR_LABEL}\s+(?:[a-z]{{1,15}}\s+)?)?(?:(?:down|up)\s+)?"
_PAIR_AFTER = re.compile(rf"^,?\s*{_FROM_LEAD}from\s+{_PAIR_BODY}", re.IGNORECASE)
_UNLABELLED_FROM = re.compile(r",?\s*(?:(?:down|up)\s+)?from\b", re.IGNORECASE)  # ', from', ', down from': no label
_SAME_CLAUSE = r"(?!\b(?:and|but|while|then|whereas)\b)"  # 'from 41 to 32 minutes and drove a 30% drop': two claims
_PAIR_BEFORE = re.compile(rf"\bfrom\s+{_PAIR_BODY}(?:{_SAME_CLAUSE}[^.;)%]){{0,25}}$", re.IGNORECASE)  # '..., a 22% drop'
_BRACKET_AFTER = re.compile(r"^(?:\.\d|[^.;()%]){0,60}?\(([^()]*)\)")
_LEVELS = re.compile(rf"(?:\bfrom\s+)?{_PCT}[^()]{{0,30}}?\bto\s+{_PCT}", re.IGNORECASE)  # '(from 3.1% to 3.2%)'
_LEVELS_AFTER = re.compile(rf"^,?\s*{_FROM_LEAD}from\s+{_PCT}[^()]{{0,30}}?\bto\s+{_PCT}", re.IGNORECASE)
_LEVELS_BEFORE = re.compile(rf"\bfrom\s+{_PCT}[^()]{{0,30}}?\bto\s+{_PCT}(?:{_SAME_CLAUSE}[^.;)%]){{0,25}}$",
                            re.IGNORECASE)
# An amount with its period is a base too: '(12 hours a week)', '(1,200 fewer alerts a month)', ', or 12 hours a week'
_AMOUNT = (r"\d[\d,.]*\s*(?:[a-z%]+\s+){0,4}?(?:(?:a|per|each|every)\s+(?:day|week|month|quarter|year|sprint|release"
           r"|night|run)|fewer|more|less|saved)\b")
_AMOUNT_IN_BRACKET = re.compile(_AMOUNT, re.IGNORECASE)
# ... never a comparison: ', or 3 times more than the year before', ', or 2 points more than planned', ', or 4x more'
# ... nor a beat over a plan: ', or 12 more deals than the target' ('than in 2022' is a change, and counts)
_NO_PLAN_COMPARISON = (r"(?!(?:(?![,;.]).)*\bthan\s+(?:the\s+|our\s+|its\s+)?(?:target|plan(?:ned)?|goal|forecast"
                       r"|budget|quota|expected|benchmark|average|industry|peers|region)\b)")
_OR_AMOUNT_AFTER = re.compile(rf"^,?\s*or\s+(?!\d[\d,.]*\s*(?:x|times|points?|pts?)\b){_NO_PLAN_COMPARISON}{_AMOUNT}"
                              rf"(?!\s+than\b)", re.IGNORECASE)
# A few words of the percentage's own clause before a base in words count, the way they do before a bracket: 'a 22%
# reduction in queue time, from 41 to 32 seconds', 'by 17.8% across 41 services, or $41,300 a year'
_WORDS_TO_COMMA = re.compile(rf"^(?:\.\d|,\d|{_SAME_CLAUSE}[^.;:()%,]){{1,60}}?(?=,\s)")
# Money after a percentage is its base only when it is the saving itself: never 'by 21%, protecting $2.3M in revenue'
_MONEY_AFTER = re.compile(r"^[,:]?\s*(?:(?:saving|saved|worth|or|about|roughly|which\s+is|that\s+is|for|(?:which|that)"
                          r"\s+saved|a\s+saving\s+of)\s+(?:(?:the\s+)?(?:company|team|business|clients?|customers?|us)"
                          r"\s+)?)?[$€£]\s?\d", re.IGNORECASE)
_SAVING_AFTER = re.compile(r"^,?\s*(?:saving|saved|freeing(?:\s+up)?|(?:which|that)\s+saved)\s+(?:(?:about|roughly"
                           r"|over|nearly)\s+)?[$€£]?\d", re.IGNORECASE)  # ', saving 12 hours a week'
_TO_AFTER = re.compile(rf"^,?\s*(?:(?:down|up)\s+)?to\s+{_VALUE}", re.IGNORECASE)  # 'by 23.4% to 11 minutes'
# A period after the percentage does not hide the base after it: 'Grew ARR 24.3% year-over-year to $12.4M'
_PERIOD_AFTER = re.compile(r"^\s+(?:(?:year|quarter|month)[\s-](?:over|on)[\s-](?:year|quarter|month)|yoy|qoq|mom"
                           r"|annually|yearly|quarterly|monthly|(?:a|per|each|every)\s+(?:year|quarter|month|week))\b",
                           re.IGNORECASE)
_MONEY_BEFORE = re.compile(rf"[$€£]\d(?:\.\d|\([^()]*\)|{_SAME_CLAUSE}[^.;%()]){{0,60}}$")  # 'saving $41,300 a year, a 17.8% cut'
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")
MIN_UNBASED_FOR_RETRY = 2  # one is only noted: like a single rounded figure, not worth a model call
MAX_BASE_GAP = 1.0  # percentage points between a percentage and the change its base shows
_TIME = {"ms": 0.001, "msec": 0.001, "millisecond": 0.001, "milliseconds": 0.001, "millis": 0.001, "s": 1, "sec": 1,
         "secs": 1, "second": 1, "seconds": 1, "min": 60, "mins": 60, "minute": 60, "minutes": 60, "h": 3600,
         "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "d": 86400, "day": 86400, "days": 86400,
         "week": 604800, "weeks": 604800, "month": 2629800, "months": 2629800, "year": 31557600, "years": 31557600}
_DATA = {"kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12, "pb": 1e15}
_COUNT = {"k": 1e3, "b": 1e9, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
# 'Kept checkout up 99.95% through Black Friday': a level held, not a change; never 'Kept churn flat while pushing
# activation up 12.4%'
_KEPT = re.compile(r"\b(?:kept|keep|keeps|keeping|stayed|stays|remained|remains|held|holding)\s+"
                   r"(?:(?!(?:while|whilst|and|but|then|whereas|yet)\b)[\w-]+\s+){0,3}$", re.IGNORECASE)
# The job post's own growth figures: a cover letter may quote them ('your 40% annual growth')
_GROWTH_WORDS = re.compile(r"\b(?:grow|grows|grew|grown|growing|growth|expand(?:s|ed|ing)?|expansion|increase[sd]?"
                           r"|rise|rises|rose|risen|rising|scal(?:e|es|ed|ing)|doubled|tripled|annually"
                           r"|year[\s-](?:over|on)[\s-]year|yoy)\b", re.IGNORECASE)
_SPEED_UP = re.compile(r"\b(?:sped|speed(?:s|ing)?)\s+up\b|\baccelerat\w*", re.IGNORECASE)
_FASTER = re.compile(r"\b(?:faster|quicker)\b", re.IGNORECASE)


class _Base(NamedTuple):
    """A percentage's base, where _attached_base found it."""
    based: bool
    pair: re.Match | None = None  # the 'from A to B' to check against the percentage
    used: int = 0  # where its base after it ends, in the text after the percentage
    # 'bracket', or a base in words after it: 'pair', 'to', 'money', 'saving', 'levels', 'amount'; or one before it:
    # 'pair before', 'money before', 'levels before'
    kind: str = ""
    start: int = 0  # where its base after it starts: the bracket, or the comma or word that leads it in


def _change_percentages(sentence: str):
    """(match, its _Base) for each percentage that describes a change; text before a percentage starts after the
    previous percentage's own base, so one base never counts for another."""
    matches = [m for m in _CHANGE_PCT.finditer(sentence)
               if not (m.group(0)[:2].lower() == "up" and _KEPT.search(sentence[: m.start()]))]
    start = 0
    for index, match in enumerate(matches):
        before = sentence[start: match.start()]
        after = sentence[match.end(): matches[index + 1].start() if index + 1 < len(matches) else len(sentence)]
        base = _attached_base(match, before, after)
        start = match.end() + base.used
        yield match, base


def _years(pair: re.Match | None) -> bool:
    """'from 2021 to 2023': a span of years, not a base; never '1,950 to 2,040' (a count). The comma a value can
    take along ('from 2021 to 2023, with ...') is the sentence's, not the year's."""
    return pair is not None and not (pair.group("was_unit") or pair.group("now_unit")) and all(
        _YEAR.fullmatch(pair.group(group).rstrip(",")) for group in ("was", "now"))


def _pair_before(match: re.Match, before: str) -> re.Match | None:
    """The pair right before a noun or adjective percentage ('from 41 to 32 seconds, a 22% drop'), or None. Never a
    span of years, nor 'Consolidated Kafka clusters from 14 to 6, a 17.8% cost reduction': that pair counts clusters,
    not costs."""
    pair = _PAIR_BEFORE.search(before)
    if pair and not _years(pair) and not (match.group("noun") and match.group("filler")):
        return pair
    return None


def _base_before(match: re.Match, before: str) -> _Base | None:
    """The base right before a noun or adjective percentage, or None: a pair ('from 41 to 32 seconds, a 22% drop';
    checked for agreement like any base), money ('saving $41,300 a year, a 17.8% cut') or levels ('from 4.1% to
    3.6%, a 12.2% drop')."""
    pair = _pair_before(match, before)
    if pair:
        return _Base(True, pair, 0, "pair before")
    if _MONEY_BEFORE.search(before):
        return _Base(True, None, 0, "money before")
    if _LEVELS_BEFORE.search(before):
        return _Base(True, None, 0, "levels before")
    return None


def _names_what_changed(lead: str, before: str) -> bool:
    """Whether a word that leads a base to its 'from' (', p95 latency from ...') also stands before the percentage
    ('Cut API latency by 21%'): then it measures the same thing, not another result."""
    cut = re.search(r"\bfrom\b", lead, re.IGNORECASE)
    words = re.findall(r"[A-Za-z][\w.]*", lead[: cut.start()] if cut else lead)
    return any(re.search(rf"(?<![\w-]){re.escape(word)}(?![\w-])", before, re.IGNORECASE)
               for word in words if word.lower() not in ("down", "up"))


def _attached_base(match: re.Match, before: str, after: str) -> _Base:
    """Whether the percentage has its base beside it, which kind and where: in brackets after it, in words after it
    (also after a few words of its own clause), or before it ('from 41 to 32 seconds, a 22% drop')."""
    bracket = _BRACKET_AFTER.match(after)
    if bracket:
        content = bracket.group(1)
        pair = _PAIR_FROM.search(content) or _PAIR_IN_BRACKET.search(content)
        pair = None if _years(pair) else pair
        if (pair or re.search(r"[$€£]\s?\d", content) or _LEVELS.search(content)
                or _AMOUNT_IN_BRACKET.search(content)):
            return _Base(True, pair, bracket.end(), "bracket", bracket.start(1) - 1)
    period = _PERIOD_AFTER.match(after)
    found = _base_after(after, period.end() if period else 0)
    words = None if found else _WORDS_TO_COMMA.match(after)
    if words:
        found = _base_after(after, words.end())
    noun = match.group("noun") or match.group("adj")
    if found and found.kind in ("pair", "levels"):
        labelled = not _UNLABELLED_FROM.match(after, found.start)
        agrees = _agrees(match, found.pair, before) if found.pair else None
        if (words is not None or labelled) and agrees is not True:
            # 'from 820 to 648 ms, a 21% drop, p99 from 1,900 to 1,200 ms': what only a label or a few words lead to,
            # and does not agree, is another result; a base right before the percentage is its own
            own = _base_before(match, before) if noun else None
            if own:
                return own
            # 'Cut churn by 12.2%, NPS up from 31 to 38': another result, unless it names what changed ('Cut API
            # latency by 21%, p95 latency from 820 to 648 ms')
            if labelled and not _names_what_changed(after[found.start:], before):
                return _Base(False)
    if found:
        return found
    if noun:
        pair = _pair_before(match, before)
        if pair:
            return _Base(True, pair, 0, "pair before")
        if _MONEY_BEFORE.search(before):
            return _Base(True, None, 0, "money before")
        if _LEVELS_BEFORE.search(before):
            return _Base(True, None, 0, "levels before")
    return _Base(False)


_BASES_AFTER = (("to", _TO_AFTER), ("money", _MONEY_AFTER), ("saving", _SAVING_AFTER), ("levels", _LEVELS_AFTER),
                ("amount", _OR_AMOUNT_AFTER))


def _base_after(after: str, at: int) -> _Base | None:
    """A base in words that starts at `at` in the text after a percentage: ', from 41 to 32 seconds', ' to 11
    minutes', ', or $41,000 a year', ', saving 12 hours a week', ', from 3.1% to 3.5%', ', or 1,200 fewer alerts a
    month'; None when there is none."""
    rest = after[at:]
    pair = _PAIR_AFTER.match(rest)
    if pair and not _years(pair):
        return _Base(True, pair, at + pair.end(), "pair", at)
    for kind, pattern in _BASES_AFTER:
        found = pattern.match(rest)
        if found:
            return _Base(True, None, at + found.end(), kind, at)
    return None


def _scale(unit: str, other: str, money: bool) -> tuple[str, float] | None:
    """(dimension, factor) of a unit; 'm' is minutes beside hours, millions beside money."""
    if unit in _DATA:
        return "data", _DATA[unit]
    if unit == "m":
        if other in _TIME and other != "m":
            return "time", 60
        return ("count", 1e6) if money or other in _COUNT else ("m", 1)
    if unit in _TIME:
        return "time", _TIME[unit]
    if unit in _COUNT:
        return "count", _COUNT[unit]
    return None


def _number(value: str) -> float:
    return float(value.lstrip("$€£").replace(",", ""))


def pair_values(pair: re.Match) -> tuple[float, float] | None:
    """(A, B) of 'from A to B' on one scale ('from 1.2s to 820ms' is (1.2, 0.82)), or None when the two ends cannot
    be compared (different kinds of unit, years, a second number before 'to')."""
    if re.search(r"\d", pair.group("gap") or "") or _years(pair):
        return None  # 'from 1h 20m to 41m': a second number before 'to'; 'from 2019 to 2022': years, not a base
    raw_was, raw_now = (pair.group("was_unit") or "").lower(), (pair.group("now_unit") or "").lower()
    money_was, money_now = pair.group("was")[:1] in "$€£", pair.group("now")[:1] in "$€£"
    money = money_was or money_now
    plain_unit = raw_now if money_was else raw_was
    if money_was != money_now and plain_unit != "m" and (plain_unit in _TIME or plain_unit in _DATA):
        return None  # 'from $6.20 to 3 minutes per invoice': money and time
    was, now = _number(pair.group("was")), _number(pair.group("now"))
    if bool(raw_was) != bool(raw_now):
        unit = raw_was or raw_now
        bare = (pair.group("now") if raw_was else pair.group("was")).lstrip("$€£").split(".")[0]
        full = "," in bare or len(bare) >= 4
        scale = ("count", 1e6) if unit == "m" and full else _scale(unit, unit, money)  # beside 980,000, M is millions
        if scale and scale[0] == "count" and full:
            # '980,000 to 1.2M': the bare end is written in full, only the other one in millions
            was, now = (was * scale[1], now) if raw_was else (was, now * scale[1])
            return (was, now) if was > 0 else None
    was_unit, now_unit = raw_was or raw_now, raw_now or raw_was  # 'from 41 to 32 seconds': one unit for both
    if was_unit:
        scale_was, scale_now = _scale(was_unit, now_unit, money), _scale(now_unit, was_unit, money)
        if scale_was is None or scale_now is None or scale_was[0] != scale_now[0]:
            return None
        was, now = was * scale_was[1], now * scale_now[1]
    return (was, now) if was > 0 else None


def pair_change(pair: re.Match) -> float | None:
    """The change, in percent, from A to B ('from 1.2s to 820ms' is 31.7), or None when the two ends cannot be
    compared."""
    values = pair_values(pair)
    return abs(values[0] - values[1]) / values[0] * 100 if values else None


def unbased_percentages(text: str, ignore: frozenset[str] = frozenset()) -> list[str]:
    """The percentages in a text that describe a change but have no base beside them ('cut costs by 23.4%').
    `ignore`: figures that are not the candidate's (the company's own growth, quoted from the job post), by value:
    the post's '38.0%' is also '38%'."""
    ignored = {_canonical(figure.rstrip("%")) for figure in ignore}
    found: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        for match, base in _change_percentages(sentence):
            if not base.based and _percent_of(match) not in ignored:
                found.append(match.group(0))
    return found


def _agrees(match: re.Match, pair: re.Match, before: str) -> bool | None:
    """Whether the change from A to B is the percentage, give or take MAX_BASE_GAP points; None when A and B cannot
    be compared. `before`: the text before the percentage, where 'sped up' makes it a change in speed."""
    values = pair_values(pair)
    if values is None:
        return None
    was, now = values
    percent = float(re.search(_PCT, match.group(0)).group(0).replace(" ", "").replace(",", "")  # type: ignore[union-attr]
                    .rstrip("%"))
    changes = [abs(was - now) / was * 100]
    if now > 0 and (_FASTER.search(match.group(0)) or _SPEED_UP.search(before)):
        changes.append((was / now - 1) * 100)  # '140% faster (from 12 to 5 minutes)': 2.4 times the speed
    return any(abs(change - percent) <= MAX_BASE_GAP for change in changes)


def _mismatch(sentence: str, match: re.Match, base: _Base) -> str | None:
    """The base of one percentage when it does not agree with it ('from 41 to 38 seconds' for 'by 22%'), else None."""
    if base.pair is None or _agrees(match, base.pair, sentence[: match.start()]) is not False:
        return None
    pair = base.pair  # the pair itself: 'from 41 to 38 seconds', never ', from 41 to 38' or 'from 41 to 38, a'
    end = pair.end("now_unit") if pair.group("now_unit") else pair.end("now")
    return pair.string[pair.start():end].strip(" ,")


def base_mismatches(text: str) -> list[str]:
    """Bases that do not agree with their own percentage ('by 22%, from 41 to 38 seconds')."""
    found: list[str] = []
    for sentence in _SENTENCE_END.split(text):
        for match, base in _change_percentages(sentence):
            mismatch = _mismatch(sentence, match, base)
            if mismatch:
                found.append(mismatch)
    return found


def posting_figures(jd: str) -> frozenset[str]:
    """The job post's own change figures ('We grew 40% last year', 'grown 40% annually'), which a cover letter may
    quote; never its benefits ('up to 20% travel', 'a 4% 401(k) match')."""
    figures = {re.search(_PCT, m.group(0)).group(0).replace(" ", "") for m in _CHANGE_PCT.finditer(jd)}  # type: ignore[union-attr]
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", jd):
        if _GROWTH_WORDS.search(sentence):
            figures.update(match.replace(" ", "") for match in re.findall(_PCT, sentence))
    return frozenset(figures)


def unbased_percentage_problems(resume: Resume, letter: CoverLetter | None = None, jd: str = "") -> list[str]:
    """"'by 23.4%' (Northwind Labs)" for every percentage without its base, in the summary, the bullets and the
    cover letter. A percentage the job post itself gives (the company's growth) is the company's, not a claim."""
    posting = posting_figures(jd)
    return [f"'{found}' ({where})" for where, text in prose_places(resume, letter)
            for found in unbased_percentages(text, posting if where.startswith("cover letter") else frozenset())]


def base_mismatch_problems(resume: Resume, letter: CoverLetter | None = None) -> list[str]:
    return [f"'{found}' ({where})" for where, text in prose_places(resume, letter) for found in base_mismatches(text)]


# ------------------------------------------------------------------ figures in varied shapes
# The same "by 23.4% (from 47 to 36 minutes)" in every bullet reads as a template, a sign of AI-written text. The
# prompt asks for a mix: about half of the results as the real numbers alone ('cut pipeline runtime from 47 to 36
# minutes'), the others with their base in words ('by 41.2%, from 97 to 57'), a base in brackets at most once.
# vary_figures makes sure of it on every AI-written draft: models do not always follow a prompt, and the time limit
# often skips the rewrite pass. Each figure keeps its context: only a percentage is ever dropped, and only where its
# real numbers stay beside it.
_ZERO_DECIMAL = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+|\d+)\.0+(?=\s?%)")  # '62.0%'; never '10.05%'
_OWN_PERCENT = re.compile(r"(?<![\d,.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s?(?:%|percent\b|per\s+cent\b)",
                          re.IGNORECASE)
# ... and with a decimal comma, as much of Europe writes it: '41,2 %' is 41.2 ('1,200%' keeps its thousands)
_OWN_PERCENT_COMMA = re.compile(r"(?<![\d,.])(\d+),(\d{1,2})(?!\d)\s?(?:%|percent\b|per\s+cent\b)", re.IGNORECASE)
_FIGURE_VALUE = re.compile(r"(?<![\w.,])[$€£]?(\d[\d,]*(?:\.\d+)?)")
_SENTENCE_GAP = re.compile(r"((?<=[.!?;])\s+)")  # where _SENTENCE_END splits, kept
_BY_LEAD = re.compile(r"by\s+", re.IGNORECASE)
_LEAD_WORDS = re.compile(r"[^\d$€£]*")  # the words that lead a base in: ', from', ', or', ' to'
_FROM_CLAUSE = re.compile(r",?\s*(?=from\s)", re.IGNORECASE)  # ', from 85 to 50'
_OR_CLAUSE = re.compile(r",?\s*or\s+", re.IGNORECASE)  # ', or $41,000 a year'
_FROM_WORD = re.compile(r"\bfrom\b", re.IGNORECASE)
_CLAUSE_MARK = re.compile(r"[,;:](?=\s)")  # where a clause starts or ends; never the comma of '2,513'
_CLAUSE_REST = re.compile(r"(?:[.,]\d|[^,;:.!?()])*")  # to the end of a clause; '$41,300' and '1.2' stay whole
_PAIR_LEAD = re.compile(rf"(?:from\s+)?{_PAIR_BODY}", re.IGNORECASE)  # 'from 47 to 36 minutes', '47 to 36 minutes'
_LEVELS_LEAD = re.compile(rf"(?:from\s+)?(?P<first>{_PCT})[^()]{{0,30}}?\bto\s+{_PCT}", re.IGNORECASE)
_LABELLED_PAIR = re.compile(rf"(?P<label>{_PAIR_LABEL})(?::\s*|\s+from\s+){_PAIR_BODY}", re.IGNORECASE)  # 'p95: ...'
# An amount that reads well after 'by': '12 hours a week'; never '1,200 fewer alerts a month'
_PLAIN_AMOUNT = re.compile(r"\d[\d,.]*\s*(?:(?!(?:fewer|more|less|saved)\b)[a-z%]+\s+){0,4}?(?:a|per|each|every)\s+"
                           r"(?:day|week|month|quarter|year|sprint|release|night|run)\b", re.IGNORECASE)
# Money is the size of a change only as an amount with its period, and nothing else: '$24,000 a year', '£12K a
# month', '$41,300 annually'. '$4.1M' alone may be the new level, '€1.2M budget' or '$2.36M against a $2M target'
# is no change at all: those stay as they are
_MONEY_AMOUNT = re.compile(
    r"[$€£]\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:[kmb]|mn|bn|million|billion)\b)?"
    r"(?:\s+(?:(?:a|per|each|every)\s+(?:day|week|month|quarter|year|sprint|release|night|run)|annually|yearly"
    r"|quarterly|monthly|weekly|daily)|\s?/\s?(?:day|wk|week|mo|month|qtr|quarter|yr|year))", re.IGNORECASE)
_APPOSITION = re.compile(r",\s+(?:an?\s+)?$")  # ', a ' before '21% drop': the drop says the change once more
# ... which can go when the sentence ends or goes on with its own clause: '..., a 21% drop, with Redis caching';
# never when 'and' goes on with it ('a 22% drop and a 9-point rise in NPS')
_APPOSITION_END = re.compile(r"\s*(?:,(?!\s*and\b)|[.;:!?)]|$)|\s+(?:for|with|by|across|after|while|through|using|via"
                             r"|so|when|once|since)\b", re.IGNORECASE)
_GOES_ON = re.compile(r"\s*[\w$€£]")  # the sentence goes on with a word after a clause: a comma closes it
# A period after a bracket belongs to its base: '(from 97 to 57) a week', never 'a year later' or 'each quarter of'
# ... only when the clause ends right after it: never 'a quarter ahead of plan' or 'per release cycle'
_PERIOD_PHRASE = re.compile(r"\s+(?:(?:a|per|each|every)\s+(?:day|week|month|quarter|year|sprint|release|night|run)"
                            r"|annually|yearly|quarterly|monthly|weekly|daily)\b(?!-)"
                            r"(?=\s*(?:[,.;:!?)]|$)|\s+(?:with|by|for|across|through|using|via|while|so|when|once"
                            r"|since)\b)", re.IGNORECASE)
VARY_SENTENCE_LIMIT = 1200  # characters: a longer sentence is no resume sentence, and is left as it is
VARY_FIGURES_LIMIT = 48  # percentages read per document: a resume holds far fewer, so odd text never takes long


@dataclasses.dataclass
class _FigureShapes:
    """What vary_figures has met so far in one document (the resume, or a cover letter), in reading order."""
    own: frozenset[str]  # the candidate's own percentages ('41.2'): never dropped
    bracket_kept: bool = False
    last: str = ""  # the shape of the last rewrite, 'real' or 'words': the next one takes the other when it can
    shapes: set[tuple[str, str, str]] = dataclasses.field(default_factory=set)  # the bracket-free shapes so far
    read: int = 0  # the percentages read so far


def _canonical(number: str) -> str:
    """One spelling per value: '41.20' and '41.2', '1,200' and '1200', '62.0' and '62'."""
    digits = number.replace(",", "")
    return digits.rstrip("0").rstrip(".") if "." in digits else digits


def _percent_of(match: re.Match) -> str:
    """'41.2' for the percentage in a _CHANGE_PCT match ('by 41.2%')."""
    return _canonical(re.search(_PCT, match.group(0)).group(0).rstrip("% "))  # type: ignore[union-attr]


def _applied(text: str, edit: tuple[int, int, str]) -> str:
    start, end, replacement = edit
    return text[:start] + replacement + text[end:]


def _shape(sentence: str, match: re.Match, base: _Base) -> tuple[str, str, str]:
    """The words around a percentage and its base, so two figures written alike are found: ('by', 'pair', ', from')
    for 'by 41.2%, from 85 to 50' and for 'by 23.4%, from 47 to 36 minutes'."""
    head = ("adj" if match.group("adj") else "noun" if match.group("noun")
            else "by" if _BY_LEAD.match(match.group(0)) else "verb")
    if base.kind.endswith("before"):
        return head, base.kind, ""
    clause = sentence[match.end() + base.start: match.end() + base.used]
    return head, base.kind, " ".join(_LEAD_WORDS.match(clause).group(0).split()).lower()  # type: ignore[union-attr]


def _from_before(sentence: str, at: int) -> bool:
    """The clause before `at` already says 'from' ('Grew traffic from organic search by 64%'): the real numbers alone
    would read 'from ... from'. The clause starts after the last comma, semicolon or colon ('2,513' has none)."""
    start = max((mark.end() for mark in _CLAUSE_MARK.finditer(sentence, 0, at)), default=0)
    return _FROM_WORD.search(sentence, start, at) is not None


def _real_numbers(sentence: str, match: re.Match, base: _Base) -> tuple[int, int, str] | None:
    """The edit that drops the percentage and keeps its real numbers, where that reads naturally, else None: 'by
    23.4% (from 47 to 36 minutes)' and 'by 23.4%, from 47 to 36 minutes' -> 'from 47 to 36 minutes', 'by 23.4% (47
    to 36 minutes)' -> 'from 47 to 36 minutes', 'by 18.2% ($24,000 a year)' and 'by 18.2%, or $24,000 a year' -> 'by
    $24,000 a year', 'from 820 to 648 ms, a 21% drop' -> 'from 820 to 648 ms'. Never for a span of years, a
    labelled pair ('p95: 820 to 648 ms'), money that is no amount with its period ('$4.1M ARR', '€1.2M budget'), an
    amount that reads badly after 'by' ('1,200 fewer alerts a month'), a clause that already says 'from', or a
    percentage after money ('at £310K a year, 18% cheaper': the money may be a price or a level, not the change)."""
    if base.kind.endswith("before"):
        lead = _APPOSITION.search(sentence, max(0, match.start() - 8), match.start())
        if (base.kind != "money before" and (match.group("noun") or match.group("adj")) and lead
                and _APPOSITION_END.match(sentence, match.end())):
            return lead.start(), match.end(), ""
        return None
    by = _BY_LEAD.match(match.group(0))
    if by is None or sentence[match.end(): match.end() + base.start].strip():
        return None  # not 'by P%', or words stand between the percentage and its base
    end = match.end() + base.used
    if base.kind == "bracket":
        content = sentence[match.end() + base.start + 1: end - 1].strip()
    elif base.kind in ("pair", "levels", "money", "amount"):
        clause = sentence[match.end() + base.start: end]
        lead = (_FROM_CLAUSE if base.kind in ("pair", "levels") else _OR_CLAUSE).match(clause)
        if lead is None:
            return None  # ', down from 41 to 32 seconds' and ', saving $41,000 a year' stay
        content = clause[lead.end():]
    else:
        return None  # ' to 11 minutes'
    pair = _PAIR_LEAD.match(content)
    pair = None if _years(pair) else pair
    levels = None if pair else _LEVELS_LEAD.match(content)
    if pair or levels:
        if _from_before(sentence, match.start()):
            return None
        first = pair.start("was") if pair else levels.start("first")  # type: ignore[union-attr]
        return match.start(), end, "from " + content[first:]
    if content[:1] in "$€£":
        if base.kind != "bracket":  # in words, the amount runs to the end of its clause: ', or $41,300 a year'
            start = end - len(content)
            content = _CLAUSE_REST.match(sentence, start).group(0).rstrip()  # type: ignore[union-attr]
            end = start + len(content)
        return (match.start() + by.end(), end, content) if _MONEY_AMOUNT.fullmatch(content) else None
    if _PLAIN_AMOUNT.match(content):
        return match.start() + by.end(), end, content
    return None


def _as_clause(content: str) -> str | None:
    """A bracket's base written as a clause after a comma, or None: 'from 47 to 36 minutes' for '47 to 36 minutes',
    'p95 from 820 to 648 ms' for 'p95: 820 to 648 ms', 'or $41,000 a year' and 'or 1,200 fewer alerts a month' for an
    amount; a base that starts with a word keeps it ('saving $41,000 a year', 'down from 41 to 32 seconds'). Money
    gets 'or' only as an amount with its period: '$4.1M ARR' or '$2.36M against a $2M target' stays in its bracket."""
    pair = _PAIR_LEAD.match(content)
    if pair and not _years(pair):
        return "from " + content[pair.start("was"):]
    levels = _LEVELS_LEAD.match(content)
    if levels:
        return "from " + content[levels.start("first"):]
    label = _LABELLED_PAIR.match(content)
    if label:
        return f"{label.group('label')} from {content[label.start('was'):]}"
    if content[:1].isalpha():
        return content
    if content[:1] in "$€£":
        return "or " + content if _MONEY_AMOUNT.fullmatch(content) else None
    if re.match(_NO_PLAN_COMPARISON, content, re.IGNORECASE) is None:
        return None  # '(12 more deals than the target)': a beat over a plan, never 'or' the change itself
    return "or " + content if _AMOUNT_IN_BRACKET.match(content) else None


def _base_in_words(sentence: str, match: re.Match, base: _Base) -> tuple[int, int, str] | None:
    """The edit that writes a bracketed base as a clause, or None: '21% faster (from 14 to 11 minutes)' -> '21%
    faster, from 14 to 11 minutes'; 'by 37.2% (1,200 fewer alerts a month)' -> 'by 37.2%, or 1,200 fewer alerts a
    month'. A period right after the bracket joins the clause ('(from 97 to 57) a week' -> ', from 97 to 57 a
    week'). A comma also closes the clause when the sentence goes on with a word ('..., from 47 to 36 minutes, while
    supporting 42 engineers'), never before a full stop, a comma, a semicolon or the end."""
    opening, end = match.end() + base.start, match.end() + base.used
    clause = _as_clause(sentence[opening + 1: end - 1].strip())
    if clause is None:
        return None
    period = _PERIOD_PHRASE.match(sentence, end)
    if period:
        clause, end = f"{clause} {' '.join(period.group(0).split())}", period.end()
    start = len(sentence[:opening].rstrip())
    lead = " " if sentence[:start].endswith((",", ";", ":")) else ", "
    return start, end, lead + clause + ("," if _GOES_ON.match(sentence, end) else "")


@lru_cache(maxsize=128)
def _base_problems(sentence: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(the percentages without their base, the bases that disagree) in one version of a sentence, read once."""
    return tuple(unbased_percentages(sentence)), tuple(base_mismatches(sentence))


def _sound(sentence: str, edit: tuple[int, int, str], elsewhere: int, dropped: str | None) -> bool:
    """The edited sentence keeps every number but the dropped percentage, leaves no percentage without its base or
    with one that disagrees, and chains no more '-ing' clauses than allowed (`elsewhere`: those in the rest of its
    text)."""
    new = _applied(sentence, edit)
    values = Counter(_canonical(value) for value in _FIGURE_VALUE.findall(new))
    if dropped is not None:
        values[dropped] += 1
    (unbased, mismatched), (unbased_before, mismatched_before) = _base_problems(new), _base_problems(sentence)
    chained = len(_ING_CLAUSE.findall(new)) + elsewhere
    return (values == Counter(_canonical(value) for value in _FIGURE_VALUE.findall(sentence))
            and Counter(unbased) <= Counter(unbased_before) and Counter(mismatched) <= Counter(mismatched_before)
            and chained <= max(MAX_ING_CLAUSES, len(_ING_CLAUSE.findall(sentence)) + elsewhere))


def _shape_after(sentence: str, match: re.Match, edit: tuple[int, int, str] | None) -> tuple[str, str, str] | None:
    """The shape the percentage would have after the edit (one after it, so it keeps its place)."""
    if edit is None:
        return None
    new = _applied(sentence, edit)
    return next((_shape(new, other, base) for other, base in _change_percentages(new)
                 if other.start() == match.start() and base.based), None)


def _figure_edit(sentence: str, match: re.Match, base: _Base, state: _FigureShapes,
                 elsewhere: int) -> tuple[int, int, str] | None:
    """The edit for one percentage and its base, or None to keep them. The first base in brackets stays; each later
    one is written as the real numbers alone or as a clause, taking turns. A bracket-free shape already used is
    written as the real numbers alone where that reads naturally. The candidate's own figures are never dropped, nor
    a percentage whose base disagrees with it: the checks show it, so the person or the fix round puts it right."""
    keep = _percent_of(match) in state.own or _mismatch(sentence, match, base) is not None
    if base.kind == "bracket":
        if not state.bracket_kept:
            state.bracket_kept = True
            return None
        edits = {"real": None if keep else _real_numbers(sentence, match, base),
                 "words": _base_in_words(sentence, match, base)}
        shape = _shape_after(sentence, match, edits["words"])
        order = ("real", "words") if state.last != "real" or shape in state.shapes else ("words", "real")
        for name in order:
            edit = edits[name]
            if edit and _sound(sentence, edit, elsewhere, _percent_of(match) if name == "real" else None):
                state.last = name
                if name == "words" and shape:
                    state.shapes.add(shape)
                return edit
        return None  # it reads naturally in neither shape: the bracket stays
    shape = _shape(sentence, match, base)
    if shape in state.shapes and not keep:
        edit = _real_numbers(sentence, match, base)
        if edit and _sound(sentence, edit, elsewhere, _percent_of(match)):
            state.last = "real"
            return edit
    state.shapes.add(shape)
    return None


def _varied_sentence(sentence: str, state: _FigureShapes, elsewhere: int) -> str:
    """One sentence with its figures varied (see _figure_edit), each percentage met once, in order."""
    if len(sentence) > VARY_SENTENCE_LIMIT:
        return sentence
    cursor = 0
    while state.read < VARY_FIGURES_LIMIT:
        found = next(((m, base) for m, base in _change_percentages(sentence) if m.start() >= cursor and base.based),
                     None)
        if found is None:
            break
        state.read += 1
        match, base = found
        edit = _figure_edit(sentence, match, base, state, elsewhere)
        if edit is None:
            cursor = match.end() + base.used
            continue
        sentence = _applied(sentence, edit)
        cursor = edit[0] + len(edit[2])
    return sentence


def _varied(texts: list[str], allowed_text: str) -> list[str]:
    """The texts of one document, in reading order, with their figures in varied shapes:
    a) a percentage loses a '.0' ('62.0%' -> '62%');
    b) the first base in brackets stays, and each later one is rewritten, taking turns: as the real numbers alone
       where that reads naturally ('by 23.4% (from 47 to 36 minutes)' -> 'from 47 to 36 minutes', 'by 18.2% ($24,000 a
       year)' -> 'by $24,000 a year'), else as a clause ('by 28.5%, from 350ms to 250ms', 'by 37.2%, or 1,200 fewer
       alerts a month'); a bracket that is no base ('(SSO)', '(p95)') is never touched;
    c) a bracket-free shape used before ('by 41.2%, from 85 to 50') is written as the real numbers alone where that
       reads naturally;
    d) a percentage in `allowed_text` (the hints and the computed facts) is the candidate's own: never dropped, and its
       '.0' stays as written; '41,2 %' there is the 41.2% the draft writes.
    No number changes value, no value before or after and no amount is removed, every percentage keeps a base that
    agrees with it, and a second run changes nothing."""
    written = {match.group(1) for match in _OWN_PERCENT.finditer(allowed_text)} | {
        f"{match.group(1)}.{match.group(2)}" for match in _OWN_PERCENT_COMMA.finditer(allowed_text)}
    state = _FigureShapes(own=frozenset(_canonical(number) for number in written))
    varied: list[str] = []
    for text in texts:
        text = _ZERO_DECIMAL.sub(lambda m: m.group(0) if m.group(0) in written else m.group(1), text)
        parts = _SENTENCE_GAP.split(text)  # sentences, and the spaces between them
        chained = [len(_ING_CLAUSE.findall(part)) for part in parts]
        for index in range(0, len(parts), 2):
            elsewhere = sum(chained[0::2]) - chained[index]
            parts[index] = _varied_sentence(parts[index], state, elsewhere)
            chained[index] = len(_ING_CLAUSE.findall(parts[index]))
        varied.append("".join(parts))
    return varied


def vary_figures(resume: Resume, allowed_text: str = "") -> list[str]:
    """Figures and their bases in varied shapes in the summary and the bullets, in reading order (see _varied), on
    an AI-written draft only: text the person edited stays as typed. Changes the resume in place and returns the
    texts that changed, as they are now. `allowed_text`: the hints and the computed facts."""
    texts = [resume.summary, *(bullet for exp in resume.experience for bullet in exp.bullets)]
    varied = _varied(texts, normal(allowed_text))  # the hints' '38 percent' is the text's '38%' (numerals.py)
    resume.summary, rest = varied[0], iter(varied[1:])
    for exp in resume.experience:
        exp.bullets = [next(rest) for _bullet in exp.bullets]
    return [new for old, new in zip(texts, varied) if new != old]


def vary_letter_figures(letter: CoverLetter, allowed_text: str = "") -> list[str]:
    """The same for an AI-written cover letter, a document of its own: its first base in brackets stays, whatever
    the resume holds. Each of its sentences is one text, so its '-ing' clauses are counted per sentence, the way
    cover_plain_problems reads a letter. Changes the letter in place and returns the paragraphs that changed."""
    paragraphs = list(letter.paragraphs)
    pieces = [_sentence_pieces(paragraph) for paragraph in paragraphs]
    varied = iter(_varied([sentence for parts in pieces for sentence in parts[0::2]], normal(allowed_text)))
    letter.paragraphs = ["".join(next(varied) if index % 2 == 0 else part for index, part in enumerate(parts))
                         for parts in pieces]
    return [new for old, new in zip(paragraphs, letter.paragraphs) if new != old]


def first_bullet_problems(resume: Resume, plan: str = "A", prompt_version: str | None = None) -> list[str]:
    """Jobs whose first bullet carries no figure, most recent first. A recruiter's six-second scan reads only that
    bullet, so it should show the work the post asks for most, with that project's size and its result (prompt v54;
    the job's biggest win before). Every job, in both plans, since prompt v55 (`prompt_version` None for a new run:
    every job's first bullet gives its size and its result); in a Plan B (`plan`) run made before, only the most recent
    jobs (tailored_jobs), as an older job's first bullet was its own then."""
    jobs = resume.experience if made_since(prompt_version, RECENT_FIRST) else tailored_jobs(resume, plan)
    return [resume.profile.companies[exp.company_index].name for exp in jobs
            if exp.bullets and not has_figure(exp.bullets[0])]


# What a draft adds after the role: a domain, areas of work or skills ("AI Engineer | AI Platforms", "Full-Stack
# Engineer - Payments")
_AFTER_ROLE = re.compile(r"\s*\|.*$|\s+-\s+.*$")


# Level words before a role ("Senior Data Engineer"); "Tech Lead" and a bare "Lead" stay
_LEVEL_WORD = r"(?:senior|sr|staff|lead|principal|junior|jr|associate|graduate|mid-level|entry-level)\.?"
_LEADING_LEVEL = re.compile(rf"^(?:{_LEVEL_WORD}\s+)+(?=\S)", re.IGNORECASE)


# A posting title's level word, as seniority_of names it ('Sr.' -> 'Senior')
_SENIORITY_WORDS = {
    "senior": "Senior", "sr": "Senior", "staff": "Staff", "lead": "Lead", "principal": "Principal",
    "junior": "Junior", "jr": "Junior", "associate": "Associate", "graduate": "Graduate", "mid-level": "Mid-level",
    "entry-level": "Entry-level", "intern": "Intern", "trainee": "Trainee",
}


def seniority_of(role: str) -> str:
    """The level a posting's title names, which the cover letter's prompt gives as its seniority (prompt v57: read from
    the title, no longer asked of the model): its first level word wherever it stands ('Senior Data Engineer',
    'Software Engineer, Senior', 'Software Engineer (Senior)' and 'Senior/Staff Platform Engineer' -> 'Senior';
    'Sr. Data Engineer' -> 'Senior'; 'Mid Level Developer' -> 'Mid-level'), else its level number ('Software Engineer
    II' -> 'II'), else "" (the prompt then says it is not stated)."""
    low = re.sub(r"\b(mid|entry)[\s-]+level\b", r"\1-level", role.lower())
    for word in re.findall(r"[a-z]+(?:-level)?", low):
        if word in _SENIORITY_WORDS:
            return _SENIORITY_WORDS[word]
    match = _ROLE_LEVEL.match(role.strip())
    return match.group("level") if match else ""


def _without_level(role: str) -> str:
    """'Senior Data Engineer' -> 'Data Engineer', 'AI Engineer II' -> 'AI Engineer'."""
    role = _LEADING_LEVEL.sub("", role.strip())
    match = _ROLE_LEVEL.match(role)
    return match.group("role") if match else role


# The software fields a generic role may name after its comma ('Software Engineer, Backend'), each as one lower-case
# word without spaces or hyphens (_JOINED_FIELDS gives a joined one's two words), and that generic role, with level
# words before it and a level number after it ('Senior Software Engineer II'). A level after the comma is the role's,
# as _title_core reads it: a part that is only a level ('Software Engineer, Backend, Senior'), or a level number after
# the field ('Software Engineer, Backend II', as the bare 'Engineer, Platform II' writes it)
_COMMA_FIELDS = frozenset({"backend", "frontend", "fullstack", "mobile", "ios", "android"})
_GENERIC_ROLE = re.compile(r"software\s+(?P<noun>engineer|developer)", re.IGNORECASE)
_LEVEL_PART = re.compile(rf"\s*(?:{_LEVEL_WORD}|{_LEVEL_NAMES}|[1-5])\s*", re.IGNORECASE)


def _comma_field_words(text: str) -> list[str]:
    """The words of a software field a generic role may name after its comma (_COMMA_FIELDS), in any spelling ('Back
    End', 'back-end', 'Backend': ['Back', 'End'], ['back', 'end'], ['Backend']); [] for anything else ('Payments',
    'Backend Systems')."""
    words = re.split(r"[\s-]+", text.strip())
    field = "".join(words).lower()
    if field not in _COMMA_FIELDS or (len(words) > 1 and " ".join(words).lower() != _JOINED_FIELDS.get(field)):
        return []
    return words


def _comma_field_title(role: str, rest: str) -> str:
    """The title of a software field written after the comma of a generic software role, with that role's levels and
    noun (the owner's choice, prompt v53): 'Software Engineer' and 'Backend' -> 'Backend Engineer', 'Senior Software
    Engineer' and 'Full Stack' -> 'Senior Full-Stack Engineer' (a field of two words takes a hyphen, as the HEADLINE
    example writes; one word, or one with a hyphen, stays as written), 'Software Engineer II' and 'Backend' -> 'Backend
    Engineer II', 'Software Developer' and 'iOS' -> 'iOS Developer'. A field word in small letters after a noun with a
    capital takes one, as a title is written ('backend' -> 'Backend', 'ios' -> 'iOS'); a title all in small letters or
    all in capitals keeps its own style. '' for anything else, which reads as before: a team ('Payments'), another field
    ('Data', 'Security'), more than one part ('Backend, Payments'), a field with more words ('Backend Systems') or
    another role before the comma ('Data Engineer', 'Mobile Software Engineer')."""
    parts = [part.strip() for part in rest.split(",") if not _LEVEL_PART.fullmatch(part)]
    after = _ROLE_LEVEL.match(parts[0]) if len(parts) == 1 else None  # 'Backend II'
    words = _comma_field_words(after.group("role") if after else parts[0]) if len(parts) == 1 else []
    if not words:
        return ""
    role = " ".join(role.split())
    lead = _LEADING_LEVEL.match(role)
    core = role[lead.end():] if lead else role
    trail = _ROLE_LEVEL.match(core)
    generic = _GENERIC_ROLE.fullmatch(trail.group("role") if trail else core)
    if not generic or (trail and after):  # never two level numbers
        return ""
    number = trail or after
    level = f" {number.group('level')}" if number else ""
    noun = generic.group("noun")
    if noun[0].isupper():  # 'Software Engineer, backend' -> 'Backend Engineer', as the line under the name writes it
        words = [("iOS" if word == "ios" else word.capitalize()) if word.islower() else word for word in words]
    return f"{lead.group(0) if lead else ''}{'-'.join(words)} {noun}{level}"


# A software field's own title ('Senior Full-Stack Engineer', 'Backend Engineer II', 'iOS Developer'): what a generic
# software role with that field after its comma reads as (_comma_field_title)
_FIELD_TITLE = re.compile(rf"(?P<lead>(?:{_LEVEL_WORD}\s+)*)(?P<field>\S.*?)\s+(?P<noun>engineer|developer)"
                          rf"(?P<level>\s+(?:{_LEVEL_NAMES}|[1-5]))?", re.IGNORECASE)


def _plain_role_opening(title: str) -> re.Pattern | None:
    """For a software field's own title, an opening that names it as the generic software role, with the field after
    a comma in any spelling or without it, any level and an article or not ('Senior Software Engineer, Back End',
    'Sr. Software Engineer', 'A software engineer, backend' for 'Senior Backend Engineer'), as same_title turns it into
    the title; None for any other title. The generic role alone counts only before 'with', a full stop or the end, as
    the SUMMARY rule's opening writes it: anything else after it stays as it is ('Software Engineer, Payments with
    ...' names a team; 'Software Engineer (Backend) with ...' would read 'Backend Engineer (Backend)')."""
    match = _FIELD_TITLE.fullmatch(" ".join(title.split()))
    if not match or not _comma_field_words(match.group("field")):
        return None
    role, field = _title_words_pattern(f"Software {match.group('noun')}"), _title_words_pattern(match.group("field"))
    # after the role and its level: the field after a comma when it is the whole part (before 'with', punctuation, a
    # bracket, which stays, or the end), else nothing more before 'with', ', with', a full stop or the end
    after = (rf"{_TITLE_LEVEL_AFTER}(?:\s*,\s*{field}{_TITLE_LEVEL_AFTER}(?=\s+with\b|\s*[,.;:(]|\s*$)"
             rf"|(?=\s*,?\s+with\b|\s*[.;]|\s*$))")
    return re.compile(rf"^(\s*)(?:an?\s+)?(?:{_LEVEL_WORD}\s+)*{role}{after}(?![\w-])", re.IGNORECASE)


def _role_core(title: str) -> str:
    """A title's short, common name: what follows a '|' or a spaced dash goes, and so do brackets, the part after a
    comma and the level ('Staff Data Engineer, Analytics Infrastructure' -> 'Data Engineer'). A bare role noun
    takes its function from after the comma ('Manager, Customer Success' -> 'Customer Success Manager'), and a generic
    software role takes the software field after it (_comma_field_title: 'Senior Software Engineer, Full Stack' ->
    'Full-Stack Engineer'). The title is read as clean_text writes the resume's own titles, so an en or em dash is a
    dash too ('Senior AI Developer – Remote' -> 'AI Developer')."""
    text = re.sub(r"\s*\([^)]*\)", "", _AFTER_ROLE.sub("", (title or "").translate(_PUNCT_MAP)))
    role, _comma, rest = text.partition(",")
    field = _comma_field_title(role, rest)
    if field:
        return _without_level(field)
    role, rest = _without_level(role), _without_level(rest)
    if len(role.split()) == 1 and rest:
        role = f"{rest} {role}"
    return role.strip()


def short_role_headline(resume: Resume) -> None:
    """The headline is the role's short, common name, never the posting's full title (see _role_core). Changes the
    resume in place. A new run's headline is then its most recent job title (same_title), unless it has no job."""
    role = _role_core(resume.headline)
    if role:
        resume.headline = role


# A level written on its own after the role, after a comma, a '|' or a spaced dash or in brackets: a level word goes
# before the role ('Software Engineer, Senior' -> 'Senior Software Engineer'), a level number after it ('Software
# Engineer - II' -> 'Software Engineer II'); never a word of a function ('Manager, Lead Generation')
_LEVEL_AFTER_ROLE = re.compile(rf"(?:\s*[,(|]\s*|\s+-\s+)(?:(?P<word>{_LEVEL_WORD})|(?P<number>{_LEVEL_NAMES}|[1-5]))"
                               r"\s*\)?(?=\s*(?:[,(|]|$)|\s+-\s)", re.IGNORECASE)
# Roles that take their function after 'of' ('Head, Data' -> 'Head of Data', 'Vice President, Engineering')
_OF_ROLES = frozenset({"head", "vp", "svp", "evp", "avp", "vice president", "president", "chief"})


def _title_core(title: str, keep_field: bool = True) -> str:
    """A job title as the line under the name shows it: what follows a '|' or a spaced dash goes, and so do brackets and
    the part after a comma, but the level stays ('Staff Data Engineer, Analytics Infrastructure (Remote)' -> 'Staff Data
    Engineer'; 'Software Engineer, Senior' -> 'Senior Software Engineer'). A bare role noun takes its function from
    after the comma, with its levels ('Senior Manager, Customer Success' -> 'Senior Customer Success Manager', 'Engineer
    II, Platform' -> 'Platform Engineer II', 'Vice President, Engineering' -> 'Vice President of Engineering'), and a
    generic software role takes the software field after it (_comma_field_title: 'Senior Software Engineer, Full Stack
    (Payments Platform)' -> 'Senior Full-Stack Engineer', 'Software Engineer II, Backend' -> 'Backend Engineer II'), or
    with `keep_field` False keeps only itself ('Senior Software Engineer': the plain role, as a run made before prompt
    v53 read it, headline_flag)."""
    text = (title or "").strip()
    found = _LEVEL_AFTER_ROLE.search(text)  # before the parts after the role go: 'Software Engineer - II' keeps its II
    if found:
        before, after = text[:found.start()].strip(), text[found.end():]
        if found.group("word") and not _LEADING_LEVEL.match(before):
            text = f"{found.group('word')} {before}{after}"
        elif found.group("number") and not _ROLE_LEVEL.match(before):
            text = f"{before} {found.group('number')}{after}"
    text = re.sub(r"\s*\([^)]*\)", "", _AFTER_ROLE.sub("", text))
    role, _comma, rest = text.partition(",")
    field = _comma_field_title(role, rest) if keep_field else ""
    if field:
        return field
    role, rest = role.strip(), rest.split(",")[0].strip()  # a function keeps its own words, and only its first part
    bare = _without_level(role)
    if rest and (len(bare.split()) == 1 or bare.lower() in _OF_ROLES):
        lead, trail = _LEADING_LEVEL.match(role), _ROLE_LEVEL.match(rest)  # 'Senior Manager', 'Platform II'
        function = trail.group("role") if trail else rest
        number = _ROLE_LEVEL.match(_LEADING_LEVEL.sub("", role)) or trail  # 'Engineer II, Platform' keeps its II
        lead, number = lead.group(0) if lead else "", f" {number.group('level')}" if number else ""
        role = (f"{lead}{bare} of {function}{number}" if bare.lower() in _OF_ROLES
                else f"{lead}{function} {bare}{number}")
    return role.strip()


# A level after a role in a summary's opening, in every form _ROLE_LEVEL strips ('Software Engineer II', '... 2', '...
# Level 2') and any letter case; a digit never when it starts a figure ('5+ years', '2.5', '3,000', '40%', '2019') or a
# span of time ('3 years')
_TITLE_LEVEL_AFTER = (rf"(?:\s+(?:{_LEVEL_NAMES}"
                      r"|[1-5](?![\d%+]|[.,]\d)(?!\s*(?:\+|years?\b|yrs?\b|months?\b|decades?\b))))?")
# A field written as one word, as two or with a hyphen ('Frontend', 'front end', 'Front-End'): the same title
_JOINED_FIELDS = {"backend": "back end", "frontend": "front end", "fullstack": "full stack", "devops": "dev ops",
                  "mlops": "ml ops", "genai": "gen ai"}


def _title_words_pattern(role: str) -> str:
    """The role's words in any letter case and either spelling, each part of a hyphenated word or a joined field written
    apart, with a hyphen or joined ('Full-Stack' ~ 'full stack' ~ 'fullstack', 'Back End' ~ 'backend')."""
    parts = [piece for word in re.split(r"[\s-]+", role) for piece in _JOINED_FIELDS.get(word.lower(), word).split()]
    return r"[\s-]*".join(either_spelling(part) for part in parts if part)


def _title_opening(title: str) -> re.Pattern:
    """A summary's opening that same_title turns into `title`: its words, in any letter case, either spelling and with
    any hyphens or joins (_title_words_pattern), with or without a level before or after them, after an article or not
    ('A senior AI platform engineer', 'Software Engineer 2' for 'Software Engineer II')."""
    words = _title_words_pattern(_without_level(title))
    return re.compile(rf"^(\s*)(?:an?\s+)?(?:{_LEVEL_WORD}\s+)*{words}{_TITLE_LEVEL_AFTER}(?![\w-])", re.IGNORECASE)


def same_title(resume: Resume) -> None:
    """The line under the name, the summary's first words and the current job's title (current_job: the job marked
    'Present', else the most recent) read the same (the owner's rule, prompt v39): the headline and that job's line
    become its title without what follows it (_title_core), and a summary that opens with that title's words, in any
    letter case, with or without a level and whatever its hyphens, or with the title as the model wrote it, opens with
    the exact title ('Senior AI platform engineer with 9+ years ...' -> 'Senior AI Platform Engineer with 9+ years ...';
    'AI Platform Engineer with ...' -> 'Senior AI Platform Engineer with ...'; 'Senior manager, customer success with
    ...' -> 'Senior Customer Success Manager with ...'; for a software field's title, also the generic role with that
    field after a comma or without it: 'Senior Software Engineer with ...' -> 'Senior Full-Stack Engineer with ...',
    see _opening_as). A summary that opens with anything else is left alone. With no job, the headline stays the role's
    short name (short_role_headline, before). Changes the resume in place."""
    job = current_job(resume)
    written = job.job_title.strip() if job else ""
    title = _title_core(written)
    if not title:
        return
    resume.headline = job.job_title = title
    resume.summary = _opening_as(title, written, resume.summary)


def _opening_as(title: str, written: str, summary: str) -> str:
    """The summary opening with `title`, which _title_core reads in `written` (a job title or a headline as the model
    wrote it), in place of an opening that is `written` itself (_written_opening: 'Senior manager, customer success
    with ...' -> 'Senior Customer Success Manager with ...') or the title's words in any letter case, with or without a
    level and whatever their hyphens (_title_opening: 'Senior AI platform engineer with ...'). When `title` is a
    software field's own title, so is an opening that names it as the generic software role, with the field after a
    comma in any spelling or without it, whatever `written` is (_plain_role_opening: 'Senior Software Engineer, Full
    Stack with ...', 'Senior Software Engineer with ...' -> 'Senior Full-Stack Engineer with ...'; a fix round's draft
    already holds the title), so the headline and the opening always match. Anything else stays as it is."""
    written = written.strip()
    if title != written:  # the summary may open with the title as written: 'Senior manager, customer success'
        summary = _written_opening(written, title, summary)
    plain = _plain_role_opening(title)
    if plain is not None:  # a software field's title: also its generic role, whatever `written` is (a fix round)
        bare = re.sub(r"\s*\([^)]*\)", "", _AFTER_ROLE.sub("", written))
        if bare != written:  # 'Senior Software Engineer, Full Stack' of '..., Full Stack (Payments Platform)'
            summary = _written_opening(bare, title, summary)
        summary = plain.sub(lambda match: match.group(1) + title, summary, count=1)
    return _title_opening(title).sub(lambda match: match.group(1) + title, summary, count=1)


def _written_opening(written: str, title: str, summary: str) -> str:
    """The summary with `title` in place of an opening that is the job title as written, before 'with', punctuation or
    the end ('Senior manager, customer success with ...' -> 'Senior Customer Success Manager with ...')."""
    words = re.findall(r"\w+(?:[-/+#.]\w+)*", written)
    if not words:
        return summary
    whole = r"[\W_]+".join(either_spelling(word) for word in words)
    return re.sub(rf"^(\s*){whole}\)?(?=\s+with\b|\s*[,.;:]|\s*$)", lambda match: match.group(1) + title, summary,
                  count=1, flags=re.IGNORECASE)


# Fields whose usual title says 'Engineer' (the owner's choice, prompt v40): AI, machine learning, data, cloud,
# platform, infrastructure, DevOps, MLOps, site reliability and security work. A 'Developer' of such a field takes
# that noun ('AI Developer' -> 'AI Engineer'); where Developer is itself usual ('Software', 'Web', 'Frontend', 'Full
# Stack', 'iOS', 'Salesforce' or 'Business Developer') the title stays, and so does a 'Programmer', the usual noun at a
# game studio ('AI Programmer', 'Platform Programmer')
_ENGINEER_FIELD = (
    r"(?:artificial[\s-]+intelligence|machine[\s-]+learning|deep[\s-]+learning|computer[\s-]+vision|generative[\s-]+ai"
    r"|gen[\s-]?ai|ai[\s-]?ops|ai|ml[\s-]?ops|ml|llm[\s-]?ops|llms?|nlp|big[\s-]+data|data[\s-]?ops|data|cloud"
    r"|platforms?|infrastructure|infra|dev[\s-]?sec[\s-]?ops|dev[\s-]?ops|site[\s-]+reliability|sre"
    r"|cyber[\s-]?security|security)(?!\w)")
# One field or several, joined by a space, a hyphen, '/', '&' or 'and' ('AI/ML', 'Data and AI', 'AI Platform'). A run of
# fields reads one way only (where a field starts with another, as 'AI Ops' with 'AI', the rest is no field) and each
# joint takes one form, so a text is read in linear time
_ENGINEER_FIELDS = rf"{_ENGINEER_FIELD}(?:(?:\s*[/&]\s*|\s+and\s+|[\s-]+){_ENGINEER_FIELD})*"
_UNUSUAL_NOUN = r"(?P<noun>developer)(?![\w-])"  # one person: 'AI Developers' names no title
_ROLE_TAIL = rf"\s+(?:{_LEVEL_NAMES}|[1-5]|intern|trainee|apprentice)"  # a level after the role ('AI Developer II')
_USUAL_ROLE = re.compile(
    rf"(?P<before>(?:{_LEVEL_WORD}\s+)*{_ENGINEER_FIELDS}\s+){_UNUSUAL_NOUN}(?P<after>{_ROLE_TAIL})?", re.IGNORECASE)
# Words that make 'Developer' part of a longer noun, never a role: 'AI developer tools', 'an AI developer platform',
# 'AI Developer Advocate', 'AI developer experience', 'an AI developer programme' (either spelling: the title steps run
# before the spelling step, so a British draft's 'programme' is what they read). 'and' goes on with another role ('AI
# developer and data engineer')
_DEVELOPER_COMPOUNDS = (
    r"advocates?|advocacy|relations|evangelists?|experience|productivity|tools?|tooling|platforms?|portals?"
    r"|ecosystems?|communit(?:y|ies)|program(?:me)?s?|success|support|marketing|docs|documentation|sdks?|apis?"
    r"|kits?|consoles?|assistants?|agents?|copilots?|enablement|infrastructure|infra|onboarding|velocity"
    r"|efficiency|workflows?|environments?|journeys?|hubs?")
_NOT_COMPOUND = rf"(?!\s+(?:{_DEVELOPER_COMPOUNDS})(?![\w-]))"
# What may follow a role in a job title: nothing, a comma, a bracket, a '|', a middle dot, a spaced dash, a '/', a '&',
# an 'and', a ':', a trailing 'Lead' or a level (_USUAL_JOB_TITLE, _FIELD_ROLE_TITLE)
_ROLE_END = rf"(?=\s*(?:$|[,(|/&:\[·•])|\s+(?:-|and)\s|\s+lead(?![\w-])|{_ROLE_TAIL}(?![\w-]))"
# A job title that is such a role, alone or before what _ROLE_END lets follow it ('AI Developer, Platform', 'AI
# Developer II', 'Senior AI Developer / Tech Lead', 'AI Developer · LLM'); never 'AI Developer Advocate', nor 'AI
# Developer/Engineer', which would read 'AI Engineer/Engineer'
_USUAL_JOB_TITLE = re.compile(
    rf"^(?P<before>\s*(?:{_LEVEL_WORD}\s+)*{_ENGINEER_FIELDS}\s+){_UNUSUAL_NOUN}"
    rf"(?!(?:\s*[/&]\s*|\s+and\s+)engineer(?![\w-])){_ROLE_END}", re.IGNORECASE)
# A summary that opens with such a role, after an article or not ('A senior AI developer with 9+ years ...')
_USUAL_OPENING = re.compile(
    rf"^(?P<before>\s*(?:an?\s+)?(?:{_LEVEL_WORD}\s+)*{_ENGINEER_FIELDS}\s+){_UNUSUAL_NOUN}{_NOT_COMPOUND}",
    re.IGNORECASE)
# A current title that still names such a role with Developer, with a hyphen after it or not ('Senior AI Developer
# Consultant', 'Senior AI Developer-LLM Apps'): the summary's opening keeps the noun too
_KEPT_NOUN = re.compile(rf"^\s*(?:{_LEVEL_WORD}\s+)*{_ENGINEER_FIELDS}\s+developer(?!\w){_NOT_COMPOUND}", re.IGNORECASE)
# The person's own role later in the summary: after a word that makes it theirs and 'a' or 'an' ('as a', 'was a',
# 'previously a', 'promoted to a'), and before punctuation, the end, a level or a word that goes on about the person
# ('as a senior AI developer at Northwind'); not someone else's role or a product named without such a word
# ('Mentored a data developer at Bluefin', 'Built an AI developer with LangGraph'), nor one whose cue word has a subject
# of its own (_OTHER_SUBJECT: 'an intern who is now a data developer'), nor 'an AI developer platform', nor 'as an AI
# developer and data platform lead' ('and' may start another noun). A cue word alone can still bring in another
# person's role or a product ('Hired Priya, currently an ML developer', 'Deployed Copilot as an AI developer'). 'to',
# 'into' and 'from' alone also bring in other people's roles and products ('Handed the project to a data developer'),
# so only 'promoted to' counts
_OWN_ROLE_CUE = (r"(?:as|is|was|been|being|become|becomes|became|becoming|now|currently|recently|previously|formerly"
                 r"|promoted\s+to)")
_USUAL_MENTION = re.compile(
    rf"(?<![\w-])(?P<before>{_OWN_ROLE_CUE}\s+an?\s+(?:{_LEVEL_WORD}\s+)*{_ENGINEER_FIELDS}\s+){_UNUSUAL_NOUN}"
    rf"(?={_TITLE_LEVEL_AFTER}(?:\s*(?:[,.;:!?)]|$)|\s+(?:with|who|at|in|for|since|from|on|across|of|by)\b))",
    re.IGNORECASE)
# A subject of its own right before the cue word, with only 'is', 'has', 'now' or a like word between, so the role
# is someone else's or a product's: 'who' after a comma or after a person named with 'a', 'an' or 'the' ('Trained an
# intern who is now a data developer', 'Coached Lee, who became a lead AI developer'), 'whom', 'whose' and a noun ('a
# team whose lead is now an AI developer'), 'which' or 'that' ('Contoso, which is an AI developer'), or 'one' or 'each'
# that starts a clause ('one of whom became a data developer', 'Hired 4 engineers; one is now a lead AI developer').
# Before 'as' the subject needs 'works', 'acts' or 'serves' ('an agent that works as an AI developer'): '3 of which as
# an AI developer' and 'one of them as a data developer' are the person's years. Words between the subject and the cue
# make it the person's own work ('a career that began as a data developer'), and a 'who' after the first words of the
# summary or of a sentence, or after 'as', is the person ('A builder who was a data developer', 'as a lead who was a
# data developer')
_OTHER_SUBJECT = re.compile(
    r"(?:(?<=\s)(?<![.!?;]\s)(?<!\bas\s)(?:an?|the)\s+(?:[\w-]+\s+){0,2}?[\w-]+\s+who|,\s*who"
    r"|(?<![\w-])(?:whom|whose\s+[\w-]+|which|that)"
    r"|[,;:.!?]\s*(?:one|each)(?:\s+of\s+(?:whom|them|which|these|those))?)"
    r"\s+(?:(?:is|are|was|were|has|have|had|been|now|currently|recently|later|then|since|also|still|soon|just"
    r"|already|eventually|went\s+on\s+to)\s+)*(?:(?P<verb>works?|worked|acts?|acted|serves?|served|functions?"
    r"|functioned|operates?|operated)\s+)?$", re.IGNORECASE)


def _engineer(match: re.Match) -> str:
    """What comes before the noun, then 'Engineer' in the noun's letter case ('developer' -> 'engineer', 'DEVELOPER'
    -> 'ENGINEER')."""
    noun = match.group("noun")
    return match.group("before") + ("ENGINEER" if noun.isupper() else "Engineer" if noun[0].isupper() else "engineer")


def _own_mention(match: re.Match) -> str:
    """'Engineer' for a later mention of the person's own role (_USUAL_MENTION, _engineer), unless its cue word has a
    subject of its own (_OTHER_SUBJECT). It reads at most 120 characters back, so a summary is read in linear time; the
    summary's start reads as a sentence's ('A builder who was a data developer')."""
    start = max(0, match.start() - 120)
    found = _OTHER_SUBJECT.search(("" if start else ". ") + match.string[start:match.start()])
    other = found is not None and (found.group("verb") or match.group("before").split(None, 1)[0].lower() != "as")
    return match.group(0) if other else _engineer(match)


def usual_title(role: str) -> str:
    """The title with the usual noun of its field: 'Senior AI Developer' -> 'Senior AI Engineer', 'Lead AI/ML
    Developer' -> 'Lead AI/ML Engineer', 'AI Developer II' -> 'AI Engineer II', when every word before the noun is a
    level or a field whose usual title says Engineer (_ENGINEER_FIELD). Any other title comes back as it is: 'Software
    Developer', 'Full Stack Developer', 'iOS Developer', 'Business Developer', 'AI Software Developer', 'AI Developer
    Advocate', 'AI Developers', and a game studio's 'AI Programmer'."""
    match = _USUAL_ROLE.fullmatch(role.strip())
    return _engineer(match) + (match.group("after") or "") if match else role


def _usual_nouns(resume: Resume) -> None:
    """A role of a field whose usual title says Engineer takes that noun (usual_title) in the job titles and the
    summary: a job title that is such a role ('Senior AI Developer' -> 'Senior AI Engineer', 'AI Developer, Platform' ->
    'AI Engineer, Platform'), a current title that is one as same_title shows it ('Senior Developer, AI' -> 'Senior AI
    Engineer', 'Lead, AI Developer' -> 'AI Engineer Lead'), the summary's first words unless the current title keeps
    the noun ('A senior AI developer with ...' -> 'A senior AI engineer with ...', which same_title then makes the exact
    title) and the person's own role named later in the summary ('as a senior AI developer at Northwind' -> 'as a
    senior AI engineer at Northwind'). A phrase that names no role stays ('AI developer tools', 'an AI developer
    platform', 'AI Developer Advocate'), and so do someone else's role ('Mentored a data developer', 'an intern who is
    now a data developer'; one that only a cue word brings in still changes: _OWN_ROLE_CUE), the bullets and the
    skills. Changes the resume in place."""
    for exp in resume.experience:
        exp.job_title = _USUAL_JOB_TITLE.sub(_engineer, exp.job_title, count=1)
    job = current_job(resume)
    if job is not None:  # the current title as same_title will show it: 'Senior Developer, AI' -> 'Senior AI Developer'
        written = job.job_title.strip()
        core = _title_core(written)
        # the job-title rule on that title, as the rewrite pass's draft reads it, so both drafts agree: 'Lead, AI
        # Developer' -> 'AI Engineer Lead' (usual_title takes no trailing 'Lead', nor a part after '/', ':' or '·')
        usual = _USUAL_JOB_TITLE.sub(_engineer, core, count=1)
        if usual != core:  # 'Senior AI Engineer' now, and so is a summary that opens with the title as written
            resume.summary = _written_opening(written, usual, resume.summary)
            job.job_title = usual
    # the opening keeps the noun while the current title does ('Senior AI Developer Consultant'): the headline, the
    # summary's first words and that title read the same (same_title)
    if job is None or not _KEPT_NOUN.match(_title_core(job.job_title)):
        resume.summary = _USUAL_OPENING.sub(_engineer, resume.summary, count=1)
    resume.summary = _USUAL_MENTION.sub(_own_mention, resume.summary)


# The fields of a title named for AI, which became common only in AI_TITLE_YEAR, and those of machine learning, which
# that work had before it: each written as one lower-case word without spaces or hyphens ('Gen AI' is 'genai')
_AI_TITLE_FIELDS = frozenset({"ai", "artificialintelligence", "generativeai", "genai", "llm", "llms"})
_ML_FIELDS = frozenset({"ml", "machinelearning", "deeplearning", "computervision", "nlp", "mlops"})
# A job title whose role is a run of fields (_ENGINEER_FIELDS) and 'Engineer' or 'Developer', with levels before it and
# what _USUAL_JOB_TITLE lets follow it (_ROLE_END): 'Senior AI Engineer II', 'AI Engineer, Platform', 'AI Engineer
# (Remote)', 'AI Engineer / Tech Lead', 'AI Engineer: LLM Apps', 'AI Engineer | Python', 'AI Engineer - Search', 'AI
# Engineer Lead'; never 'AI Engineering Manager', 'AI Developer Advocate', 'Applied AI Engineer', 'Engineer, AI' or 'AI
# Engineers'
_FIELD_ROLE_TITLE = re.compile(
    rf"(?P<levels>\s*(?:{_LEVEL_WORD}\s+)*)(?P<fields>{_ENGINEER_FIELDS})\s+(?P<noun>engineer|developer){_ROLE_END}",
    re.IGNORECASE)
_ONE_FIELD = re.compile(rf"(?<!\w){_ENGINEER_FIELD}", re.IGNORECASE)  # each field of such a run, as the run reads it


def _join_rank(join: str) -> int:
    """How loosely a join ties two fields of a title: a space 2, 'and' or '&' 1, '/' or a hyphen 0 ('AI/ML' holds
    together in 'Platform and AI/ML')."""
    return 0 if re.search(r"[/-]", join) else 1 if re.search(r"&|and", join, re.IGNORECASE) else 2


def _in_case_of(words: str, text: str) -> str:
    """The words in all capitals or all lower case when the text is ('MACHINE LEARNING' for 'ENGINEER'), else as
    written."""
    return words.upper() if text.isupper() else words.lower() if text.islower() else words


def earlier_title(title: str) -> str:
    """The title that work had before titles named for AI became common (AI_TITLE_YEAR), for a title whose role is a run
    of fields and 'Engineer' or 'Developer' (_FIELD_ROLE_TITLE). The fields of AI go (AI, Artificial Intelligence,
    Generative AI, GenAI, LLM, LLMs; _AI_TITLE_FIELDS), in any letter case, and 'LLMOps' becomes 'MLOps', or goes
    where 'MLOps' is written too ('MLOps/LLMOps Engineer' -> 'MLOps Engineer', never 'MLOps/MLOps Engineer'); then:
    - when no field is left but those of machine learning (ML, Machine Learning, Deep Learning, Computer Vision, NLP,
      MLOps), they stay as written ('NLP/AI Engineer' -> 'NLP Engineer'), but 'ML' alone is written 'Machine Learning'
      ('AI/ML Engineer' -> 'Machine Learning Engineer'); when none is left at all, 'Machine Learning' comes in ('AI
      Engineer' -> 'Machine Learning Engineer');
    - when another field is left, 'ML' takes the place of the first field that went, unless one of machine learning is
      left too ('AI Platform Engineer' -> 'ML Platform Engineer', 'Data and AI Engineer' -> 'Data and ML Engineer',
      'AI/ML Platform Engineer' -> 'ML Platform Engineer').
    A join left at either end goes ('AI & ML' -> 'Machine Learning'); between two fields that stay, the looser join
    stays (_join_rank: 'ML/AI Platform' -> 'ML Platform', 'Platform and AI/ML' -> 'Platform and ML'). The levels, what
    follows the role and the noun's letter case stay, 'Developer' becomes 'Engineer' (_USUAL_JOB_TITLE: 'AI Developer'
    -> 'Machine Learning Engineer'), and the words put in follow the role's letter case ('ai engineer' -> 'machine
    learning engineer', 'AI ENGINEER' -> 'MACHINE LEARNING ENGINEER'). Any other title comes back as it is: one with no
    field of AI ('Machine Learning Engineer', 'AIOps Engineer') and one whose role is not such a run ('Voice AI
    Engineer', 'Applied AI Engineer', 'AI Engineering Manager', 'AI Developer Advocate', 'AI Programmer')."""
    match = _FIELD_ROLE_TITLE.match(title)
    if not match:
        return title
    fields = match.group("fields")
    found = list(_ONE_FIELD.finditer(fields))
    keys = [re.sub(r"[\s-]+", "", part.group(0).lower()) for part in found]
    if not any(key in _AI_TITLE_FIELDS or key == "llmops" for key in keys):
        return title
    # the fields that go: 'LLMOps' too where 'MLOps' is written ('MLOps/LLMOps' -> 'MLOps'), looked up once per title,
    # so a title of many fields is read in linear time
    gone = (_AI_TITLE_FIELDS | {"llmops"}) if "mlops" in keys else _AI_TITLE_FIELDS
    items: list[list] = []  # [the field as it stays, or None where fields go; the join before it; its key]
    for index, (part, key) in enumerate(zip(found, keys)):
        join = fields[found[index - 1].end():part.start()] if index else ""
        if key not in gone:
            word = part.group(0)
            if key == "llmops":  # 'LLMOps' -> 'MLOps', 'llm ops' -> 'ml ops'
                word, key = _in_case_of("ML", word[:3]) + word[3:], "mlops"
            items.append([word, join, key])
        elif not items or items[-1][0] is not None:  # the next fields of AI go with the first, and the joins between
            items.append([None, join, key])
    kept = [item for item in items if item[0] is not None]
    case = f"{match.group('levels')}{' '.join(item[0] for item in kept)} {match.group('noun')}"  # the role's own words
    other = any(item[2] not in _ML_FIELDS for item in kept)
    if other and not any(item[2] in _ML_FIELDS for item in kept):  # 'ML' in the place of the first field that went
        first = next(item for item in items if item[0] is None)
        first[0], first[2] = _in_case_of("ML", case), "ml"
    text = ""
    for position, (word, join, _key) in enumerate(items):
        if word is None:
            continue
        if position and items[position - 1][0] is None:  # after fields that went: one join, or none at the start
            join = max(items[position - 1][1], join, key=_join_rank) if position > 1 else ""
        text += (join if text else "") + word
    if not other and (not kept or [item[2] for item in kept] == ["ml"]):
        text = _in_case_of("Machine Learning", case)
    new = title[:match.start("fields")] + text + title[match.end("fields"):]
    return _USUAL_JOB_TITLE.sub(_engineer, new, count=1)


def dated_title(title: str, end: str) -> str:
    """The title a job that ended on `end` had: for one that ended before titles named for AI became common
    (AI_TITLE_YEAR), earlier_title ('Senior AI Engineer' ending in 'Dec 2022' -> 'Senior Machine Learning Engineer');
    else the title as it is (a job that ended in 2023 or later, one held now, one whose end cannot be read)."""
    year = end_year(end)
    return earlier_title(title) if year is not None and year < AI_TITLE_YEAR else title


# The forms of a field that the person's notes may write apart or with dots, as one word each, read before
# languages.title_words (which reads 'GenAI' as 'ai'): 'GenAI', 'Gen AI' and 'Generative AI' are 'generativeai',
# 'LLM Ops' is 'llmops' and 'A.I.' is 'ai'; never across a line ('an LLM' above '- Ops on call' is no 'LLMOps')
_NOTES_FIELD_FORMS = re.compile(
    r"(?<!\w)(?:(gen(?:erative)?(?:[^\S\n]|-)*ai)|(llm(?:[^\S\n]|-)*ops)|a\.[^\S\n]?i\.?)(?!\w)", re.IGNORECASE)
# Where a sentence, a clause, a bracket, an item or a line of the notes ends: a role never runs across it ('Search
# ranking (AI). Engineer on call' and a line 'Ranking on Azure AI' above 'Engineer on call' name no 'AI Engineer'), and
# a field before it is no part of the role after it ('Moved the jobs to the cloud.\nAI engineer on Search' names 'AI
# Engineer'). A full stop with a letter or a digit right after it is part of a word, never an end ('Contoso.ai',
# 'Node.js'). Read after _NOTES_FIELD_FORMS, so the dots of 'A.I.' are gone by then
_NOTES_BREAK = re.compile(r"(?:\.(?!\w)|[!?;:()\[\]|•·—–\n])+")
# The noun as the first word of a longer noun, which names no role ('AI developer tools', 'an AI engineer copilot', 'AI
# Developer Advocate', 'AI-developer tooling': _DEVELOPER_COMPOUNDS, as the summary's rules read it)
_NOTES_COMPOUND = re.compile(rf"(?<!\w)(?:engineer|developer)(?=\s+(?:{_DEVELOPER_COMPOUNDS})(?![\w-]))",
                             re.IGNORECASE)
# A field as the notes' words read it: one word, or two or three written apart ('data', 'deep learning', 'dev sec ops');
# never a word that is only part of one ('Learning', 'Vision' or 'Ops' alone)
_NOTES_FIELD = re.compile(rf"{_ENGINEER_FIELD}|generativeai", re.IGNORECASE)


def _notes_name_role(notes: str, title: str) -> bool:
    """Whether the person's notes name the title's role (_FIELD_ROLE_TITLE: its fields and its noun, without levels or
    what follows), in any letter case and either spelling, with either noun: 'Joined as an AI developer on Search' names
    the role of 'Senior AI Engineer'; 'Built an LLM prototype' names none. The fields may come in any order and with any
    join ('ML/AI' or 'AI and ML' for 'AI/ML', 'Data & AI' for 'Data and AI'), each written in any of its forms
    (_NOTES_FIELD_FORMS: 'GenAI' for 'Generative AI', 'LLM Ops' for 'LLMOps'), with no other field right before them:
    an 'ML/AI engineer' or a 'Data and AI engineer', like an 'AI/ML engineer', names no 'AI Engineer', while a 'Voice AI
    engineer' names it (a specialty, no field). A 'GenAI engineer' was an AI engineer too, but an 'AI engineer' names no
    'Generative AI Engineer'. The notes are read one sentence, clause, bracket, item or line at a time (_NOTES_BREAK;
    notes are one project per line): a role never runs across where one ends, nor out of a word ('Contoso.ai
    engineer'), and a field before that end is no part of the role after it ('Moved the jobs to the cloud.' above 'AI
    engineer on Search' names 'AI Engineer'). The noun that starts a longer noun names no role (_NOTES_COMPOUND). So
    'Built AI and developer tools', 'Built AI developer tools', 'Search ranking (AI). Engineer on call' and a line
    'Ranking on Azure AI' above 'Engineer on call for the API' name no role."""
    match = _FIELD_ROLE_TITLE.match(title)
    if not match or not notes:
        return False

    def forms(text: str) -> str:  # each field in one form ('GenAI' and 'Generative AI' are 'generativeai')
        return _NOTES_FIELD_FORMS.sub(
            lambda found: "generativeai" if found.group(1) else "llmops" if found.group(2) else "ai",
            spelling.us_text(text))

    def words(text: str) -> list[str]:  # one field as one word ('Machine Learning' is 'ml'), either noun 'engineer'
        return ["engineer" if word == "developer" else word for word in languages.title_words(text)]

    def ends_on_field(said: list[str], end: int) -> bool:  # whether the words before `end` end on a field
        return any(_NOTES_FIELD.fullmatch(" ".join(said[end - size:end])) for size in (1, 2, 3) if end >= size)

    fields = sorted(word for word in words(forms(match.group("fields"))) if word != "and")
    wanted = set(fields)
    for part in _NOTES_BREAK.split(forms(notes)):  # a sentence, a clause, a bracket, an item or a line at a time
        named = ["ai" if word == "generativeai" and word not in wanted else word
                 for word in words(_NOTES_COMPOUND.sub(" ", part))]
        # an 'and' between two of the role's fields joins them ('Data and AI'); any other ends them ('AI and developer')
        said = [word for index, word in enumerate(named) if word != "and" or not 0 < index < len(named) - 1
                or not {named[index - 1], named[index + 1]} <= wanted]
        run = 0  # how many of the role's fields come right before this word: the last len(fields) of them are compared
        for index, word in enumerate(said):
            start = index - len(fields)
            # the role's fields, and no other field right before them, also joined by an 'and': 'ML/AI', 'Data and
            # AI' and 'Deep Learning AI' name another role
            if (word == "engineer" and fields and run >= len(fields) and sorted(said[start:index]) == fields
                    and not ends_on_field(said, start - 1 if start > 0 and said[start - 1] == "and" else start)):
                return True
            run = run + 1 if word in wanted else 0
    return False


def era_title_fixes(resume: Resume) -> list[str]:
    """Each job but the current one (current_job: under the name, its title is the post's) has the title of its time
    (dated_title), also one listed above the current job: a job that ended before titles named for AI became common is
    never titled for AI ('AI Engineer' -> 'Machine Learning Engineer', 'AI Platform Engineer' -> 'ML Platform
    Engineer'). A title stays when that employer's project notes, as the model reads them (clean_notes), name its role
    (_notes_name_role: 'Joined as an AI Engineer on Search' keeps 'Senior AI Engineer'); notes that only name AI work
    ('Built an LLM prototype') keep nothing. A renamed title that would read as the job before it, after a stay of 2+
    years, keeps the step up its AI title showed (_step_above: 'Machine Learning Engineer II' after 'Machine Learning
    Engineer'), unless a job after it, or the current job as the line under the name shows it, has a lower level, of
    any role (a current 'AI Engineer' after a 'Machine Learning Engineer II'); then the rewrite pass asks for growth,
    as for any same title. Changes the resume in place and returns a note per change, in the form of
    fix_title_regressions' (TITLE_NOTE), so first_draft_notes keeps it while the title stays and the rewrite pass wrote
    no other one for that job."""
    current, exps = current_job(resume), resume.experience
    companies = [resume.profile.companies[exp.company_index] for exp in exps]
    dated = [exp.job_title if exp is current else dated_title(exp.job_title, company.end)
             for exp, company in zip(exps, companies)]
    dated = [exp.job_title if new != exp.job_title and _notes_name_role(clean_notes(company.projects), exp.job_title)
             else new for exp, company, new in zip(exps, companies, dated)]  # the notes only for a title that changes
    stepped = list(dated)
    for index in reversed(range(len(exps) - 1)):  # the oldest first, so a step can build on the one before it
        months = stay_months(companies[index])
        if dated[index] != exps[index].job_title and months is not None and months >= 24:  # a stay to show growth
            stepped[index] = _step_above(dated[index], stepped[index + 1], exps[index].job_title,
                                         exps[index + 1].job_title)
    # then the newest first: a step stays only when no job after it has a lower level, of any role, and neither has
    # the current job as the line under the name shows it (_title_core: 'AI Engineer' for 'AI Engineer (Team Lead)');
    # else the next level pass (fix_title_regressions) would take it back ('Machine Learning Engineer II' under a
    # current 'Machine Learning Engineer'), or the later title would read as a step down ('AI Engineer' after
    # 'Machine Learning Engineer II')
    shown = [_title_core(current.job_title)] if current is not None else []
    for index in range(len(stepped)):
        if stepped[index] == dated[index]:
            continue
        later = [title for exp, title in zip(exps[:index], stepped) if exp is not current] + shown
        level = title_level(stepped[index])[1]
        if any(title_level(title)[1] < level for title in later):
            stepped[index] = dated[index]
    notes = []
    for exp, company, new, step in zip(exps, companies, dated, stepped):
        if new != exp.job_title:
            notes.append(f"{company.name}: {TITLE_NOTE} '{exp.job_title}' to '{new}': titles named for AI became "
                         f"common only in {AI_TITLE_YEAR}, after this job ended.")
        if step != new:
            notes.append(f"{company.name}: {TITLE_NOTE} '{new}' to '{step}' so the career path still shows growth.")
        exp.job_title = step
    return notes


_FIELD_ENGINEER = re.compile(rf"{_ENGINEER_FIELDS}\s+engineer", re.IGNORECASE)  # 'Machine Learning Engineer'


def _step_above(new: str, older: str, was: str, older_was: str) -> str:
    """A renamed title one level number above the job before it, when the rename made two titles the model wrote
    apart one role at the same level or lower ('AI Engineer' after 'Machine Learning Engineer' -> 'Machine Learning
    Engineer II'; after 'Machine Learning Engineer II' -> 'Machine Learning Engineer III'): the step up the AI title
    showed, which a stay of 2+ years should (title_growth_problems). Else the title as it is, also for a level word, a
    part after the role or a job before it at Senior or higher."""
    (base, level), (older_base, older_level) = title_level(new), title_level(older)
    if base != older_base or level > older_level or older_level not in (1, 2) or was.lower() == older_was.lower():
        return new
    role = _ROLE_LEVEL.match(new.strip())
    role = role.group("role") if role else new.strip()
    if not _FIELD_ENGINEER.fullmatch(role):
        return new
    return f"{role} {'II' if older_level == 1 else 'III'}"


# A broad field is part of a common title, never a specialty: 'AI Platform Engineer', 'Data Platform Engineer' and
# 'Cloud Security Engineer' are used as they are; 'Voice' in 'Voice AI Engineer' is a specialty. 'Big' and 'Cyber' are
# the first words of the fields 'Big Data' and 'Cyber Security', never a specialty
_BROAD_FIELDS = frozenset({
    "ai", "ml", "machine", "learning", "data", "cloud", "platform", "platforms", "infrastructure", "infra", "backend",
    "back-end", "frontend", "front-end", "full-stack", "fullstack", "full", "stack", "software", "mobile", "ios",
    "android", "web", "security", "devops", "mlops", "dataops", "devsecops", "site", "reliability", "sre", "systems",
    "embedded", "network", "big", "cyber",
})


_ROLE_NOUNS = frozenset({"engineer", "developer", "programmer"})
# Words of a title whose usual noun is Developer: a model's 'Engineer' never takes its place there ('AI Software
# Developer', 'Full Stack AI Developer', 'Salesforce Data Cloud Developer', 'Data Warehouse Developer')
_DEVELOPER_USUAL = re.compile(
    r"(?<![\w-])(?:salesforce|servicenow|power\s+(?:platform|apps|bi)|dynamics|sharepoint|shopify|sap|pega|appian"
    r"|mendix|outsystems|uipath|rpa|sql|bi|etl|database|warehouse|game|gameplay|unity|unreal|software|web"
    r"|front[\s-]?end|back[\s-]?end|full[\s-]?stack|mobile|ios|android|embedded)(?![\w-])", re.IGNORECASE)
# A title that ends on its Developer, and what comes before it ('Applied AI ' + 'Developer')
_LAST_NOUN = re.compile(rf"(?P<before>.+\s){_UNUSUAL_NOUN}", re.IGNORECASE)
# A draft's words that end on that noun, however they are joined ('Applied AI-' + 'Developer')
_ENDS_ON_NOUN = re.compile(rf"(?P<before>.*){_UNUSUAL_NOUN}", re.IGNORECASE | re.DOTALL)
# A field whose usual title says Engineer, anywhere in a text ('AI' in 'Applied AI')
_ANY_ENGINEER_FIELD = re.compile(rf"(?<![\w-]){_ENGINEER_FIELD}", re.IGNORECASE)


# A joined field written apart or with a hyphen ('Front End', 'back-end', 'Dev Ops'): one word, as same_title reads it
_APART_FIELDS = re.compile(
    r"(?<![\w-])(?:" + "|".join(r"[\s-]+".join(apart.split()) for apart in _JOINED_FIELDS.values()) + r")(?![\w-])",
    re.IGNORECASE)


def _role_words(title: str) -> list[str]:
    """A title's words, each part of 'AI/ML' one of its own, without 'and' or '&', and a joined field written apart as
    one word: 'Data and AI/ML Engineer' -> ['Data', 'AI', 'ML', 'Engineer'], 'Front End Developer' -> ['FrontEnd',
    'Developer']."""
    title = _APART_FIELDS.sub(lambda match: re.sub(r"[\s-]+", "", match.group(0)), title)
    return [word for word in re.split(r"[\s/]+", title) if word and word.lower() not in ("and", "&")]


# A role noun as a word of its own, as _role_words splits a title ('AI/ML Engineer'), never one that only starts a
# longer noun ('AI Developer Advocate', 'Developer Relations Manager'), read as _NOT_COMPOUND reads the summary: an
# 'and', '&' or '/' after the noun goes on with another role ('AI Developer and Evangelist')
_ROLE_NOUN = re.compile(rf"(?<![^\s/])(?:engineer|developer|programmer)(?![^\s/]){_NOT_COMPOUND}", re.IGNORECASE)


def _role_noun(title: str) -> str:
    """A title's last role noun, in lower case: 'developer' for 'AI Developer Intern', 'engineer' for 'AI/ML
    Engineer', '' for 'Business Analyst', and for 'AI Developer Advocate' or 'Developer Relations Manager', whose
    'Developer' only starts a longer noun (_DEVELOPER_COMPOUNDS)."""
    nouns = _ROLE_NOUN.findall(title)
    return nouns[-1].lower() if nouns else ""


def _extra_words(special: str, common: str) -> list[str]:
    """The words of the special title that the common title lacks, in either spelling: ['Voice'] for 'Voice AI
    Engineer' -> 'AI Engineer'. The role's noun is never one when the common title has a role noun of its own ('AI
    Developer' -> 'AI Engineer': none): a noun is no specialty."""
    kept = {spelling.us_word(word) for word in _role_words(common)}
    if kept & _ROLE_NOUNS:
        kept |= _ROLE_NOUNS
    return [word for word in _role_words(special) if spelling.us_word(word) not in kept]


# A title's parts: what a '|', a bracket, a middle dot, a bullet or a spaced dash sets apart ('Cloud Developer
# (Salesforce Commerce Cloud) | Remote': 'Cloud Developer', 'Salesforce Commerce Cloud' and 'Remote'); a comma or a '/'
# never ends a part ('Salesforce, Commerce Cloud' is one)
_TITLE_PARTS = re.compile(r"[()\[\]|·•]|\s[-–—]\s")


def _developer_products(text: str) -> set[str]:
    """The products and fields where Developer is the usual noun (_DEVELOPER_USUAL) that a text names, never a broad
    field: {'powerplatform'} for 'Power Platform Developer', none for 'Front End Developer' or 'Software Developer'."""
    return {re.sub(r"[\s-]+", "", found.group(0)).lower() for found in _DEVELOPER_USUAL.finditer(text)} - _BROAD_FIELDS


def _developer_kept(posting: str, special: str, general: str) -> bool:
    """Whether the model's common title keeps Developer: it names a product or field where Developer is the usual noun
    (_developer_products: 'Salesforce Developer' for 'Platform Developer (Salesforce)', 'Salesforce Platform Developer'
    for 'Platform Developer II', 'ETL Developer' for 'Data Developer'), or its other words are in a part of the
    posting's title that names one ('Commerce Cloud Developer' for 'Cloud Developer (Salesforce Commerce Cloud)', 'ITSM
    Developer' for 'Platform Developer - ServiceNow ITSM'). A broad field the model adds never counts ('Software
    Developer' for 'Senior AI Developer'), nor does another word, also when the posting's title names it in a part of
    its own ('Python Developer' for 'Senior AI Developer', 'Senior AI Developer (Python)' or 'Senior AI Developer |
    Python | SQL', and 'AI Application Developer' for 'Senior AI Developer': 'AI Engineer')."""
    if not re.search(r"(?:developer|programmer)$", general, re.IGNORECASE) or usual_title(general) != general:
        return False
    added = {spelling.us_word(word) for word in re.findall(r"\w+", " ".join(_extra_words(general, special)))}
    added -= _BROAD_FIELDS
    if not added:
        return False
    # the words of each part of the posting's title that names such a product ('Salesforce Commerce Cloud'), never a
    # skill in a part of its own ('Python' in 'Senior AI Developer (Python)')
    beside = {spelling.us_word(word) for part in _TITLE_PARTS.split(posting) if _developer_products(part)
              for word in re.findall(r"\w+", part)}
    return added <= beside or bool(_developer_products(general))


def common_title(analysis: JDAnalysis | None) -> tuple[str, str]:
    """(the posting's special title, the most similar common title): ('Voice AI Engineer', 'AI Engineer'), and ('AI
    Developer', 'AI Engineer') for a title whose noun is not the usual one of its field (usual_title); ('', '') when the
    posting's title is a common one already ('Senior Data Engineer' -> 'Data Engineer'), also when only broad fields or
    the noun set it apart from the model's ('AI Platform Engineer' stays, whatever the model offers instead). The
    model's common title (`general_role`) counts only when a niche specialty's words set the posting's apart ('Voice');
    otherwise the posting's own field wins, with the usual noun ('AI Platform Developer' -> 'AI Platform Engineer', also
    when the model says 'AI Developer'), unless the model keeps Developer for a product where it is the usual noun
    (_developer_kept: 'Platform Developer (Salesforce)' with 'Salesforce Developer' stays; 'Senior AI Developer
    (Python)' with 'Python Developer' does not). When only the noun or broad fields set the model's
    Engineer title apart, Engineer goes on the posting's own words if they name a field whose usual title says Engineer
    and Developer is not their usual noun ('Applied AI Developer' with 'Applied AI Engineer' -> 'Applied AI Engineer';
    'AI Software Developer' stays). An empty `general_role` (an older run's), or one longer than four words, counts as
    the posting's title, whatever that title's own length ('Machine Learning / AI Developer' -> 'Machine Learning / AI
    Engineer')."""
    if analysis is None:
        return "", ""
    special = _role_core(analysis.target_role)
    general = _role_core(analysis.general_role)
    if not general or len(general.split()) > 4:  # an older run's, or an answer too long to be a title
        general = special
    if not special:
        return "", ""
    niche = (spelling.us_text(special) != spelling.us_text(general)
             and not all(spelling.us_word(word) in _BROAD_FIELDS for word in _extra_words(special, general)))
    if not niche and _developer_kept(analysis.target_role, special, general):
        return "", ""
    common = usual_title(general if niche else special)
    # the model's 'Engineer' on the posting's own words, when the posting names a field whose usual title says Engineer
    # ('Applied AI Developer' with 'Applied AI Engineer'), in the posting's letter case
    last = _LAST_NOUN.fullmatch(special) if general.split()[-1].lower() == "engineer" else None
    if (not niche and common == special and last and not _DEVELOPER_USUAL.search(special)
            and _ANY_ENGINEER_FIELD.search(last.group("before"))):
        common = _engineer(last)
    return ("", "") if spelling.us_text(common) == spelling.us_text(special) else (special, common)


def specialty(analysis: JDAnalysis | None) -> str:
    """What makes the posting's title a special one, when the common title is the special one without it, with the
    usual noun (usual_title): 'Voice' for 'Voice AI Engineer' -> 'AI Engineer', and for 'Voice AI Developer' -> 'AI
    Engineer'. '' otherwise ('AI Developer' -> 'AI Engineer' has none)."""
    special, common = common_title(analysis)
    words, kept = special.split(), common.split()
    tail = " ".join(words[-len(kept):]) if kept else ""
    if len(words) > len(kept) and spelling.us_text(usual_title(tail)) == spelling.us_text(common):
        return " ".join(words[: -len(kept)])
    return ""


def _article_for(word: str) -> str:
    """'an' before 'AI Engineer', 'ML Engineer' or 'Engineering Manager'; 'a' before 'UX Designer' or 'User
    Researcher'."""
    if len(word) > 1 and word.isupper():  # an acronym is read letter by letter
        return "an" if word[0] in "AEFHILMNORSX" else "a"
    lower = word.lower()
    if lower.startswith(("uni", "use", "usu", "uti", "eu", "one", "ure")):
        return "a"
    return "an" if lower[:1] in "aeiou" else "a"


def general_role_fixes(resume: Resume, analysis: JDAnalysis | None) -> None:
    """A special posting title is never copied: the headline is the most similar common title, and the summary and
    the job titles say it instead ('Voice AI Engineer' -> 'AI Engineer', 'a Senior Voice AI Engineer' -> 'a Senior AI
    Engineer'), and so does a current title that names the specialty in another form (_common_current_title). When
    only the noun sets the common title apart, only the draft's noun changes, in the draft's letter case whatever the
    posting's ('Senior Applied AI Developer' -> 'Senior Applied AI Engineer' for a 'SENIOR APPLIED AI DEVELOPER'
    post). The specialty belongs in the bullets. A role of a field whose usual title says Engineer takes that noun in
    the job titles and the summary (_usual_nouns: 'Senior AI Developer' -> 'Senior AI Engineer'), never in a phrase
    that names no role ('AI developer tools'), and only for a post whose own noun became Engineer or whose own title is
    such a role, also with a part after it ('Senior AI Developer: LLM Apps'), whatever common title the model gives
    unless it keeps Developer for a product (_developer_kept: 'Platform Developer: Salesforce' with 'Salesforce
    Developer'): a 'Voice AI Engineer' post, or an 'AI Developer Advocate' one whose noun is Advocate (_role_noun),
    leaves an older 'Data Developer' as it is, as an 'AI Engineer' post does. Changes the resume in place."""
    special, common = common_title(analysis)
    if not special:
        _keep_posting_headline(resume, analysis)
        return
    resume.headline = common
    if spelling.us_text(usual_title(special)) != spelling.us_text(common):  # a specialty to take out, not only a noun
        words = r"[\s-]+".join(either_spelling(word) for word in special.split())
        # 'Voice AI developer tools' names no role
        compound = _NOT_COMPOUND if special.split()[-1].lower() in ("developer", "programmer") else ""
        pattern = re.compile(rf"(?<![\w-])(?:(?P<article>an?)\s+)?{words}(?![\w-]){compound}", re.IGNORECASE)
        # only the noun sets the common title apart ('Applied AI Developer' -> 'Applied AI Engineer', common_title):
        # the draft's words keep their own letter case, never the posting's ('SENIOR APPLIED AI DEVELOPER')
        noun = _LAST_NOUN.fullmatch(special)
        noun_only = bool(noun) and spelling.us_text(_engineer(noun)) == spelling.us_text(common)

        def swap(match: re.Match) -> str:
            own = _ENDS_ON_NOUN.fullmatch(match.group(0)) if noun_only else None
            if own:  # 'Senior Applied AI Developer' -> 'Senior Applied AI Engineer' for any posting's letter case
                return _engineer(own)
            article = match.group("article")
            if not article:
                return common
            new = _article_for(common.split()[0])
            return (new[0].upper() + new[1:] if article[0].isupper() else new) + " " + common

        resume.summary = pattern.sub(swap, resume.summary)
        for exp in resume.experience:
            exp.job_title = pattern.sub(swap, exp.job_title)
    # the post's own role as a job title reads it, also before a part its short title keeps ('AI Developer: LLM Apps',
    # 'AI Developer / Tech Lead', 'AI Developer Lead'), unless the model's common title keeps Developer for a product
    # (_developer_kept: 'Platform Developer: Salesforce' with 'Salesforce Developer')
    own = _USUAL_JOB_TITLE.match(special)
    if ((_role_noun(special) in ("developer", "programmer") and _role_noun(common) == "engineer")
            or (own and not _developer_kept(analysis.target_role, own.group(0), _role_core(analysis.general_role)))):
        _usual_nouns(resume)  # 'AI Developer Intern' -> 'AI Engineer Intern' too; never for a 'Voice AI Engineer' post
    _common_current_title(resume, analysis, common)


def _specialty_pattern(words: str) -> re.Pattern:
    """The specialty's words as a whole phrase, in either spelling and any letter case ('Voice')."""
    return re.compile(r"(?<![\w-])" + r"[\s-]+".join(either_spelling(word) for word in words.split()) + r"(?![\w-])",
                      re.IGNORECASE)


def _common_current_title(resume: Resume, analysis: JDAnalysis | None, common: str) -> None:
    """A current title (current_job) that still names the specialty in a form the exact special title misses ('Senior
    Voice and Conversational AI Engineer') becomes its levels and the common title ('Senior AI Engineer', 'AI Engineer
    II'), as the rewrite pass would make it: the headline and the summary's first words copy it (same_title), also when
    that pass is skipped. A summary that opens with the old title opens with the new one. Runs before
    fix_title_regressions, which then compares the title as it stays."""
    words, job = specialty(analysis), current_job(resume)
    if job is None or not words or not _specialty_pattern(words).search(job.job_title):
        return
    old = _title_core(job.job_title)
    lead, trail = _LEADING_LEVEL.match(old), _ROLE_LEVEL.match(_LEADING_LEVEL.sub("", old))
    new = f"{lead.group(0) if lead else ''}{common}{' ' + trail.group('level') if trail else ''}"
    if old:
        resume.summary = _title_opening(old).sub(lambda match: match.group(1) + new, resume.summary, count=1)
    job.job_title = new


def _keep_posting_headline(resume: Resume, analysis: JDAnalysis | None) -> None:
    """A common posting title stays whole in the headline when a draft drops only its broad fields: 'AI Engineer' ->
    'AI Platform Engineer' for an 'AI Platform Engineer' post, never 'Full-Stack Engineer' -> 'Software Engineer'."""
    if analysis is None:
        return
    posting = _role_core(analysis.target_role)
    words, headline = posting.split(), resume.headline.split()
    if not headline or len(headline) >= len(words) or len(words) > 4:
        return
    position, missing = 0, []  # the headline is the posting's title with some words left out, in order
    for word in words:
        if position < len(headline) and spelling.us_word(word) == spelling.us_word(headline[position]):
            position += 1
        else:
            missing.append(word)
    if position == len(headline) and all(spelling.us_word(word) in _BROAD_FIELDS for word in missing):
        resume.headline = posting


def specialty_problems(resume: Resume, analysis: JDAnalysis | None, plan: str = "A") -> list[str]:
    """Where the headline, the summary or a job title names what makes the posting's title special ('voice' for a
    'Voice AI Engineer' post): it belongs only in the bullets. In Plan B (`plan`) the job titles are the person's own,
    so only the headline and the summary are read."""
    words = specialty(analysis)
    if not words:
        return []
    pattern = _specialty_pattern(words)
    places = [("headline", resume.headline), ("summary", resume.summary)]
    if plan != "B":
        places += [(f"job title at {resume.profile.companies[exp.company_index].name}", exp.job_title)
                   for exp in resume.experience]
    return [where for where, text in places if pattern.search(text)]


def _quoted(items: list[str]) -> str:
    """'a'; 'a' and 'b'; 'a', 'b' and 'c'."""
    quoted = [f"'{item}'" for item in items]
    return " and ".join(quoted) if len(quoted) <= 2 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def claim_flags(resume: Resume, jd: str, hints: str, notes: str = "", plan: str = "A",
                prompt_version: str | None = None) -> list[Flag]:
    """Things the user did not provide and should confirm before sending the resume. A figure is theirs when their
    hints (with the computed facts) give it whole, however the resume writes it (_persons_figures). `notes`: the
    person's project notes as the model reads them (project_notes): the skills they name are the person's own, and so
    are the figures they give whole (note_figures; the digits of a year or a date are not one). In Plan B (`plan`) the
    job titles are the person's own: no 'Suggested job title' note (project_notes then holds the original bullets);
    a bullet's figures are the person's own only from the hints, the facts and its own job's notes, title and original
    bullets (a figure is used only at its own job); and the line under the name, the post's role, is flagged when it
    is not the current job's own title (headline_flag). A figure of the facts' 'Years since' line is theirs only in the
    summary, as the years it names ('7+ years building data platforms': listed_years), and the person is asked to
    confirm it: it counts from that job's start, so it holds only when that job did this work from its start and every
    later job did too (the model judges that from the job titles, in Plan A its own suggestions). The employers that
    line names never make a skill theirs ('Spark' for a job at Northwind Spark). `prompt_version`: the run's (None: a
    new run), read as it was checked then: where an area figure does not hold, a run made since prompt v53 is told to
    write "now" before what the person builds (ALWAYS_BUILDS), an older one to keep only the total years; and the
    headline flag reads the titles that run's way (headline_flag)."""
    flags: list[Flag] = []
    persons, own = _persons_figures(hints), note_figures(notes)  # their 'seven' is a '7', '40 percent' a '40%'
    listed = listed_years(hints)

    def check_numbers(section: str, text: str, theirs: frozenset[str] | None = None, read: str | None = None) -> None:
        """One flag naming every estimate in the text (a job's first bullet gives its size and its result). `theirs`:
        the figures of the person's own notes that count there (all of `notes`' when None); `read`: the text whose
        figures are checked, when not all of `text`'s are."""
        mine = own if theirs is None else theirs
        tokens = list(dict.fromkeys(t for t, key in _figures_and_keys(text if read is None else read)
                                    if t and key not in persons and key not in mine))
        if not tokens:
            return
        if len(tokens) == 1:
            reason = f"'{tokens[0]}' is an estimate, not a number you gave. Replace it with your real figure or remove it."
        else:
            reason = (f"{_quoted(tokens)} are estimates, not numbers you gave. Replace them with your real figures or "
                      "remove them.")
        flags.append(Flag(section=section, text=text, level="verify", reason=reason))

    check_numbers("headline", resume.headline)
    if plan == "B":
        flags += headline_flag(resume, prompt_version)  # `prompt_version`: the run's (None: a new run)
    check_numbers("summary", resume.summary, read=without_listed_years(resume.summary, listed))
    # if the figure does not hold, the total years alone before what is built would read as years in that work
    instead = ('remove it and write "now" before what you build' if made_since(prompt_version, ALWAYS_BUILDS)
               else "keep only your total years")
    for figure in dict.fromkeys(m.group(1) for m in _YEARS_SAID.finditer(resume.summary) if m.group(1) in listed):
        flags.append(Flag(section="summary", text=resume.summary, level="info", reason=(
            f"'{figure}+ years' counts your time at {listed[figure]} and every job after it. Keep it only if you did "
            f"this work there from the start and in every job since. If not, {instead}.")))
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index].name
        if plan != "B":
            flags.append(
                Flag(section=f"experience:{exp.company_index}", text=exp.job_title, level="info",
                     reason=f"Suggested job title at {company}. Use a title you can honestly claim.")
            )
        job = None if plan != "B" else note_figures(job_notes(resume.profile.companies[exp.company_index]))
        for bullet in exp.bullets:
            check_numbers(f"experience:{exp.company_index}", bullet, job)
    skills_text = _SINCE_LINE.sub(" ", hints)  # the hints and the total years, as before prompt v52
    for group in resume.skills:
        for item in group.skills:
            if not _in_either_spelling(item, jd) and not _in_either_spelling(item, f"{skills_text}\n{notes}"):
                flags.append(
                    Flag(section="skills", text=item, level="info",
                         reason="Related skill added (not in the job description). Keep it only if you have it.")
                )
    return flags


# The post's people and its documentation as a term names them, in the prompt's words (prompt v54, step 1: "product
# managers", "designers", "QA", "documentation") or in the post's own, which step 1 keeps ("technical documentation",
# "API documentation", "docs", "QA engineers", "technical writers"): marked wherever the analysis lists them, a
# must-have or only a keyword or nice-to-have, since the keyword rewrite pass may ask for one. People only in the
# plural: a singular is a post's title or the person's own role kept as a keyword ('Customer Success Manager',
# 'Engineering Manager'), and a QA skill is no people ('QA automation'). Never other "engineers", "analysts" or
# "scientists" (only QA's: "QA engineers"): a bullet names the people it mentored or served ('for 38 data analysts')
_PEOPLE_OR_DOCS = re.compile(r"(?:^|\s)(?:managers|designers|researchers|stakeholders|owners|writers|documentation)$"
                             r"|^(?:qa|quality assurance)(?:\s+(?:engineers|testers|analysts|teams?))?$|^docs$",
                             re.IGNORECASE)


def posting_match_flags(resume: Resume, analysis: JDAnalysis, hints: str, language: str | None = None) -> list[Flag]:
    """One 'info' flag per bullet or summary sentence that carries must-have terms the user's hints do not back
    up: the app writes those in to match the posting, so the user should confirm them. The first place each term
    appears is flagged, most recent employer first, then the summary; the post's people and documentation
    (_PEOPLE_OR_DOCS) at each place, so a second mention is marked too, but never in the role a summary sentence opens
    with when that is the whole headline ('Engineering Manager with 10+ years ...' is the person, not the post's
    'engineering managers'; 'Engineering managers and product managers ...' names the post's). A mention inside a
    longer term of the post is that term's ('designers' in 'UX designers', 'React' in 'React Native'; read one way
    only, so a singular and its plural both count): a term appears where it is named on its own ('the React web app
    and the React Native app' names both), and one a bullet names only inside a longer term is not in that headline
    role either (a bullet's 'Android SDK' and the summary's 'Android Engineer with 7+ years ...': only the bullet is
    marked, with 'Android SDK'), while a term no bullet names at all is marked there. `language`: the programming
    language the current job names by the owner's rule (rule_language: the post's, or the usual one when the post names
    none), flagged the same way, a must-have or not: the current job names it even when the person never listed it
    (prompt v39); the hints back it as they back any term, or by any of its names ('Golang' backs Go, 'the Go gateway'
    too). Each flag's `terms` are the terms it names (prompt v54; kept in the run's own flags, which no page lists
    since prompt v55), the people the post asks the engineer to work with and its documentation too, in the prompt's
    words or the post's own ('QA engineers', 'technical documentation'), once step 1 lists them as must-haves, or the
    analysis lists them only as keywords or nice-to-haves (_PEOPLE_OR_DOCS). Every place is kept, with no cap: a cap
    would cut the summary, read last, and Plan B (tailor.posting_flags) keeps only the summary's."""
    places: list[tuple[str, str]] = [
        (f"experience:{exp.company_index}", bullet) for exp in resume.experience for bullet in exp.bullets
    ]
    places += [("summary", s) for s in re.split(r"(?<=[.!?])\s+", resume.summary) if s.strip()]
    terms = _unique([*analysis.must_have_skills, *(term for term in [*analysis.keywords, *analysis.nice_to_have_skills]
                                                   if _PEOPLE_OR_DOCS.search(term.strip()))])
    if language and not any(languages.names(term, language) for term in terms):
        terms.append(language)
    grouped: dict[tuple[str, str], list[str]] = {}
    opening = resume.headline.strip()  # the person's own role, which the summary opens with
    for term in terms:
        named = bool(language) and languages.names(term, language)  # the language, by any of its names
        if mentions(hints, term) or (named and languages.names(hints, language)):
            continue
        every = bool(_PEOPLE_OR_DOCS.search(term.strip()))  # the post's people and documentation: each mention
        # the post's longer terms that hold this one ('UX designers' holds 'designers'; read one way only, so a singular
        # and its plural, each holding the other, both count): a mention inside one of them is that term's
        own = _term_regex(term)
        holders = [_term_regex(other) for other in terms
                   if other != term and own is not None and own.search(other) and not mentions(term, other)]
        held = any(languages.names(text, language) if named else mentions(text, term)  # a bullet names it, maybe only
                   for section, text in places if section != "summary")  # inside a longer term ('Android SDK')
        for place in places:
            text = place[1]
            # the role the summary opens with is the person's own: not the post's people, nor a term a bullet names
            # only inside a longer one ('Android' beside a bullet's 'Android SDK', under the headline 'Android
            # Engineer'), while any other term only that role names is marked there. The whole headline, so a sentence
            # that opens with the post's people ('Engineering managers and ...') keeps them
            if ((every or held) and place[0] == "summary" and opening
                    and text.casefold().startswith(opening.casefold())
                    and not text[len(opening):len(opening) + 1].isalnum()):
                text = text[len(opening):]
            for pattern in filter(None, holders):  # only a mention of its own counts
                text = pattern.sub(" ", text)
            if languages.names(text, language) if named else mentions(text, term):
                grouped.setdefault(place, []).append(term)
                if not every:
                    break
    flags = [
        Flag(section=section, text=text, level="info", terms=terms,
             reason="Added to match the posting (" + ", ".join(terms) + "). Confirm you can speak to it in an "
                    "interview, or remove it.")
        for (section, text), terms in grouped.items()
    ]
    return flags


def cover_flags(letter: CoverLetter, hints: str, notes: str = "") -> list[Flag]:
    """A letter paragraph with a figure the person did not give: not whole in `hints` (the hints with the computed
    facts, as claim_flags reads them, so the letter's '8+ years' is theirs; see _persons_figures: the letter writes
    their '40 percent' as '40%'), and not whole in their project notes (`notes`, see note_figures); a figure of the
    facts' 'Years since' line only as the years it names ('6+ years': listed_years)."""
    flags: list[Flag] = []
    persons, own, listed = _persons_figures(hints), note_figures(notes), listed_years(hints)
    for paragraph in letter.paragraphs:
        for token, key in _figures_and_keys(without_listed_years(paragraph, listed)):
            if key not in persons and key not in own:
                flags.append(
                    Flag(section="cover_letter", text=paragraph, level="verify",
                         reason=f"Contains '{token}', which is not in your hints. Only keep figures you can back up.")
                )
                break
    return flags


# ------------------------------------------------------------------ US style / EU style spelling
_LEGAL_SUFFIX = re.compile(r"[,\s]+(?:inc|llc|ltd|limited|plc|gmbh|corp|corporation|co|company|s\.?a|ag|b\.?v|n\.?v|pty"
                           r"|llp|lp)\.?$", re.IGNORECASE)


def _name_forms(name: str) -> list[str]:
    """The name as written and its short form: 'Color Health, Inc.' -> 'Color Health'; 'Center for Internet
    Security (CIS)' -> 'Center for Internet Security'; 'The Behavior Lab' -> 'Behavior Lab'."""
    core = _LEGAL_SUFFIX.sub("", re.sub(r"\s*\([^)]*\)", "", name).strip()).strip(" ,")
    core = re.sub(r"^the\s+", "", core, flags=re.IGNORECASE)
    return [form for form in dict.fromkeys([name.strip(), core]) if form]


_PERSON_TITLES = frozenset({"mr", "mrs", "ms", "mx", "dr", "prof", "sir", "dame"})


def project_notes(profile: Profile, plan: str = "A") -> str:
    """The person's own project notes, every employer's (Profile page), as the model reads them (clean_notes: no links
    or source lists): the tools and names in them are the person's own, and so are the figures they give whole
    (note_figures). In Plan B (`plan`) each job's title and original bullets too: the model builds the bullets from
    them, so their figures and tools are the person's own as well."""
    notes = [clean_notes(c.projects) for c in profile.companies]
    if plan == "B":
        notes += [line for c in profile.companies for line in (c.job_title, *c.bullets)]
    return "\n".join(text for text in notes if text)


def job_notes(company: Company) -> str:
    """Plan B: what one job's bullets may take as the person's own: that job's project notes (as the model reads them),
    title and original bullets."""
    return "\n".join(text for text in (clean_notes(company.projects), company.job_title, *company.bullets) if text)


def letter_title(resume: Resume, plan: str = "A") -> str:
    """The title a cover letter gives as the person's current one: the headline, or in Plan B (`plan`), where the
    headline is the post's role, the current job's own title (current_job; the headline when it has none)."""
    job = current_job(resume) if plan == "B" else None
    return job.job_title if job is not None and job.job_title.strip() else resume.headline


def headline_flag(resume: Resume, prompt_version: str | None = None) -> list[Flag]:
    """Plan B: a flag on the line under the name when it says another role than the current job's own title (the
    post's role at the post's level, same_headline): the person keeps it only if it fairly describes them. Their own
    title is read as clean_text writes the resume's text, so an en dash is a dash ('Software Engineer, Backend –
    Payments'), and a comma title is their role with its software field or without it (_title_core: 'Backend Engineer'
    or 'Software Engineer' for 'Software Engineer, Backend'). A run made before prompt v53 (COMMA_FIELD_TITLES) is
    checked as it was then: both titles as written, without a comma's field."""
    job = current_job(resume)
    if job is None or not job.job_title.strip() or not resume.headline.strip():
        return []
    if made_since(prompt_version, COMMA_FIELD_TITLES):
        written = clean_text(job.job_title)
        own = {_title_core(written).casefold(), _title_core(written, keep_field=False).casefold()}
        shown = _title_core(resume.headline).casefold()
    else:
        own = {_title_core(job.job_title, keep_field=False).casefold()}
        shown = _title_core(resume.headline, keep_field=False).casefold()
    if shown in own:
        return []
    return [Flag(section="headline", text=resume.headline, level="verify",
                 reason=f"The line under your name says '{resume.headline}', the post's role; your current title is "
                        f"'{job.job_title}'. Keep it only if it fairly describes you.")]


def keep_titles(resume: Resume) -> None:
    """Plan B: every job's title is the one the uploaded resume writes (or the Jobs box saved), whatever the model
    wrote or a fix changed. Changes the resume in place."""
    for exp in resume.experience:
        exp.job_title = resume.profile.companies[exp.company_index].job_title


def same_headline(resume: Resume, written: str = "") -> None:
    """Plan B: the summary's first words read as the line under the name (the post's role, HEADLINE): the headline
    becomes its title as _title_core shows it ('Senior Full-Stack Engineer' for 'Senior Software Engineer, Full Stack'),
    and a summary that opens with the headline's words, in any letter case, with or without a level, or with the
    headline as it was ('Senior Software Engineer, Full Stack with ...'; for a software field's title, also the generic
    role with that field after a comma or without it: 'Senior Software Engineer with ...'), opens with that title, as
    same_title does (_opening_as). `written`: the headline as the model wrote it, whose level comes back when
    general_role_fixes left only the common title ('Senior Voice AI Engineer' -> 'AI Engineer' -> 'Senior AI Engineer').
    The job titles stay the person's own. Changes the resume in place."""
    shown = resume.headline.strip()
    title = _title_core(shown)
    lead = _LEADING_LEVEL.match(_title_core(written))
    if title and lead and not _LEADING_LEVEL.match(title):
        title = lead.group(0) + title
    if title:
        resume.headline = title
        resume.summary = _opening_as(title, shown, resume.summary)


# Tools a Plan B bullet often names for the work (the BULLETS rule's 'how'), also when the post does not: with the
# official names (rules.OFFICIAL_NAMES), AI_TOOLS and COMMON_YEAR, what added_tool_flags reads besides the post's terms.
# Never a tool named like an everyday word ('Excel', 'React', 'Spring', 'Go', 'Glue'): it would be read in a sentence.
KNOWN_TOOLS = (
    "Python", "SQL", "Java", "Scala", "Rust", "C#", "C++", "Kotlin", "Ruby", "PHP", "Bash", "Spark", "Kafka",
    "Airflow", "Flink", "Hadoop", "Snowflake", "Databricks", "BigQuery", "Redshift", "Terraform", "Ansible", "Docker",
    "Jenkins", "AWS", "Azure", "GCP", "S3", "EC2", "Redis", "Elasticsearch", "Cassandra", "DynamoDB", "Oracle",
    "SQL Server", "Tableau", "Power BI", "Looker", "Angular", "Django", "Flask", "Prometheus", "Grafana", "Datadog",
    "Splunk", "Jira", "GraphQL", "gRPC", "NumPy", "PyTorch", "TensorFlow", "scikit-learn", "MLflow",
)


def added_tool_flags(resume: Resume, analysis: JDAnalysis, hints: str, language: str | None = None,
                     tools: Sequence[str] = ()) -> list[Flag]:
    """Plan B: one flag for each bullet that names a term of the job post (its must-haves, nice-to-haves and keywords,
    and the language the current job names by the owner's rule, `language`), or one of `tools` (the resume's skills
    and the tools the app knows by name), that its job's own original bullets and project notes do not name, nor the
    person's hints: the post's tools may be named freely (the owner's choice), and the person checks each one. Every
    job's, the most recent first: an older job is where an added tool is least likely to be true. A must-have that
    names people or a practice ('product managers', 'documentation', prompt v54) is read the same way, so a mention
    the job's own bullets do not back is marked too; each flag's `terms` are the ones it names."""
    terms = _unique([*analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords])
    if language and not any(languages.names(term, language) for term in terms):
        terms.append(language)
    terms = _unique([*terms, *tools])
    flags: list[Flag] = []
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index]
        own = "\n".join([hints, clean_notes(company.projects), company.job_title, *company.bullets])
        for bullet in exp.bullets:
            added = [term for term in terms if _mentions_tool(bullet, term) and not _mentions_tool(own, term)
                     and not (language and languages.names(term, language) and languages.names(own, language))]
            # a tool named inside a longer one ('GitHub' in 'GitHub Actions') is that one
            added = [term for term in added if not any(other != term and mentions(other, term) for other in added)]
            if added:
                one = len(added) == 1
                flags.append(Flag(
                    section=f"experience:{exp.company_index}", text=bullet, level="verify", terms=added,
                    reason=f"Added for this job post: {_quoted(added)} {'is' if one else 'are'} not in your original "
                           f"bullets for {company.name}. Keep {'it' if one else 'them'} only if you used "
                           f"{'it' if one else 'them'} there."))
    return flags


def figure_key(token: str) -> str:
    """A figure as the checks compare it with the notes': lower case, without currency signs, thousands commas, '+'
    or '~' ('$1,200+' -> '1200', '12.4K' -> '12.4k')."""
    return re.sub(r"[$€£,+~\s]", "", token.lower())


_UNIT_WORD = re.compile(  # 'times' as a multiplier ('3 times faster'), never a frequency ('20 times a day')
    r"(\d)\s*(?:(million|mn)|(billion|bn)|(thousand)|(per\s?cent)|(times)(?!\s*(?:/|(?:a|an|per|each|every)\b)))\b",
    re.IGNORECASE)


def _short_units(text: str) -> str:
    """Unit words in their short forms, as the figures are compared: '$2 million' -> '$2M', '31 percent' -> '31%',
    '3 times' -> '3x'."""
    units = ("M", "B", "K", "%", "x")
    return _UNIT_WORD.sub(lambda m: m.group(1) + next(u for u, g in zip(units, m.groups()[1:]) if g), text)


def _figures_and_keys(text: str) -> list[tuple[str, str]]:
    """The figures in a text as written (for the hints and the messages), each with its key for the notes' figures,
    read with its unit word ('$2 million' -> ('$2', '2m'))."""
    figures = _numbers_in(text)
    short = _numbers_in(_short_units(text))
    return list(zip(figures, map(figure_key, short if len(short) == len(figures) else figures)))


_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
          r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?")  # whole names: never 'junior', 'markets', 'decreased'
_NOT_FIGURES = re.compile(  # the digits of dates, year ranges, paths and links: none is a figure the person gave
    r"\b\d{4}-\d{1,2}-\d{1,2}\b|\b\d{1,2}[/.]\d{1,2}[/.]\d{2,4}\b|\b\d{1,2}/(?:19|20)\d{2}\b"  # 2024-06-12, 12/03/2024
    r"|\b(?:19|20)\d{2}\s*[-\u2013\u2014/]\s*(?:(?:19|20)\d{2}|\d{2})\b"  # 2023-24, 2023-2025, 2024/25; not 2000-3000
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}|\b{_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b"  # 3 March, March 3
    r"|\S*/\S*/\S*|\b[\w-]+(?:\.[a-z][\w-]*)+/\S*",  # a path, or a link without https://
    re.IGNORECASE)


def text_figures(text: str) -> list[str]:
    """The figures in one text, each as the checks compare figures (figure_key, read with its unit word), in order
    of size of their keys: two texts give the same figures when these lists are equal ('$2 million' and '$2M' are the
    same figure; '41 to 6' and '41 to 7' are not)."""
    return sorted(key for _figure, key in _figures_and_keys(text))


def note_figures(notes: str) -> frozenset[str]:
    """The figures the person's notes give, each whole and read with its unit word (figure_key, _short_units): '450'
    there makes '450' or '450+' in a bullet the person's own, and '$2M' makes '$2 million' theirs; never the '4' or
    the '20' that only sit inside a '450' or a '2024', nor the digits of a date ('2023-24', '3 March', '12/03/2024')
    or a path."""
    notes = numerals(notes, figures=True)  # 'seven schools' in the notes makes '7 schools' in a bullet theirs
    return frozenset(figure_key(token) for token in _numbers_in(_short_units(_NOT_FIGURES.sub(" ", notes))) if token)


_NOTE_NAME = re.compile(r"[A-Z][\w'\u2019&.]*(?:[ ][A-Z][\w'\u2019&.]*)*")
_VERB_FORM = re.compile(r"(?:ed|ing|[iy][sz]e[sd]?)$", re.IGNORECASE)  # optimized, organizing, analyse(s)


def note_names(notes: str) -> list[str]:
    """The product and project names in the person's notes, for the spelling keep-list: runs of two or more
    capitalised words ('Order Hub', 'Color Studio'). A run that starts with a verb spelled differently in the other
    style keeps only the rest ('Modernized Partner Portal' -> 'Partner Portal'). A single capitalised word is never
    one: inside a sentence it keeps its spelling anyway, and at the start of one it is mostly a verb ('Optimized the
    checkout API')."""
    names: list[str] = []
    for match in _NOTE_NAME.finditer(notes):
        words = match.group(0).split(" ")
        if len(spelling.twins(words[0])) > 1 and _VERB_FORM.search(words[0]):
            words = words[1:]
        if len(words) > 1:
            names.append(" ".join(words))
    return names


def known_names(resume: Resume, analysis: JDAnalysis | None = None, company: str = "", manager: str = "") -> list[str]:
    """What keeps its own spelling: the employers, the schools, the hiring company (each also in its short form), the
    names in the person's project notes, and the hiring manager, also by each part of their name ('Ms. Gray')."""
    names = [c.name for c in resume.profile.companies] + [e.school for e in resume.profile.education]
    names += note_names(project_notes(resume.profile))
    names += [cert.name for cert in resume.certifications]
    if analysis is not None:
        names.append(analysis.company)
    kept = [form for name in [*names, company, manager] if name and name.strip() for form in _name_forms(name)]
    for hiring in (company, analysis.company if analysis is not None else ""):  # 'Color' for 'Color Health, Inc.'
        words = _name_forms(hiring)[-1].split() if hiring and hiring.strip() else []
        if len(words) > 1 and words[0][:1].isupper() and len(words[0]) > 2:
            kept.append(words[0])
    kept += [part for part in re.findall(r"[A-Z][A-Za-z'\u2019-]+", manager or "") if part.lower() not in _PERSON_TITLES]
    return kept


def posting_terms(analysis: JDAnalysis | None) -> list[str]:
    """The job post's own keywords: written as the post spells them, so an ATS that searches for them letter for
    letter finds them."""
    return _posting_terms(analysis)


def skill_terms(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """Skills, changed to the style even when capitalised inside a sentence ('led Data Modeling')."""
    return [skill for group in resume.skills for skill in group.skills if skill and skill.strip()]


def role_terms(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """The role the resume aims at, its headline and its job titles: changed to the style everywhere, even where a
    word looks like part of a product's name ('Senior Data Modeler' -> 'Senior Data Modeller')."""
    terms = [resume.headline, *(exp.job_title for exp in resume.experience)]
    if analysis is not None:
        terms += [analysis.target_role, _without_level(analysis.target_role), analysis.general_role]
    return [term for term in terms if term and term.strip()]


def spell_resume(resume: Resume, style: str, analysis: JDAnalysis | None = None,
                 names: tuple[str, ...] = ()) -> list[tuple[str, str]]:
    """Every word the model wrote in the run's style: "us" (American) or "eu" (British), the job post's keywords as
    the post spells them. The profile's facts (name, employers, schools) are never touched. Returns the changes."""
    keep, exact = known_names(resume, analysis, *names), posting_terms(analysis)
    terms, roles = skill_terms(resume, analysis), role_terms(resume, analysis)
    changes: list[tuple[str, str]] = []

    def convert(text: str, title: bool, role_spans: list[str], brand: bool = False) -> str:
        new, done = spelling.convert_and_list(text, style, keep, terms, title, exact=exact, roles=role_spans,
                                              brand=brand)
        changes.extend(done)
        return new

    resume.headline = convert(resume.headline, True, roles)
    resume.specialties = [convert(item, True, []) for item in resume.specialties]  # short names, as the skills are
    seen: set[str] = set()
    for group in resume.skills:
        brand = spelling.names_brand(group.category)  # 'AWS': 'Organizations', 'Compute Optimizer'
        group.category = convert(group.category, True, [])
        items = []
        for item in (convert(skill, True, [], brand) for skill in group.skills):
            if item.lower() not in seen:  # 'Data Visualisation' twice once both spellings are one
                seen.add(item.lower())
                items.append(item)
        group.skills = items
    resume.skills = [group for group in resume.skills if group.skills]
    resume.summary = convert(resume.summary, False, roles)
    for exp in resume.experience:
        exp.job_title = convert(exp.job_title, True, roles)
        exp.bullets = [convert(bullet, False, roles) for bullet in exp.bullets]
    return changes


def spell_letter(letter: CoverLetter, style: str, keep: list[str], terms: list[str], exact: list[str] | None = None,
                 roles: list[str] | None = None) -> None:
    """The cover letter's paragraphs in the run's style (the job post's keywords as the post spells them), 'my
    resume' called a CV in EU style, and the sign-off of that style ('Kind regards,' / 'Sincerely,'). The greeting
    holds names and stays."""
    letter.paragraphs = [spelling.cv_wording(spelling.convert(paragraph, style, keep, terms, exact=exact or [],
                                                              roles=roles or []), style)
                         for paragraph in letter.paragraphs]
    letter.closing = spelling.sign_off(letter.closing, style)


def spelling_problems(resume: Resume, letter: CoverLetter | None, style: str, analysis: JDAnalysis | None = None,
                      names: tuple[str, ...] = (), plan: str = "A") -> list[str]:
    """Words in the other spelling style: the model's text is converted, so these come from the user's own edits.
    The job post's keywords keep the post's spelling on purpose and are not reported, in whatever case the post or
    the text writes them ('Data Modeling' in the post, 'data modeling' in a sentence). In Plan B (`plan`) the job
    titles are the person's own, word for word (keep_titles): never read."""
    keep, exact = known_names(resume, analysis, *names), posting_terms(analysis)
    terms, roles = skill_terms(resume, analysis), role_terms(resume, analysis)
    places = [(resume.headline, True, roles, False), *((item, True, [], False) for item in resume.specialties),
              *((skill, True, [], spelling.names_brand(group.category)) for group in resume.skills
                for skill in group.skills),
              *((exp.job_title, True, roles, False) for exp in resume.experience if plan != "B"),
              (resume.summary, False, roles, False),
              *((bullet, False, roles, False) for exp in resume.experience for bullet in exp.bullets)]
    if letter is not None:
        places += [(paragraph, False, roles, False) for paragraph in letter.paragraphs]
    found = [word for text, title, role_spans, brand in places
             for word in spelling.other_style_words(text, style, keep, terms, title, roles=role_spans, brand=brand,
                                                    exact=exact)]
    return list(dict.fromkeys(found))


def clean_cover_letter(
    greeting: str, paragraphs: list[str], closing: str, from_model: bool = True
) -> tuple[str, list[str], str]:
    """The model's paragraphs lose their dash punctuation; text the user typed in the editor (from_model=False) is
    kept as typed."""
    prose = clean_prose if from_model else clean_text
    paras = [p for p in (drop_repeated_words(prose(x)) for x in paragraphs) if p]
    if not 2 <= len(paras) <= 6:
        raise ValueError("The cover letter needs between 2 and 6 non-empty paragraphs.")
    greeting, closing = clean_text(greeting), clean_text(closing)
    if not greeting or not closing:
        raise ValueError("`greeting` and `closing` must not be empty.")
    return greeting, paras, closing
