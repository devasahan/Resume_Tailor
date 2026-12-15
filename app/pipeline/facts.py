"""Facts computed from the locked profile, given to the model so it never has to guess them.

Years of experience come from the employment dates: overlapping jobs are counted once, a current
role runs to today, and the total is rounded DOWN ("7+ years" for 7 years 10 months).
"""
from __future__ import annotations

import re
from datetime import date

from ..schemas import Certification, Company, Profile

MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
CURRENT = {"", "present", "current", "now", "today"}


def parse_point(text: str, is_end: bool, today: date | None = None) -> tuple[int, int] | None:
    """'Jan 2021', 'January 2021', '01/2021', '2021-01', '2021', 'Present' -> (year, month)."""
    today = today or date.today()
    value = text.strip().lower().rstrip(".")
    if value in CURRENT:
        return (today.year, today.month) if is_end else None
    match = re.fullmatch(r"([a-z]+)\.?,?\s+(\d{4})", value)
    if match:
        name = match.group(1)
        month = MONTHS.get(name[:4]) if name[:4] in MONTHS else MONTHS.get(name[:3])
        if month:
            return int(match.group(2)), month
    match = re.fullmatch(r"(\d{1,2})[/.-](\d{4})", value)
    if match and 1 <= int(match.group(1)) <= 12:
        return int(match.group(2)), int(match.group(1))
    match = re.fullmatch(r"(\d{4})[/.-](\d{1,2})", value)
    if match and 1 <= int(match.group(2)) <= 12:
        return int(match.group(1)), int(match.group(2))
    match = re.fullmatch(r"(\d{4})", value)
    if match:
        return int(match.group(1)), (12 if is_end else 1)
    return None


def is_current(company: Company, index: int = 0) -> bool:
    """The job the person holds now: its end is 'Present' (or 'Current', 'Now', 'Today'), or blank for the most recent
    job (index 0). A blank end on an older job is a date the reader could not read, not a current job. Its bullets are
    in the past tense like every job's since prompt v46; a run made before wrote them in the present tense
    (app/prompts/system.md, validate.tense_slips)."""
    end = company.end.strip().lower().rstrip(".")
    return end in CURRENT - {""} or (end == "" and index == 0)


def is_expired(expires: str, today: date | None = None) -> bool:
    """True when this expiry date ('Mar 2026', '03/2026', '2026': the end of that year) is before this month. An empty
    or unreadable one ('No Expiration') is not expired."""
    today = today or date.today()
    point = parse_point(expires, is_end=True, today=today) if expires and expires.strip() else None
    return point is not None and point < (today.year, today.month)


def unexpired_certifications(profile: Profile, today: date | None = None) -> list[Certification]:
    """What a new resume prints under CERTIFICATIONS (FitStyle.layout 3, Item 17): every certification saved on the
    Profile page that has not expired (is_expired), in the Profile page's order, each a copy exactly as saved (its name,
    issuer, dates and link). The page plan keeps room for the same list (app/pipeline/page_fit.py)."""
    return [cert.model_copy() for cert in profile.certifications if not is_expired(cert.expires, today)]


def _index(point: tuple[int, int]) -> int:
    return point[0] * 12 + (point[1] - 1)


def stay_months(company: Company, today: date | None = None) -> int | None:
    """Months at one employer (end month included), or None when the dates cannot be read."""
    start = parse_point(company.start, is_end=False, today=today)
    end = parse_point(company.end, is_end=True, today=today)
    if not start or not end or _index(end) < _index(start):
        return None
    return _index(end) - _index(start) + 1


RECENCY_CAPS = (8, 6, 5, 4)  # the most recent employer first; 3 for every older one
# A career of this many jobs or more gets two pages (the owner's layout since prompt v49): page 1 holds only the two
# most recent jobs, page 2 the older ones (app/pipeline/page_fit.py). 1-4 jobs keep their one page.
TWO_PAGE_JOBS = 5


def stay_caps(companies: list[Company], today: date | None = None) -> list[int]:
    """Most bullets each employer's own stay deserves: 8 / 6 / 5 / 4 / 3 by recency, and by the length of the stay:
    2 under 6 months, 3 under a year, 5 under two years. A short career is not padded out."""
    caps = []
    for index, company in enumerate(companies):
        cap = RECENCY_CAPS[index] if index < len(RECENCY_CAPS) else 3
        months = stay_months(company, today)
        if months is not None:
            cap = min(cap, 2 if months < 6 else 3 if months < 12 else 5 if months < 24 else cap)
        caps.append(cap)
    return caps


def bullet_caps(companies: list[Company], today: date | None = None) -> list[int]:
    """Most bullets each employer deserves on a resume of up to two pages: its stay_caps, except that the most recent
    employer (the first) is always the richest: one bullet more than any other (8 at most), however short its stay;
    a career of one job keeps its own cap."""
    caps = stay_caps(companies, today)
    if len(caps) > 1:
        caps[0] = min(RECENCY_CAPS[0], max(caps[0], max(caps[1:]) + 1))
    return caps


def _span(company: Company, today: date | None = None) -> tuple[int, int] | None:
    """(first month, month after the last) worked at one employer, or None when the dates cannot be read."""
    start = parse_point(company.start, is_end=False, today=today)
    end = parse_point(company.end, is_end=True, today=today)
    if start and end and _index(end) >= _index(start):
        return _index(start), _index(end) + 1  # end month counts as worked
    return None


def _merged_months(spans: list[tuple[int, int]]) -> int | None:
    """Months covered by the spans, overlaps counted once. None for no spans."""
    if not spans:
        return None
    spans = sorted(spans)
    total, current_start, current_end = 0, *spans[0]
    for start, end in spans[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + (current_end - current_start)


def experience_months(companies: list[Company], today: date | None = None) -> int | None:
    """Total months worked, counting overlaps once. None when no dates can be read."""
    return _merged_months([s for s in (_span(c, today) for c in companies) if s])


def experience_before(companies: list[Company], index: int, today: date | None = None) -> int | None:
    """Months worked, at any employer, before the job at `index` started (overlaps counted once).

    None when that job's start date is unreadable; 0 when nothing came before it.
    """
    own = _span(companies[index], today)
    if own is None:
        return None
    clipped = []
    for other, company in enumerate(companies):
        span = _span(company, today) if other != index else None
        if span and span[0] < own[0]:
            clipped.append((span[0], min(span[1], own[0])))
    return _merged_months(clipped) or 0


def months_phrase(months: int | None) -> str:
    """'2 yrs 3 mo', '1 yr', '7 mo'; '' when unknown."""
    if months is None:
        return ""
    years, rest = divmod(months, 12)
    parts = []
    if years:
        parts.append(f"{years} yr" + ("s" if years > 1 else ""))
    if rest or not years:
        parts.append(f"{rest} mo")
    return " ".join(parts)


def years_phrase(months: int | None) -> str:
    """'7+ years' (rounded down), or '' when under a year or unknown."""
    if not months or months < 12:
        return ""
    return f"{months // 12}+ years"


# What <candidate_facts> says when the dates give no number of years; the prompts say the same for a run saved without
# its facts (app/prompts/__init__.py)
UNKNOWN_YEARS = "Total professional experience: unknown (do not state a number of years)."


def _months_since(companies: list[Company], index: int, today: date | None = None) -> int | None:
    """Months worked at the job at `index` and at every job that started in its start month or later (overlaps once, a
    gap never). An older job's months after that start never count, even when it ended later (a contract inside a long
    job). None when that job's dates cannot be read."""
    own = _span(companies[index], today)
    if own is None:
        return None
    return _merged_months([span for span in (_span(company, today) for company in companies)
                           if span and span[0] >= own[0]])


def years_since(companies: list[Company], index: int, today: date | None = None) -> str:
    """The years worked since the job at `index` started, counting that job and every later one (_months_since), as
    years_phrase writes them ('5+ years'). '' when its dates cannot be read, or under a year."""
    return years_phrase(_months_since(companies, index, today))


def since_years(companies: list[Company], today: date | None = None) -> list[tuple[int, str]]:
    """(job index, '5+ years') for each figure of years_since that is 1 year or more and is not the total years
    (prompt v52: the summary may give one as the years in the post's main area), the job that started last first. Each
    figure once: of two jobs that give the same one, the one that started later (it asks the fewest jobs to have done
    that area's work), or the one listed first when they started the same month. [] when the total is unknown."""
    total = experience_months(companies, today)
    if total is None or not years_phrase(total):
        return []
    found = []  # (months since the job started, its index): the job that started last first
    for index in range(len(companies)):
        months = _months_since(companies, index, today)
        if months is not None:
            found.append((months, index))
    listed: dict[str, int] = {}
    for months, index in sorted(found):
        phrase = years_phrase(months)
        if phrase and phrase != years_phrase(total):
            listed.setdefault(phrase, index)
    return [(index, phrase) for phrase, index in listed.items()]


# The second line of <candidate_facts> (prompt v52), after the total: the years since each job started, and how the
# model may use them (system.md, SUMMARY rule (1)). claim_flags reads the facts: a figure listed here is the person's
# own only as the years it names ('6+ years' in the summary or the letter, validate.listed_years), never as a bullet's
# '6', and the summary that gives one is marked for the person to confirm; any other is marked as an estimate. Since
# prompt v53 the summary always says what the candidate builds, so the line no longer asks for the total years alone:
# when no figure fits, the summary states no years in the area. Since prompt v56 the figure is the years in the field
# of the headline's title (AI, Data), even when the post's narrower area (LLM agents) started later. The readers take
# only the line's head and its items, whatever it says after them, so a run saved with an older line is read the same
# way.
SINCE_HEAD = "Years since a job started, counting that job and every later one"
SINCE_USE = ("Use one only as the years in the field of the headline's title (such as AI or Data), exactly as written, "
             "and only when that field started later in the career, that job did the field's work from its start and "
             "every later job did too, and the figure is at least the years the job post asks for; otherwise state no "
             "years in that field.")


def _plain(text: str) -> str:
    """The person's text on one line, with angle brackets as their single-quote kin (as app/prompts/__init__.py writes
    the person's text), so an employer's name never closes the block or opens another."""
    return " ".join(text.split()).replace("<", "‹").replace(">", "›")


def since_line(profile: Profile, today: date | None = None) -> str:
    """'Years since a job started, ...: 3+ years since Northwind Labs (Mar 2023), 6+ years since Bluefin Commerce (Jun
    2020). Use one only ...' (since_years, each job named with its start as <employers> gives it), or '' when no job
    gives such a figure: a career of one job, unknown dates, or every figure the total."""
    items = [f"{phrase} since {_plain(profile.companies[index].name)} ({_plain(profile.companies[index].start)})"
             for index, phrase in since_years(profile.companies, today)]
    return f"{SINCE_HEAD}: {', '.join(items)}. {SINCE_USE}" if items else ""


def candidate_facts(profile: Profile, today: date | None = None) -> str:
    """Text for the <candidate_facts> block of the prompt (also used to accept these figures in checks): the total
    years on the first line, exactly as before prompt v52 (the demo models read it: fake_client.FACTS_YEARS), then the
    years since each job started when there are any (since_line)."""
    years = years_phrase(experience_months(profile.companies, today))
    if years:
        total = f"Total professional experience: {years} (computed from the employment dates; use exactly this figure)."
        since = since_line(profile, today)
        return f"{total}\n{since}" if since else total
    return UNKNOWN_YEARS
