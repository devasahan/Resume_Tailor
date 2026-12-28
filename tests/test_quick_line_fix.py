"""Item 19: a faster run without a weaker resume (prompt v57). The owner: a run takes more than 2 minutes with a cover
letter. Most of that is three AI calls in a row: the draft, the rewrite pass, then the letter. The rewrite pass runs on
most drafts only because a few texts end on a short last line, and for that it sent the whole rulebook again.

(1) The quick line fix: when the only problems are texts that end short (and certification names in the text), the app
sends only those texts, with a short set of rules, at low effort, and asks for 2-3 versions of each. Code then measures
each version and keeps the first one that passes every check. When an answer is late, fails or does not pass, the full
rewrite pass runs as before, so the resume is never weaker than before. (2) The draft asks for less: no
`candidate_index` (always -1 since layout 3) and no seniority (the app reads it from the post's title). (3) The admin's
timing line names each AI call and why a rewrite ran; Settings says what a time limit of 0 adds. Every person, employer,
post and figure here is invented."""
import asyncio
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import prompts
from app.llm import fake_client
from app.llm.anthropic_client import cached_usage
from app.llm.base import ProviderError
from app.llm.fake_client import FakeClient
from app.llm.schema import strict_json_schema
from app.pipeline import generate, rules, tailor, validate
from app.pipeline.page_fit import own_design
from app.schemas import CertificationPick, JDAnalysis, TailorOutput, TailorResult

from .test_first_try import (  # noqa: F401 (the short_limit fixture)
    SKIPPED,
    Counted,
    demo,
    replaced,
    short_limit_setting,
)
from .test_full_lines import fill_of, hand_built
from .test_job_match import HEALTH_POST, run
from .test_keyword_match import BIG_POST

ROOT = Path(__file__).parent.parent
pytestmark = pytest.mark.usefixtures("layout_three")  # the short drafts of test_full_lines were made for layout 3
FILL = "fill_lines"


_LOOSE_END = frozenset({"a", "an", "and", "the", "of", "to", "in", "on", "for", "with", "within", "through", "after",
                        "before", "during", "soon", "since", "by", "from", "at", "across", "first"})


def ended_short(text: str, bullet: bool = True, least: int = 12) -> str:
    """The text without its last words, to the first place where its last line is short on Letter (under 60%) and it
    ends on a word that can end a sentence: as long as a full draft's, so never a thin text (a bullet of at least
    `least` words, a summary of 41 or more). A bullet that has no such place stays as it is."""
    words = text.rstrip(".").split()
    for keep in range(len(words) - 1, least - 1, -1):
        shorter = " ".join(words[:keep]).rstrip(",") + "."
        if words[keep - 1].lower().strip(",") not in _LOOSE_END and fill_of(shorter, "Letter", bullet) < 0.6:
            return shorter
    return text  # a one-line bullet too short to cut: as it is


def summary_ended_short(summary: str) -> str:
    """The summary without a phrase of plain small words from its first sentence ('for healthcare organizations'),
    so it ends its third line short on Letter (under 66%): every tool, figure and sentence stays, and it keeps 41 or
    more words."""
    words = summary.split()
    first = next(n for n, word in enumerate(words) if word.endswith("."))
    for size in (3, 2, 4, 5):
        for start in range(6, first + 1 - size):
            span = words[start:start + size]
            if not all(word.isalpha() and word.islower() for word in span):
                continue
            shorter = " ".join(words[:start] + words[start + size:])
            if words[start + size - 1].endswith("."):
                continue
            if len(shorter.split()) >= 41 and fill_of(shorter, "Letter", False) < 0.66:
                return shorter
    raise AssertionError(f"no short ending for {summary!r}")


def short_ends(bullets: int, summary: bool):
    """A first draft whose summary (with `summary`) and the most recent job's bullets after its first (`bullets` of
    them) end on a short last line, keeping their figures and as many words as a full draft's: texts that end short
    are its only problem."""
    def change(data: dict) -> None:
        sections = data["sections"]
        job = sections["experience"][0]
        job["bullets"] = [ended_short(b) if 0 < n <= bullets else b for n, b in enumerate(job["bullets"])]
        if summary:
            sections["summary"] = summary_ended_short(sections["summary"])
    return change


def both(*changes):
    """A first draft changed by each of `changes` in turn."""
    def change(data: dict) -> None:
        for each in changes:
            each(data)
    return change


def required_short(result) -> list:
    """The texts of a final resume that would still ask for a rewrite pass: the summary when it ends short, and the
    bullets that end short when there are 3 or more of them."""
    found = rules.short_endings(result.resume, "Letter", result.style)
    bullets = [e for e in found if e.company_index is not None]
    return [e for e in found if e.company_index is None] + (
        bullets if len(bullets) >= tailor.SHORT_BULLETS_REQUIRED else [])


@pytest.fixture(name="fault")
def fill_fault_setting(monkeypatch):
    """Sets the demo models' test hook for the quick line fix: every version of every text breaks one rule (`kind`),
    or with `good_too` a good version follows the bad one."""
    def choose(kind: str, good_too: bool = False) -> None:
        monkeypatch.setattr(fake_client, "FILL_FAULT", kind)
        monkeypatch.setattr(fake_client, "FILL_GOOD_TOO", good_too)
    return choose


@pytest.fixture(name="sent")
def sent_calls(router, monkeypatch):
    """Every call the run sends through the router: (kind, its system prompt, the `light` settings it asked for)."""
    calls: list[tuple[str, str, object]] = []
    original = router.call

    async def recorded(model_id, **kw):
        calls.append((kw["schema_name"], kw["system"], kw.get("light")))
        return await original(model_id, **kw)

    monkeypatch.setattr(router, "call", recorded)
    return calls


def fill_prompt(client: Counted) -> str:
    return next(user for kind, user in client.calls if kind == FILL)


# ------------------------------------------------------------------ 1. the quick line fix
@pytest.mark.parametrize(("bullets", "summary"), [(0, True), (3, False), (3, True)],
                         ids=["the summary", "3 bullets", "both"])
def test_short_endings_alone_get_the_quick_line_fix(router, registry, sent, bullets, summary):
    """A draft whose only problems are texts that end short: one small call at low effort with its own short rules,
    never the full rewrite, and every text the run prints then ends near the end of its line."""
    client = demo(router, registry, short_ends(bullets, summary))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL], (client.kinds(), result.error)
    assert required_short(result) == []
    assert not any(SKIPPED in note for note in result.notes)
    kind, system, light = sent[-1]
    assert kind == FILL and light is not None
    assert system == prompts.fill_lines_system() and len(system) < 5000
    assert "BULLETS:" not in system and "SUMMARY:" not in system  # not the rulebook
    asked = light(registry.get("demo-concise"))
    assert asked.max_output_tokens <= tailor.QUICK_FIX_MAX_TOKENS


def test_the_quick_prompt_names_only_the_texts_to_fix(router, registry):
    """Each text with its kind, its job (company, title, dates), the text, its length and the words to add or cut,
    and nothing about the job post's keywords or must-haves to add."""
    client = demo(router, registry, short_ends(3, True))
    result = run(router, registry)
    assert result.status == "ok"
    user = fill_prompt(client)
    assert "summary" in user and user.count("bullet") >= 3
    assert "Northwind Labs" in user and "Mar 2022" in user  # the job and its dates
    assert re.search(r"\d+ characters", user) and re.search(r"add about \d+ words", user)
    assert "<previous_draft>" not in user and "<job_description>" not in user
    assert "2-3" in prompts.fill_lines_system() or "2 or 3" in prompts.fill_lines_system()


def test_the_quick_rules_restate_what_an_edit_must_keep():
    system = prompts.fill_lines_system()
    for kept in ("one full line or two full lines", "never three", "70%", "three full lines", "figure",
                 "must-have", "past tense", "certification"):
        assert kept in system, kept
    assert "{{" not in system


@pytest.mark.parametrize("kind", ["figure", "must_have", "short", "three_lines"])
def test_a_version_that_fails_the_check_is_never_used_and_the_full_rewrite_runs(router, registry, fault, kind):
    """Every version breaks a rule (a figure changed, a must-have lost, still short, three lines): none is printed,
    and the full rewrite pass runs as before, past the time limit as before."""
    fault(kind)
    client = demo(router, registry, short_ends(3, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    answered = fake_client.LAST_FILL
    printed = validate.resume_text(result.resume)
    assert answered and not any(bad in printed for bad in answered), answered
    assert "These texts end on a short last line" in client.revision()


def test_a_good_version_after_a_bad_one_is_used(router, registry, fault):
    fault("figure", good_too=True)
    client = demo(router, registry, short_ends(3, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL]
    printed = validate.resume_text(result.resume)
    assert not any(bad in printed for bad in fake_client.LAST_FILL)
    assert required_short(result) == []


@pytest.mark.parametrize("change", [
    replaced("Spark", "batch", skills=True),  # a missing must-have
    replaced("in Python", "in code", jobs=(0,), summary=False),  # the post's language
], ids=["must-have", "language"])
def test_a_judgment_problem_still_gets_the_full_rewrite(router, registry, short_limit, change):
    client = demo(router, registry, both(short_ends(3, True), change))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"], client.kinds()
    assert not any(SKIPPED in note for note in result.notes)


def test_missing_keywords_still_get_the_full_rewrite(router, registry, short_limit):
    from app.schemas import Company, Profile

    profile = Profile(name="Taylor Quinn", companies=[
        Company(name="Northwind Labs", start="Apr 2022", end="Present", mode="Remote"),
        Company(name="Contoso", start="Jan 2019", end="Mar 2022", mode="Hybrid"),
        Company(name="Bluefin Commerce", start="Jun 2016", end="Dec 2018", mode="Onsite")])
    client = demo(router, registry, short_ends(3, False))
    result = run(router, registry, jd=BIG_POST, profile=profile)
    assert result.status == "ok" and FILL not in client.kinds() and "tailor_revision" in client.kinds()


class LateFill(Counted):
    """The demo model, whose quick line fix answers late, fails or answers nothing usable (`how`)."""

    def __init__(self, inner, draft=None, how="late"):
        super().__init__(inner, draft)
        self.how = how

    async def generate_structured(self, **kwargs):
        if kwargs["schema_name"] == FILL:
            self.calls.append((FILL, kwargs["user"]))
            if self.how == "late":
                await asyncio.sleep(5)
            if self.how == "error":
                raise ProviderError("Anthropic API error 500: internal error")
            result = await self.inner.generate_structured(**kwargs)
            result.data = {"texts": [{"ref": "nothing", "candidates": []}]} if self.how == "unusable" else result.data
            return result
        return await super().generate_structured(**kwargs)


@pytest.mark.parametrize("how", ["late", "error", "unusable"])
def test_a_late_or_failed_quick_fix_falls_back_to_the_full_rewrite(router, registry, db, monkeypatch, how):
    monkeypatch.setattr(tailor, "QUICK_FIX_SECONDS", 0.3)
    client = LateFill(FakeClient(registry.get("demo-concise")), short_ends(3, True), how)
    router.overrides["demo-concise"] = client
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    assert required_short(result) == [] or how != "late"
    kinds = [call.kind for call in result.timing.calls]
    assert kinds == ["tailor_output", FILL, "tailor_revision"]
    assert result.timing.calls[1].result != "ok"


def test_plan_b_keeps_to_the_original_bullets(router, registry, db):
    """Plan B: the quick fix shows the original bullets of the jobs its texts are about (every job's for the summary)
    and says to say only what they support; the figures stay the draft's, and every job keeps its own title."""
    from .test_plan_b import JD as PLAN_B_POST
    from .test_plan_b import career

    profile = career(1)  # the demo's Plan B drafts of older jobs have weak bullets, which the full rewrite fixes

    def ends_short(data: dict) -> None:  # the summary ends short; no bullet ends on a "so ..." clause (polish)
        short_ends(0, True)(data)
        job = data["sections"]["experience"][0]
        job["bullets"] = [re.sub(r" so [^.]*", ", cutting rework", b) for b in job["bullets"]]

    client = demo(router, registry, ends_short)
    result = asyncio.run(tailor.run_tailor(router, db, profile=profile, profile_id=None, jd=PLAN_B_POST,
                                           model_id="demo-concise", save=False, plan="B"))
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL], (client.kinds(), result.error)
    user = fill_prompt(client)
    assert "Say only what the jobs' original bullets support." in user  # the summary draws on every job
    assert "<employer_bullets>" in user and profile.companies[0].bullets[0] in user
    assert required_short(result) == []
    for exp in result.resume.experience:
        assert exp.job_title == profile.companies[exp.company_index].job_title


def test_the_quick_fix_goes_through_the_same_notes_as_the_rewrite(router, registry, fault):
    """The fixed draft is built as the rewrite's is (first_draft_notes): a run's notes are the same kind either way."""
    client = demo(router, registry, short_ends(3, True))
    quick = run(router, registry)
    fault("short")
    demo(router, registry, short_ends(3, True))
    full = run(router, registry)
    assert FILL in client.kinds()

    def kinds(notes: list[str]) -> set[str]:
        return {note.split(":")[0].split(" ")[0] for note in notes}

    assert kinds(quick.notes) == kinds(full.notes)


# ------------------------------------------------------------------ 1b. the check never lets a version add a problem
def versions(monkeypatch, change, measured: bool = True) -> None:
    """The demo's quick line fix answers with each version changed by `change(ref, text, version)`: a new version, or
    None to keep the demo's own. With `measured`, a changed version that no longer ends near the end of its line is
    left out."""
    original = fake_client.fill_lines

    def answer(ctx: dict) -> dict:
        data = original(ctx)
        given = {item["ref"]: item["text"] for item in ctx["fill"]}
        for item in data["texts"]:
            bullet = item["ref"] != "summary"
            out = []
            for version in item["candidates"]:
                new = change(item["ref"], given[item["ref"]], version)
                if new is None:
                    out.append(version)
                    continue
                ending = rules.text_ending(new, "Letter", bullet)
                if not measured or ending.fill >= rules.FULL_LINE and len(ending.lines) <= (2 if bullet else 4):
                    out.append(new)
            item["candidates"] = (out or item["candidates"])[:3]
        return data

    monkeypatch.setattr(fake_client, "fill_lines", answer)


def weak_opener(data: dict) -> None:
    """The second bullet of the most recent job opens with "Used"."""
    job = data["sections"]["experience"][0]
    job["bullets"][1] = " ".join(["Used", *job["bullets"][1].split()[1:]])


def test_a_text_sent_with_a_polish_line_is_never_left_as_it_was(router, registry, monkeypatch):
    """3 bullets end short and one of them also opens with a weak verb: when no version of that bullet passes, the
    full rewrite runs (it names the weak verb, as before v57), never the draft kept with its weak, short bullet."""
    versions(monkeypatch, lambda ref, text, version: text if ref == "0.1" else None, measured=False)
    client = demo(router, registry, both(short_ends(3, False), weak_opener))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    assert "open with a weak verb" in client.revision()


def _with_words(words: str):
    """A version with `words` put in before its last word."""
    def change(_ref: str, _text: str, version: str) -> str:
        head, last = version.rstrip(".").rsplit(" ", 1)
        return f"{head} {words} {last}."
    return change


def _for_your_team(_ref: str, _text: str, version: str) -> str:
    return version.rstrip(".") + " for your team."


def _leveraging(_ref: str, _text: str, version: str) -> str:
    for old, new in (("Built", "Spearheaded"), (" using ", " leveraging "), (" with ", " leveraging "),
                     ("Led", "Spearheaded")):
        version = version.replace(old, new, 1)
    return version


@pytest.mark.parametrize("change", [_for_your_team, _leveraging, _with_words("the the")],
                         ids=["posting voice", "machine words", "a doubled word"])
def test_a_version_that_adds_a_problem_of_the_rewrite_is_never_used(router, registry, monkeypatch, change):
    """The quick fix runs only on a draft with no other problem; a version that adds one (the posting's voice,
    machine-sounding words, a doubled word) is not printed, and the full rewrite runs."""
    versions(monkeypatch, change)
    client = demo(router, registry, short_ends(3, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    final = result.resume
    assert not validate.posting_voice_problems(final) and not validate.repeated_word_problems(final)
    assert not any(word in validate.resume_text(final) for word in ("leveraging", "Spearheaded"))


def test_a_good_version_after_a_machine_sounding_one_is_used(router, registry, monkeypatch):
    original = fake_client.fill_lines

    def buzz_first(ctx: dict) -> dict:
        data = original(ctx)
        for item in data["texts"]:
            item["candidates"] = [_leveraging("", "", item["candidates"][0]), *item["candidates"]][:3]
        return data

    monkeypatch.setattr(fake_client, "fill_lines", buzz_first)
    client = demo(router, registry, short_ends(3, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL], client.kinds()
    assert not validate.plain_word_problems(result.resume, result.analysis)


def _thin(ref: str, text: str, _version: str) -> str | None:
    """The summary cut to about 34 words on 2 full lines: its figures and tools kept, plain small words left out."""
    if ref != "summary":
        return None
    words = text.split()
    while len(words) > 34:
        small = next((n for n, word in enumerate(words) if word.isalpha() and word.islower() and len(word) > 3),
                     None)
        if small is None:
            break
        del words[small]
    return " ".join(words)


def _long(ref: str, text: str, _version: str) -> str | None:
    """The summary run on to a fourth full line, over 60 words."""
    if ref != "summary":
        return None
    extra = [word for word in text.split() if word.isalpha() and word.islower() and len(word) > 3] * 3
    longer = text.rstrip(".") + ","
    for word in extra:
        longer += " " + word
        ending = rules.text_ending(longer + ".", "Letter", False)
        if len(ending.lines) == 4 and ending.fill >= 0.8 and validate.word_count(longer) > 60:
            break
    return longer + "."


@pytest.mark.parametrize("change", [_thin, _long], ids=["thin", "a fourth line"])
def test_a_summary_version_keeps_its_words_and_lines(router, registry, monkeypatch, change):
    """A summary version of 2 lines and about 34 words, or of 4 lines and over 60 words, is never used."""
    versions(monkeypatch, change)
    client = demo(router, registry, short_ends(0, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    words = validate.word_count(result.resume.summary)
    assert validate.SUMMARY_WORDS[0] <= words <= validate.SUMMARY_WORDS[1], result.resume.summary
    assert not validate.thin_text_problems(result.resume, "A", result.prompt_version)


def test_a_version_that_names_a_tool_its_job_could_not_have_used_is_never_used(router, registry, monkeypatch):
    def oldest_ends_short(data: dict) -> None:
        job = data["sections"]["experience"][-1]
        job["bullets"] = [ended_short(b) for b in job["bullets"]]

    versions(monkeypatch, _with_words("with LangChain"))
    client = demo(router, registry, oldest_ends_short)
    result = run(router, registry)
    assert result.status == "ok" and FILL in client.kinds() and "tailor_revision" in client.kinds(), client.kinds()
    assert not validate.era_problems(result.resume)


def test_the_summary_keeps_its_opening_title(router, registry, monkeypatch):
    """The summary's first words are the headline's title, word for word: a version that drops them is not used."""
    versions(monkeypatch, lambda ref, _text, version: version.replace(
        "Senior Data Engineer with", "Hands-on data platform builder with", 1) if ref == "summary" else None)
    client = demo(router, registry, short_ends(0, True))
    result = run(router, registry)
    assert result.status == "ok" and client.kinds() == ["tailor_output", FILL, "tailor_revision"], client.kinds()
    assert result.resume.summary.startswith(result.resume.headline.strip())
    assert "word for word" in prompts.fill_lines_system().split("The summary", 1)[1].split("\n", 1)[0]


def test_the_quick_rules_ban_machine_words():
    system = prompts.fill_lines_system()
    for banned in ("leveraged", "spearheaded", "improved operational efficiency", "-ing"):
        assert banned in system, banned


def test_a_skipped_polish_pass_is_not_shown_as_asked(router, registry, short_limit):
    """2 weak openings alone ask for a polish pass, which the time limit skips: the timing line names no reason."""
    def two_used(data: dict) -> None:
        job = data["sections"]["experience"][0]
        for n in (2, 3):
            job["bullets"][n] = "Used " + job["bullets"][n].split(" ", 1)[1]

    client = demo(router, registry, two_used)
    result = run(router, registry)
    assert client.kinds() == ["tailor_output"] and any(SKIPPED in note for note in result.notes), client.kinds()
    assert result.timing.rewrite == []


# ------------------------------------------------------------------ 2. a saved run is checked as before
GOLDEN_V56 = "c4f184c7daad9b50"  # computed on the code before prompt v57 (6bc0e02)


def saved_v56() -> TailorResult:
    resume = hand_built(2)
    analysis = JDAnalysis(target_role="Senior Backend Engineer", seniority="Senior", domain="E-commerce",
                          must_have_skills=["Go", "Airflow"], nice_to_have_skills=["Kafka"],
                          keywords=["Go", "Airflow", "AWS", "PostgreSQL"])
    return TailorResult(requested_model="demo-concise", prompt_version="v56", resume=resume, analysis=analysis,
                        page_target=1, style=own_design(None, "Letter"), spelling="us", metrics_mode="estimate",
                        jd=HEALTH_POST)


def test_a_saved_v56_run_is_checked_exactly_as_before():
    result = saved_v56()
    tailor.run_checks(result, HEALTH_POST)
    found = json.dumps([result.ats_warnings, [f.model_dump() for f in result.flags], result.coverage.model_dump()])
    assert hashlib.sha256(found.encode()).hexdigest()[:16] == GOLDEN_V56
    again = TailorResult.model_validate_json(result.model_dump_json())
    assert again.analysis.seniority == "Senior" and again.prompt_version == "v56"


def test_the_version_is_v57_and_gates_the_quick_fix():
    assert prompts.PROMPT_VERSION == "v57" and validate.QUICK_LINE_FIX == 57
    assert validate.quick_line_fix(None) and validate.quick_line_fix("v57")
    assert not validate.quick_line_fix("v56")


# ------------------------------------------------------------------ 3. the draft asks for less
def test_the_draft_no_longer_asks_for_the_certification_number_or_the_seniority():
    schema = strict_json_schema(TailorOutput)
    analysis = schema["properties"]["jd_analysis"]
    assert "seniority" not in analysis["properties"] and "seniority" not in analysis["required"]
    picks = schema["properties"]["certifications"]["items"]
    assert "candidate_index" not in picks["properties"]
    assert "candidate_index" not in json.dumps(schema)
    assert len(json.dumps(schema)) < 4200
    assert "6 short areas" in json.dumps(schema)  # the specialties stay at 6
    assert "career_plan" in schema["properties"]


def test_older_answers_and_results_still_load():
    pick = CertificationPick.model_validate({"name": "PMP", "issuer": "PMI", "candidate_index": 2})
    assert pick.candidate_index == 2 and CertificationPick(name="PMP").candidate_index == -1
    old = JDAnalysis.model_validate({"target_role": "Data Engineer", "seniority": "Mid", "domain": "Data",
                                     "must_have_skills": [], "nice_to_have_skills": [], "keywords": []})
    assert old.seniority == "Mid"
    new = JDAnalysis.model_validate({"target_role": "Data Engineer", "domain": "Data", "must_have_skills": [],
                                     "nice_to_have_skills": [], "keywords": []})
    assert new.seniority == ""


@pytest.mark.parametrize(("role", "level"), [
    ("Senior Data Engineer", "Senior"), ("Sr. Data Engineer", "Senior"), ("Staff Software Engineer", "Staff"),
    ("Junior Analyst", "Junior"), ("Software Engineer II", "II"), ("Lead AI Engineer", "Lead"),
    ("Data Engineer", ""), ("Principal Engineer", "Principal"), ("Software Engineer, Senior", "Senior"),
    ("Software Engineer (Senior)", "Senior"), ("Software Engineer - Senior", "Senior"),
    ("Senior/Staff Platform Engineer", "Senior"), ("Mid Level Developer", "Mid-level"),
    ("Entry Level Analyst", "Entry-level"), ("Mid-Level Developer", "Mid-level")])
def test_the_seniority_is_read_from_the_posts_title(role, level):
    assert validate.seniority_of(role) == level


def test_a_run_computes_its_seniority(router, registry):
    """A model that still sends a seniority (an older answer's shape) is not read: the app reads it from the title."""
    def guessed(data: dict) -> None:
        data["jd_analysis"]["seniority"] = "Mid-level"

    demo(router, registry, guessed)
    result = run(router, registry)
    assert result.status == "ok" and result.analysis.target_role.startswith("Senior")
    assert result.analysis.seniority == "Senior"


# ------------------------------------------------------------------ 4. measure
def test_the_timing_record_names_each_call_and_why_the_rewrite_ran(router, registry, db):
    db.set_settings({"cover_letter_model": "demo-concise"})
    demo(router, registry, short_ends(3, True))
    quick = run(router, registry, cover_letter=True)
    assert [call.kind for call in quick.timing.calls] == ["tailor_output", FILL, "cover_letter"]
    assert quick.timing.rewrite == ["short endings"]
    demo(router, registry, both(short_ends(3, True), replaced("Spark", "batch", skills=True)))
    full = run(router, registry)
    assert [call.kind for call in full.timing.calls] == ["tailor_output", "tailor_revision"]
    assert full.timing.rewrite == ["must-have", "short endings"]
    demo(router, registry)
    plain = run(router, registry)
    assert plain.timing.rewrite == []


def test_an_older_timing_record_still_loads():
    old = {"steps": [["AI", 1.0]], "letter_seconds": 0.0, "calls": [], "total_seconds": 1.0}
    assert TailorResult.model_validate({"requested_model": "x", "timing": old}).timing.rewrite == []


def test_the_timing_line_names_each_call_and_the_reason():
    page = (ROOT / "app" / "web" / "templates" / "tailor.html").read_text(encoding="utf-8")
    line = page[page.index("function timingLine"):page.index("function preview")]
    for label in ("draft", "quick line fix", "rewrite", "cover letter", "t.rewrite"):
        assert label in line, label


def test_settings_say_what_a_time_limit_of_0_adds():
    page = (ROOT / "app" / "web" / "templates" / "settings.html").read_text(encoding="utf-8")
    panel = page[page.index("<h2>Time limit</h2>"):page.index("<h2>Resume options</h2>")]
    assert "0 (no limit) also writes a whole extra shorter draft" in panel
    assert "about a minute and a half" in panel


def test_the_readme_names_the_quick_line_fix_and_the_timing_line():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "quick line fix" in readme and "timing line" in readme


def test_the_thinking_tokens_are_read_when_anthropic_reports_them():
    usage = SimpleNamespace(input_tokens=100, output_tokens=900, cache_creation_input_tokens=50,
                            cache_read_input_tokens=2000, output_tokens_details=SimpleNamespace(thinking_tokens=700))
    counted = cached_usage(usage)
    assert (counted.input_tokens, counted.output_tokens, counted.thinking_tokens) == (2150, 900, 700)
    assert (counted.cache_write_tokens, counted.cache_read_tokens) == (50, 2000)
    plain = cached_usage(SimpleNamespace(input_tokens=10, output_tokens=20))
    assert plain.thinking_tokens == 0 and plain.cache_read_tokens == 0


def test_a_call_records_its_cache_tokens(router, registry):
    out = generate.Outcome()
    from app.llm.base import Usage

    generate.add_call(out, "demo-concise", FILL, 1.0, Usage(10, 20, 5, cache_write_tokens=3, cache_read_tokens=4), "ok")
    assert out.calls[0]["cache_read"] == 4 and out.calls[0]["cache_write"] == 3
