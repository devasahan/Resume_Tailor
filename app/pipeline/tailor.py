"""The whole run for one model: prompt -> validate -> merge locked fields -> fit its pages -> checks -> save."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import re
import time
from collections import Counter
from datetime import date

from ..llm.base import CostCapError, LLMError
from ..llm.router import Router, keeps_settings
from ..llm.schema import strict_json_schema
from ..prompts import (
    PROMPT_VERSION,
    bullets_block,
    cover_system,
    cover_user,
    fill_lines_system,
    fill_user,
    line_targets,
    revise_user,
    tailor_system,
    tailor_user,
)
from ..render.pdf import remember_resume_pdf, resume_sheet
from ..schemas import (
    MAX_CERTIFICATIONS,
    AutoPick,
    CoverLetter,
    CoverLetterOut,
    FillLines,
    FitStyle,
    Flag,
    JDAnalysis,
    Profile,
    Resume,
    RunTiming,
    TailorOutput,
    TailorResult,
    TailorRevision,
)
from ..storage.db import Database
from ..timing import Steps
from . import languages, rules, spelling, tense, validate
from .facts import candidate_facts, is_current, unexpired_certifications
from .fit import (
    MAX_PAGES,
    OWN_LAYOUT,
    render_smallest,
    styles,
    trim_to_fit,
    try_styles,
)
from .generate import (
    Ask,
    GenerationFailed,
    Outcome,
    add_call,
    generate_validated,
    record_sent,
)
from .job_facts import light_spec
from .page_fit import (
    TWO_PAGES,
    Fitted,
    design_style,
    fit_new,
    job_relevance,
    measure,
    on_the_ladder,
    own_design,
    own_step,
    pages_word,
    plan_is_cached,
    plan_pages,
    plan_style,
    planned_removals,
    shortest_over_two,
)

log = logging.getLogger(__name__)

# Must-have JD terms missing from the summary and bullets (absent, or only listed) that justify the one rewrite
# pass. 1 means every required term is covered automatically; 2 roughly halves how often the rewrite runs.
MIN_UNCOVERED_FOR_RETRY = 1
# A draft that matches under 80% of the job post's keywords and must-haves (validate.KEYWORD_MATCH_AIM, the Tailor
# page's green chip) gets the rewrite pass, which names at most this many of the missing ones and asks for KEYWORD_AIM
# (prompt v51, the owner's choice)
MAX_KEYWORDS_NAMED = 12
KEYWORD_AIM = 0.85
# A summary over its lines (rules.MAX_SUMMARY_LINES) is named in the rewrite pass only along with other fixes while it
# is under this many lines; from this many on, it asks for the pass on its own. Since prompt v45 a summary may take 4
# lines, so one over them always asks for it.
STRONG_SUMMARY_LINES = 5
# The time limit for a resume (Settings, default 30 s): the AI calls must end this much earlier, leaving time for the
# layout, the checks and saving.
CHECKS_RESERVE_SECONDS = 4.0
# A draft that needed this many bullets removed to fit its page, beyond the one a filled one-page plan builds in
# (page_fit.planned_removals), is asked for once more, with the bullets left, but only with no time limit (a compare
# run, or Settings > Time limit 0): trimming is free and keeps the time limit.
MIN_REMOVED_FOR_SHORTER = 2
# A slow answer is waited for, never given up to save time (the owner: wait until it is tailored, and most resumes
# should come from the chosen model): a model gets SWITCH_AFTER_SECONDS before the next model in the chain (Settings >
# Fallback models) is tried, and the last model LAST_MODEL_SECONDS, a little longer than the connection itself waits
# for an answer (app/llm/openai_compat_client.py TIMEOUT). The time limit (Settings) never ends a draft: it decides
# only whether a polishing pass is started, and how much time is kept free for the cover letter.
SWITCH_AFTER_SECONDS = 120.0
LAST_MODEL_SECONDS = 250.0
# A resume waits at most this long for the cover letter written alongside it: it is then saved without the letter, with
# the note to press Add cover letter (which waits for its model as long as a resume does)
LETTER_WAIT_SECONDS = 120.0
# A resume asked for with its cover letter: the letter is written alongside the layout, once the resume text is final,
# and the AI calls for the resume leave as much of the time limit free as the last letter took with that model (its
# successful call, in this process), or LETTER_SECONDS_DEFAULT before the first one (a letter of 4 paragraphs and
# 280-360 words since prompt v48, about 90 words more than before).
LETTER_SECONDS_DEFAULT = 10.0
_LETTER_SECONDS: dict[str, float] = {}
# The PDF is made once the letter's request is on its way (in a thread, which would slow the letter's preparation down,
# and the letter takes longer), waiting at most this long for it
LETTER_START_SECONDS = 1.0
LETTER_NOTES = ("Cover letter failed", "Cover letter not written")  # how a note about a missing letter starts


def jd_hash(jd: str) -> str:
    return hashlib.sha256(jd.strip().encode("utf-8")).hexdigest()[:16]


def _absorb(total: Outcome, other: Outcome) -> None:
    total.input_tokens += other.input_tokens
    total.output_tokens += other.output_tokens
    total.cost_usd += other.cost_usd
    total.attempts += other.attempts
    total.retries += other.retries
    total.calls += other.calls


def _stopped(out: Outcome, router: Router, kind: str, system: str, user: str) -> None:
    """A step stopped from outside (at the time limit, or its job ended): the call on its way, if any, had sent its
    whole prompt, which the provider bills, so it counts in the cost, and in the timing record as stopped, under the
    model that was asked and for the time it ran (Outcome.asking). Stopped during a pause between rounds of busy
    answers, nothing was on its way and nothing is counted."""
    if not out.on_its_way():
        return
    sent = record_sent(out, router, out.asking, system, user)
    add_call(out, out.asking, kind, max(0.0, time.perf_counter() - out.asking_since), sent, "stopped")


def draft_text(resume: Resume) -> str:
    """The editable sections of a draft as plain text, so a fix request can show the model what to revise: the
    specialties as the line under the name shows them ('LLM Agents & RAG | Healthcare'). Bullets are numbered from 0
    within each employer: a fix names the bullets it changes by these numbers."""
    lines = [f"Headline: {resume.headline}", f"Specialties: {' | '.join(resume.specialties) or '(none)'}",
             f"Summary: {resume.summary}", "Skills:"]
    lines += [f"- {g.category}: {', '.join(g.skills)}" for g in resume.skills]
    for exp in resume.experience:
        company = resume.profile.companies[exp.company_index].name
        lines.append(f"company_index {exp.company_index} ({company}): {exp.job_title}")
        lines += [f"[{index}] {b}" for index, b in enumerate(exp.bullets)]
    return "\n".join(lines)


def recent_job_words(resume: Resume) -> str:
    """How the rewrite pass names the most recent job (validate.current_job: the one marked current, else the first):
    'Northwind Labs, the most recent job', or 'the most recent job' for a resume without one."""
    job = validate.current_job(resume)
    return (f"{resume.profile.companies[job.company_index].name}, the most recent job" if job is not None
            else "the most recent job")


def coverage_feedback(resume: Resume, analysis: JDAnalysis) -> str | None:
    """Rewrite instructions when must-have JD terms are not shown in the summary or a bullet, else None. Each goes in
    the most recent company's bullets first (prompt v55: recent_job_words) when that job's dates allow it (a tool only
    from the year it was in common use: the job may have ended before it was), or in the summary for a broad area or
    for one no job's dates allow, and at an older job only when that job's own work used it."""
    absent, listed_only = validate.unshown_must_haves(resume, analysis)
    if len(absent) + len(listed_only) < MIN_UNCOVERED_FOR_RETRY:
        return None
    parts = []
    if absent:
        parts.append("These must-have phrases from the job description are not in the summary or any bullet yet: "
                     + ", ".join(f'"{t}"' for t in absent) + ".")
    if listed_only:
        parts.append("These are only listed (in the skills, headline, titles or certifications) but not shown in the "
                     "summary or a bullet: " + ", ".join(f'"{t}"' for t in listed_only) + ".")
    return " ".join(parts) + (
        f" Put each one in word for word, in one existing bullet of {recent_job_words(resume)}, when its dates allow "
        "it (a tool only from the year it was in common use), as part of the work that bullet describes, or in the "
        "summary for a broad area or for one no job's dates allow; at an older job only when that job's own work "
        "used it (a soft skill such as \"stakeholder management\" goes in the summary or in a bullet about that "
        "work, never as a closing \"with stakeholders\" phrase), replacing weaker words so each bullet still fills "
        "one or two full lines and the summary keeps "
        f"{validate.SUMMARY_AIM} words. Do not add or remove bullets: each employer keeps exactly the number given in "
        "<employers>. Use at most two of these phrases per bullet, never as a list."
    )


def keyword_fix_terms(resume: Resume, analysis: JDAnalysis, names: list[str]) -> list[str]:
    """The keywords the rewrite pass names when the draft matches under 80% of the job post's keywords and
    must-haves (validate.keyword_gaps, prompt v51): those found nowhere in it, never a certification (`names`), and
    not a must-have that coverage_feedback names already. At most MAX_KEYWORDS_NAMED."""
    absent, listed_only = validate.unshown_must_haves(resume, analysis)
    named = {term.lower() for term in absent} if len(absent) + len(listed_only) >= MIN_UNCOVERED_FOR_RETRY else set()
    return [term for term in validate.keyword_gaps(resume, analysis, names)
            if term.lower() not in named][:MAX_KEYWORDS_NAMED]


def keyword_feedback(resume: Resume, analysis: JDAnalysis, names: list[str],
                     terms: list[str] | None = None) -> str | None:
    """Rewrite instructions when the draft matches under 80% of the job post's keywords (the owner: the AI rewrites
    then), naming the missing ones (keyword_fix_terms, or `terms` when already found), else None. Each is worked in
    only where the candidate's work plausibly used it, the most recent company's bullets first (prompt v55:
    recent_job_words; an older job only for its own work), never stuffed, never a certification, never a copied
    sentence."""
    terms = keyword_fix_terms(resume, analysis, names) if terms is None else terms
    if not terms:
        return None
    score = validate.keyword_coverage(resume, analysis).score
    return (
        f"The resume shows only {round(score * 100)}% of the job post's keywords; aim for "
        f"{round(KEYWORD_AIM * 100)}% or more. These keywords are not anywhere in it yet: "
        + ", ".join(f'"{term}"' for term in terms) + ". Work in each one that the candidate's work plausibly used, "
        f"once, where it fits naturally: a tool or method in a bullet of {recent_job_words(resume)}, about the work "
        "that used it (at an older job only when that job's own work used it), or in its skills row in place of a "
        "less related item (through skill_changes); a broader area in the summary. Leave out any "
        "that the candidate's jobs could not have used. Never add a certification, never copy a sentence or a run of "
        "four words from the job description, and never list keywords in a bullet or repeat one to raise the count. "
        f"Keep each bullet to one or two full lines, the summary {validate.SUMMARY_AIM} words, and the number of "
        "bullets per employer given in <employers>."
    )


def make_pdf(resume: Resume, style: FitStyle, document: str = "Resume") -> tuple[bytes, int]:
    """The fitted resume's PDF and its pages, made in a thread while the cover letter is written (the slow part of the
    layout: the fitting itself only measures)."""
    return resume_sheet(resume, style, document).finish()


def reviewer_warnings(resume: Resume, style: FitStyle | None = None, analysis: JDAnalysis | None = None,
                      prompt_version: str | None = None) -> list[str]:
    """The one-page rules (rules.py) a resume still breaks, for the admin: after a hand edit too, whose words are never
    changed for the person, and after a run whose rewrite pass was skipped or left a bullet in the present tense
    (validate.tense_slips). Lines are measured at the run's own `style` (the design's sizes on Letter when not given);
    a posting term in `analysis` keeps its number word, as fix_numbers keeps it. Each rule is the one of the prompt
    the run was made with (`prompt_version`, None: the current one), so a saved run's notes stay as they were: the
    summary is 45-60 words in at most 4 lines since prompt v45 and 30-40 words in 2-3 lines before it (its 3 sentences
    said as prompt v52 asks them since then, as v45 asked them before), every bullet is in the past tense since
    prompt v46, while a run made before wrote its current job in the present, and a bullet of 3 lines is asked for in
    one or two full lines since prompt v56, in 15-22 words before it."""
    style = style or design_style("Letter")
    warnings = []
    weak = rules.weak_openers(resume)
    if weak:
        warnings.append("Bullets that open with a weak verb: " + "; ".join(f"'{b[:60]}...'" for b in weak[:4])
                        + ". Start each with a strong verb that says what was built, changed or decided.")
    slips = validate.tense_slips(resume, prompt_version)
    if slips:
        named = "; ".join(f"'{b[:60]}...' ({company})" for company, b, _current in slips[:6])
        if validate.past_at_every_job(prompt_version):
            warnings.append(f"Bullets not in the past tense: {named}. Write every bullet in the past tense (\"Built\", "
                            "\"Led\"), the current job's too.")
        else:
            warnings.append(f"Bullets not in their job's tense: {named}. Write the current job's bullets in the "
                            "present tense (\"Build\", \"Lead\") and the others in the past (\"Built\", \"Led\").")
    long, summary_lines = rules.long_text(resume, style.paper, style, prompt_version)
    if long:  # since prompt v56 a bullet fills one or two full lines; a run made before kept 15-22 words
        aim = "one or two full lines" if validate.full_lines(prompt_version) else "15-22 words (1-2 lines)"
        warnings.append(f"{len(long)} bullet(s) run to 3 lines: aim for {aim} each.")
    if summary_lines:
        fewest, most, _thin = validate.summary_aim(prompt_version)
        aim = ("at most 4 lines, {}-{} words (the role and its years, the post's must-haves as hands-on work, the "
               "strongest figure)" if validate.stronger_summary(prompt_version) else
               "at most 4 lines, {}-{} words (the role, the current job's result, one more result)"
               if validate.fuller_summary(prompt_version) else
               "2-3 lines, {}-{} words (experience, current focus, one result)").format(fewest, most)
        warnings.append(f"The summary takes {summary_lines} lines ({validate.word_count(resume.summary)} words): aim "
                        f"for {aim}.")
    praise = rules.self_praise(resume.summary)
    if praise:
        warnings.append("The summary praises the candidate (" + "; ".join(f"'{s.strip()[:60]}'" for s in praise[:2])
                        + "): show it in the bullets instead.")
    for company, bullets in rules.so_endings(resume):
        warnings.append(f"{company}: {len(bullets)} bullets end with \"so ...\": vary how their results are said.")
    written = rules.number_words(resume, analysis)
    if written:
        warnings.append("Numbers written as words or in another format: " + "; ".join(f"'{t[:60]}...'" for t in
                                                                                     written[:3])
                        + ". Write every number as a numeral (7 schools, under 5 days), the same way throughout.")
    return warnings


def first_draft_notes(notes: list[str], draft: Resume, fixed: Resume,
                      written: dict[int, str] | None = None) -> list[str]:
    """The first draft's notes that stay after the rewrite pass: one about a corrected job title, the headline or the
    summary, while that text stays as it was, and one about a job's bullets put in the past tense while the rewrite
    changed none of that job's bullets (build() then finds nothing more to change there, so it is never noted twice).
    A job title stays as it was only when the revision wrote no other one (`written`: each job's title as the revision
    left it, before build(), by company_index): one it wrote anew that build() brings back to the same title has
    build()'s own notes, which say where it came from ('AI Engineer II' to 'Machine Learning Engineer II', never also
    the first draft's 'AI Engineer' to 'Machine Learning Engineer'). Other notes about bullets (a closing teamwork
    clause) go, as the rewrite may have replaced those bullets: build() notes what it changes in the fixed draft. A
    note of skills cut for room ('Skills: kept each row to one line, so left out ...') stays while the revision brought
    in no skill the first draft did not keep: those skills are still out, and build() has nothing to cut again. A note
    of a skill moved to another row ('Skills: moved Databricks to the Practices row, ...') stays while the revision
    changed no skill, and so does a note of AI coding tools added to a row ('Skills: added Claude Code, as
    the bullets ...', rules.add_ai_coding_tools: build() finds them listed now, and adds none again). The note of the
    post's people left out of the skills ('Skills: left out the people the post asks you to work with: ...') always
    stays, whatever skills the revision changed: rules.shape_skills takes them out of every draft, so they are still
    out, and build() finds none in the revision to name again (it starts from the skills the first draft kept).
    A note of phrases the bullets show ('Skills: left out phrases the bullets already show: ...') keeps the phrases
    the fixed draft's summary or bullets still show and its skills do not list (rules.phrases_still_shown): they are
    still out of the skills, and build() no longer sees them. The notes of qualities and certifications that no bullet
    shows go with the bullets. A note of specialties left out ('Specialties: left out ...') stays while the revision
    brought in no specialty the first draft did not keep: those are still out, and build() reads only what it kept. A
    note of specialties added from the post ('Specialties: added ...', rules.fill_specialties, prompt v56) stays while
    the revision kept the line as the first draft left it: build() finds it full, and adds none again."""
    pairs = [(draft.profile.companies[a.company_index].name, a, b) for a, b in zip(draft.experience, fixed.experience)]

    def left_as_shown(exp) -> bool:  # the revision left its title as shown, or wrote it the same as build() reads it
        title = validate.clean_text((written or {}).get(exp.company_index, exp.job_title))
        return spelling.us_text(title) == spelling.us_text(exp.job_title)

    titles = {name for name, a, b in pairs if a.job_title == b.job_title and left_as_shown(a)}
    # by name, so a job is kept only while every job of that name kept its bullets
    tensed = {name for name, _a, _b in pairs} - {name for name, a, b in pairs if a.bullets != b.bullets}
    fields = {field.title() for field in ("headline", "summary") if getattr(fixed, field) == getattr(draft, field)}
    # the revision starts from the first draft's skills as build() kept them (apply_revision): while it brings in no
    # skill the first draft did not keep, the ones cut for room are still out, and only the first draft's notes name
    # them ('Skills: kept each row to one line, so left out ...', 'Skills: kept 27 items, so left out ...'); while it
    # changes no skill, a skill moved to another row is still there ('Skills: moved Databricks to the Practices row')
    before, after = ({item.lower() for group in resume.skills for item in group.skills} for resume in (draft, fixed))
    room, same = after <= before, after == before  # once, not for each note
    specialties = {item.lower() for item in fixed.specialties} <= {item.lower() for item in draft.specialties}
    same_line = [item.lower() for item in fixed.specialties] == [item.lower() for item in draft.specialties]
    kept = []
    for note in notes:
        head, _colon, rest = note.partition(": ")
        if (head in fields or (head in titles and rest.startswith(validate.TITLE_NOTE))
                or (head in tensed and validate.TENSE_NOTE.match(rest))
                or (head == "Skills" and ((room and rest.startswith("kept "))
                                          or (same and rest.startswith(("moved ", "added ")))
                                          or rest.startswith("left out the people ")))  # always still out
                or (specialties and note.startswith(rules.SPECIALTIES_NOTE))
                or (same_line and note.startswith(rules.SPECIALTIES_ADDED_NOTE))):
            kept.append(note)
        elif note.startswith(rules.PHRASES_NOTE):  # the phrases the fixed draft still shows, or none
            still = rules.phrases_still_shown(note, fixed)
            if still:
                kept.append(still)
    return kept


def _possessive(name: str) -> str:
    """"Northwind Labs'" and "Contoso's": an employer's name before what belongs to it."""
    return f"{name}'" if name.endswith("s") else f"{name}'s"


def _either(language: str) -> str:
    """' (either one)' after languages any one of which will do ('C or C++', languages.either), else ''."""
    return " (either one)" if " or " in language else ""


def language_fix(company: str, language: str | None, analysis: JDAnalysis | None) -> str:
    """The rewrite pass's line for a current job that does not name the job post's language (validate.missing_language:
    `language` None when the post names none, 'C or C++' when either will do)."""
    if language:
        return (f"Name {language}{_either(language)} in one of {_possessive(company)} bullets, where the work used it: "
                "the job post asks for it most (BULLETS rule). Change only that bullet's words, keeping its length, "
                "its result and the must-have phrases it shows.")
    return (f"{company}, the current job, names no programming language: name the one this work is usually built in "
            f"({languages.usual_language(analysis) or 'Python'}, unless its notes name another) in one of its bullets, "
            "where the work used it (BULLETS rule), keeping that bullet's length, its result and the must-have "
            "phrases it shows.")


def language_warning(company: str, language: str | None, analysis: JDAnalysis | None) -> str:
    """The admin's note for a final resume whose current job still does not name the job post's language."""
    if language:
        return (f"{company}, the current job, does not name {language}{_either(language)}, the programming language "
                "the job post asks for most. Recruiters and an ATS look for it in your current work: name it in the "
                "bullet where you used it.")
    return (f"{company}, the current job, names no programming language. Name the one you built this work in (for "
            f"example {languages.usual_language(analysis) or 'Python'}) in one of its bullets.")


def few_figures_fix(company: str, count: int) -> str:
    """The rewrite pass's line for a most recent job with fewer than 2 bullets with a figure
    (validate.few_figure_bullets, prompt v55, estimate mode): one plain line, never a reason on its own to run past the
    time limit."""
    has = "no bullet" if count == 0 else f"only {count} bullet"
    return (f"{company}, the most recent job, has {has} with a figure: it needs 2 or 3 (METRICS rule). Give its first "
            "bullet its size and its result, and 1 or 2 more of its bullets one figure each (users or runs per day, "
            "tests run and regressions caught, a cost saved), the candidate's own numbers first.")


# Texts that end short (rules.short_endings, prompt v56): the summary, or this many bullets, ask for the rewrite pass
# even past the time limit; fewer bullets are polish, named only along with other fixes (and then the limit stays)
SHORT_BULLETS_REQUIRED = 3
# The quick line fix (prompt v57, item 19: faster without a weaker resume). A draft whose only problems are texts that
# end short, and certification names in them, no longer gets the full rewrite pass (the whole rulebook again, at the
# model's own effort): only those texts are sent, with their own short rules (fill_lines_system.md), at low effort
# (job_facts.light_spec) and with an answer of at most QUICK_FIX_MAX_TOKENS, thinking included, asking for 2 or 3
# versions of each. Code keeps the first version that passes every check (refine's passes). It runs past the time limit
# as the rewrite it replaces did, but is waited for at most QUICK_FIX_SECONDS: an answer that is late, fails or leaves
# a text that asked for it unfixed gets the full rewrite pass instead, as before (Ask.fallback).
QUICK_FIX_SECONDS = 30.0
QUICK_FIX_MAX_TOKENS = 8000
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
_LINES = ("no line", "one line", "two lines", "three lines", "four lines", "five lines")


def short_ending_fix(ending: rules.Ending, resume: Resume) -> str:
    """The rewrite pass's line for a text that ends short (rules.short_endings, prompt v56): the bullet as the draft
    numbers it ('Northwind Labs bullet [3]'; 'company_index 1 (Northwind Labs) bullet [0]' for an employer listed twice,
    a promotion) or the summary, the line it ends on and how full that line is, and about how many words to add (for a
    bullet, more of the how or the result) or to cut so it ends one line sooner ('... ends its second line at 35% of
    the line: add about 6 words (more of the how or the result) or cut about 4 so it ends on one line.'). The summary
    keeps its 3 sentences, 4 lines at most and its 45-60 words (validate.SUMMARY_WORDS) on its three full lines
    (rules.SUMMARY_FULL_LINES): it is told to add words only to fill its third line and within 60 words, never a
    fourth, and to cut only from a fourth line down to three and to 45 words at least; else to end on three full
    lines."""
    count = len(ending.lines)
    line = _ORDINALS[count - 1] if 0 < count <= len(_ORDINALS) else f"{count}th"
    sooner = _LINES[count - 1] if count <= len(_LINES) else f"{count - 1} lines"
    gap = f"ends its {line} line at {round(ending.fill * 100)}% of the line:"
    if ending.company_index is None:
        words, (fewest, most) = validate.word_count(resume.summary), validate.SUMMARY_WORDS
        full = rules.SUMMARY_FULL_LINES
        asks = ([f"add about {ending.add} words"] if count == full and words + ending.add <= most else []) + (
            [f"cut about {ending.cut} so it ends on {sooner}"] if count > full and words - ending.cut >= fewest else [])
        ask = " or ".join(asks) or f"rewrite it so it ends on {_LINES[full].split()[0]} full lines"
        return f"The summary {gap} {ask}, keeping its 3 sentences and {rules.MAX_SUMMARY_LINES} lines at most."
    names = [company.name for company in resume.profile.companies]
    name = names[ending.company_index]
    where = f"company_index {ending.company_index} ({name})" if names.count(name) > 1 else name  # as the draft says
    text = f"{where} bullet [{ending.index}] {gap} add about {ending.add} words (more of the how or the result)"
    if count > 1:
        return f"{text} or cut about {ending.cut} so it ends on {sooner}."
    return f"{text} so it fills the line."


_REF_MARK = re.compile(r"^\s*\[[^\]]*\]\s*")  # a ref the model wrote before a text or a version ('[0.3] ')


def _text_at(resume: Resume, company_index: int | None, index: int | None) -> str:
    """The summary (`company_index` None), or the bullet at `index` of the job at `company_index`."""
    if company_index is None:
        return resume.summary
    return next(exp.bullets[index] for exp in resume.experience if exp.company_index == company_index)


def _with_text(resume: Resume, company_index: int | None, index: int | None, text: str) -> Resume:
    """A copy of the resume with the summary (`company_index` None), or one bullet, replaced by `text`."""
    probe = resume.model_copy(deep=True)
    if company_index is None:
        probe.summary = text
    else:
        exp = next(exp for exp in probe.experience if exp.company_index == company_index)
        exp.bullets[index] = text
    return probe


def polish_fixes(resume: Resume, analysis: JDAnalysis, paper: str,
                 style: FitStyle | None = None) -> dict[str, list[str]] | None:
    """The quick line fix's lines for the polish the rewrite pass would name along with it (reviewer_feedback with a
    fix round asked): each by the text it is about ('summary', or 'company_index.index' for a bullet), or None when
    one is about no single text the quick fix can send (a bullet of 3 lines, a summary over its lines) or asks for
    more than an edit that keeps the text's figures and claims can give (a summary that names too few of the post's
    must-haves or none of the bullets' figures, rules.summary_strength): the full rewrite names those. Each line is
    checked in the versions too (the quick fix's passes). Lines are measured at the design's sizes on `paper`, or at
    the run's own `style` (a Plan B run in the person's own design)."""
    long, summary_lines = rules.long_text(resume, paper, style)
    if long or summary_lines or rules.summary_strength(resume, analysis):
        return None
    refs = {bullet: f"{exp.company_index}.{index}" for exp in resume.experience
            for index, bullet in enumerate(exp.bullets)}
    found: dict[str, list[str]] = {}

    def add(ref: str, line: str) -> None:
        found.setdefault(ref, []).append(line)

    for bullet in rules.weak_openers(resume):
        add(refs[bullet], "It opens with a weak verb: open it with a strong, specific verb in the past tense.")
    for _company, bullet, _current in validate.tense_slips(resume):
        add(refs[bullet], "It is not in the past tense: write it in the past tense, changing only the verbs.")
    for _company, bullets in rules.so_endings(resume):
        for bullet in bullets:
            add(refs[bullet], "Its job has more than one bullet that ends with a \"so ...\" clause: say its result "
                              "another way (lead with it, or join it with \"cutting\", \"saving\" or \"to\").")
    if rules.self_praise(resume.summary):
        add("summary", "It praises the candidate: say what was done instead.")
    if rules.summary_skill_list(resume):
        add("summary", "It lists skills again: name the tools only inside what was built or done.")
    return found


def summary_strength_fix(named: list[str], more: list[str], no_figure: bool) -> str:
    """The rewrite pass's line for a summary that is weak for the post (rules.summary_strength, prompt v52): it names
    fewer than 3 of the post's must-haves that the bullets show (`named`; `more`: the others the bullets show, the
    first 3 named as examples), or no figure while the bullets give some (`no_figure`); then what the SUMMARY rule's
    sentences 2 and 3 ask, in the summary's words and lines."""
    few = len(named) < min(rules.MIN_SUMMARY_MUST_HAVES, len(named) + len(more))
    lacks = []
    if few:
        lacks.append(f"names only {len(named)} of the job post's must-haves that the bullets show ({', '.join(named)})"
                     if named else "names none of the job post's must-haves that the bullets show")
    if no_figure:
        lacks.append("gives no figure, though the bullets give some")
    example = f" (for example {', '.join(more[:3])})" if few and more else ""
    return (f"The summary {' and '.join(lacks)}. Rewrite it as the SUMMARY rule asks, in 3 sentences of "
            f"{validate.SUMMARY_AIM} words ({rules.MAX_SUMMARY_LINES} lines at most): the second shows the post's "
            f"must-haves word for word as hands-on work{example}; the third repeats the strongest figure a bullet "
            "gives, exactly, with what changed.")


def analysis_terms(analysis: JDAnalysis) -> str:
    """Stand-in for the JD text when it is no longer available (after a manual edit)."""
    return " ".join(
        [analysis.target_role, *analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords,
         *analysis.key_responsibilities]
    )


SPELLING_NAMES = {"us": "American", "eu": "British"}


def resume_checks(result: TailorResult, jd_text: str) -> dict:
    """The checks of run_checks that read only the resume (and the job post, the person's hints and notes): computed
    while the cover letter is written, once the resume's text is final, then given to run_checks, which puts every
    warning and flag in its place as before."""
    assert result.resume is not None and result.analysis is not None
    resume, analysis = result.resume, result.analysis
    # the person's project notes, as the model read them (Plan B: and each job's title and original bullets)
    own = validate.project_notes(resume.profile, result.plan)
    allowed = f"{result.hints}\n{result.facts}"
    names = certification_names_of(result, jd_text)
    # the language the owner's rule has the current job name (the post's, or the usual one when it names none):
    # flagged for the person to confirm unless their hints or notes name it
    backing = f"{result.hints}\n{own}"
    language = validate.rule_language(resume, analysis, jd_text, backing) if result.page_target else None
    return {
        "coverage": validate.keyword_coverage(resume, analysis),
        "lint": validate.ats_lint(resume, result.page_target, result.prompt_version, result.plan),
        "era": validate.era_problems(resume, result.plan),
        "copied": validate.copied_posting_spans(resume, jd_text, analysis),
        "phrases": validate.skill_phrase_problems(resume),
        "plain": validate.plain_word_problems(resume, analysis),
        "weak": validate.weak_bullets(resume, result.plan),
        "reviewer": (reviewer_warnings(resume, result.style, analysis, result.prompt_version)
                     if result.page_target else []),
        "missing": validate.missing_language(resume, analysis, jd_text) if result.page_target else None,
        "openers": (validate.first_bullet_problems(resume, result.plan, result.prompt_version)
                    if result.metrics_mode == "estimate" else []),
        "unshown": validate.unshown_must_haves(resume, analysis),
        # a figure the notes give whole is theirs
        "flags": validate.claim_flags(resume, jd_text, allowed, own, result.plan, result.prompt_version),
        "certifications": validate.certification_mentions(resume, names),
        "posting": posting_flags(result, backing, language),
        # a figure the person gave is theirs to use: it never counts toward the density (since prompt v55 in either
        # mode, before it in hints-only mode only)
        "dense": validate.metric_density_problems(
            resume, f"{result.hints}\n{own}" if result.metrics_mode == "hints_only"
            or validate.made_since(result.prompt_version, validate.RECENT_FIRST) else "", result.prompt_version),
        "rounded": validate.figure_style_problems(resume, allowed, own),
    }


def certification_names_of(result: TailorResult, jd_text: str) -> list[str]:
    """The names a run's checks keep out of the text: the rows of a run made before layout 3 with Settings >
    Certifications section on, or the job post's certifications the model listed (every new run, and such a run made
    with it off), the person's own and the job post's credential abbreviations (CISSP, PMP) in `jd_text`."""
    assert result.resume is not None
    return ([row.name for row in result.certifications] + result.posting_certifications
            + [cert.name for cert in result.resume.profile.certifications]
            + validate.credential_abbreviations(jd_text))


def posting_flags(result: TailorResult, backing: str, language: str | None) -> list[Flag]:
    """The notes on what was added to match the job post: Plan A's must-haves the hints do not back
    (validate.posting_match_flags); in Plan B, the post's terms each bullet names that its job's original bullets and
    notes do not (validate.added_tool_flags), and the summary's must-haves as in Plan A."""
    assert result.resume is not None and result.analysis is not None
    flags = validate.posting_match_flags(result.resume, result.analysis, backing, language)
    if result.plan != "B":
        return flags
    # besides the post's terms: the resume's skills and the tools the app knows by name (Plan B's bullets name the
    # 1-3 tools the work needed, also ones the post does not name)
    tools = [*(skill for group in result.resume.skills for skill in group.skills), *rules.OFFICIAL_NAMES,
             *validate.AI_TOOLS, *validate.COMMON_YEAR, *validate.KNOWN_TOOLS]
    return (validate.added_tool_flags(result.resume, result.analysis, result.hints, language, tools)
            + [flag for flag in flags if not flag.section.startswith("experience:")])


# The Tailor page's "Check before you send" list (prompt v54, every account): at most this many terms the job asks for
# that the resume does not show. Since prompt v55 (the owner: "write it in, no marks") it lists nothing else: the notes
# on what was added to match the post (posting_flags) stay in the run's own flags, shown nowhere
CHECK_MISSING = 12


def check_lists(result: TailorResult) -> dict[str, list]:
    """The Tailor page's "Check before you send" list for a run, new or saved (for every account): `missing`, what the
    job asks for that the resume never names, its must-haves first (the coverage's missing ones) and then its
    nice-to-have skills (read as the coverage reads a term, validate.mentions), never a certification
    (certification_names_of, from the analysis's terms when the run was saved without its post), each once in any
    letter case or plural, at most CHECK_MISSING. Nothing else of the run's notes, and no list of what was added to
    match the post (prompt v55, also for a run saved before). A run without a resume or an analysis (an older or a
    failed run): an empty list."""
    resume, analysis = result.resume, result.analysis
    if resume is None or analysis is None:
        return {"missing": []}
    # the post's credential abbreviations from the analysis when the run was saved without its post, as run_checks
    # reads them (main.py)
    names = certification_names_of(result, result.jd or analysis_terms(analysis))
    text = validate.resume_text(resume)
    must = {" ".join(term.split()).casefold() for term in analysis.must_have_skills}
    wanted = [term for term in result.coverage.missing if " ".join(term.split()).casefold() in must]
    wanted += [term for term in analysis.nice_to_have_skills if not validate.mentions(text, term)]
    missing: list[str] = []
    for term in (" ".join(term.split()) for term in wanted):
        if (term and not validate.names_certification(term, names)
                and not any(validate.mentions(term, kept) and validate.mentions(kept, term) for kept in missing)):
            missing.append(term)
    return {"missing": missing[:CHECK_MISSING]}


def run_checks(result: TailorResult, jd_text: str, checked: dict | None = None) -> None:
    """(Re)compute coverage, ATS warnings and claim flags from the current resume text. A run saved before the
    one-page rule (page_target 0, prompt v36) keeps that prompt's limits and gets no one-page warnings, nor the notes on
    the job post's language at the current job (prompt v39: a warning while it is missing, a flag to confirm it); a run
    made before the fuller skills rows (prompt v43) keeps its own aim for the number of skills. A cover letter is read
    as well: its wording (what sounds machine-written, and what sounds unsure, each in a warning of its own), its
    percentages, its dashes, its spelling, and its figures, which are the person's own when their hints, the computed
    facts or their project notes give them. `checked`: resume_checks of this same resume text, already computed (while
    the letter was written); None computes them here."""
    assert result.resume is not None and result.analysis is not None
    done = checked if checked is not None else resume_checks(result, jd_text)
    result.coverage = done["coverage"]
    result.ats_warnings = list(done["lint"])
    result.ats_warnings += done["era"]
    copied = done["copied"]
    if copied:
        result.ats_warnings.append("Copied word for word from the job description: " + "; ".join(copied[:6])
                                   + ". Keep the keywords, but say the rest in your own words.")
    phrases = done["phrases"]
    if phrases:
        result.ats_warnings.append("Skills written as phrases, not keywords: " + ", ".join(phrases[:6])
                                   + ". List the keyword itself (for example SQL, AWS).")
    plain = done["plain"]
    if plain:
        result.ats_warnings.append("Wording that can sound machine-written: " + "; ".join(plain[:6])
                                   + ". Plain words read as your own.")
    weak = done["weak"]
    if weak:
        result.ats_warnings.append("Bullets that do not say how the work was done or what changed: "
                                   + validate.weak_bullet_list(weak) + ". Recruiters look for the tool and the result.")
    if result.page_target:
        result.ats_warnings += done["reviewer"]
        missing = done["missing"]
        if missing:
            result.ats_warnings.append(language_warning(*missing, result.analysis))
    letter_plain = validate.cover_plain_problems(result.cover_letter, result.analysis) if result.cover_letter else []
    if letter_plain:
        result.ats_warnings.append("Cover letter wording that can sound machine-written: " + "; ".join(letter_plain[:6])
                                   + ". Plain words read as your own.")
    # what the hedge fix left in an AI-written letter, or the person typed: 'I hope', 'strong communication skills';
    # but not a word the note above shows already ('results-driven' is in both lists): each word is named once
    unsure = [item for item in (rules.weak_letter_wording(result.cover_letter) if result.cover_letter else [])
              if item not in letter_plain[:6]]  # a 7th, which the note above leaves out, stays here
    if unsure:
        result.ats_warnings.append("Cover letter wording that sounds unsure, or praise a reader cannot check: "
                                   + "; ".join(unsure[:6]) + ". Say plainly what you did and what you will do.")
    unbased = validate.unbased_percentage_problems(result.resume, result.cover_letter, jd_text)
    if unbased:
        result.ats_warnings.append(
            "Percentages without their base: " + "; ".join(unbased[:6]) + ". A recruiter asks 'of what?': add the "
            "amount or the values before and after in words, for example 'by 17.8%, or $41,000 a year', or give the "
            "real numbers alone ('cut queue time from 41 to 32 seconds')."
        )
    mismatched = validate.base_mismatch_problems(result.resume, result.cover_letter)
    if mismatched:
        result.ats_warnings.append(
            "Percentages that do not match their base: " + "; ".join(mismatched[:6]) + ". Check the numbers: from 41 "
            "to 32 is 22%."
        )
    dashes = validate.dash_problems(result.resume, result.cover_letter)
    if dashes:
        result.ats_warnings.append("Dashes used as punctuation: " + "; ".join(dashes[:6]) + ". Recruiters read them "
                                   "as a sign of AI-written text: use a full stop or a comma instead.")
    if result.spelling:  # runs made before the US/EU style buttons get no spelling notes
        style = result.spelling
        names = (result.company_name, result.cover_letter.hiring_manager if result.cover_letter else "")
        other = validate.spelling_problems(result.resume, result.cover_letter, style, result.analysis, names,
                                           result.plan)
        if other:
            result.ats_warnings.append(
                f"Words in {SPELLING_NAMES['eu' if style == 'us' else 'us']} spelling in this {style.upper()} style "
                f"document: {', '.join(other[:8])}. Write them the {SPELLING_NAMES[style]} way, so the spelling is "
                "the same everywhere."
            )
        posting = spelling.detect(jd_text)
        if posting and posting != style:
            result.ats_warnings.append(
                f"This job post uses {SPELLING_NAMES[posting]} spelling, but this resume uses {style.upper()} style. "
                "The post's own keywords keep its spelling, so the two spellings are mixed. If the job is in "
                + ("the UK or the EU, choose EU style." if posting == "eu" else "the US, choose US style.")
            )
    openers = done["openers"]
    if openers:
        result.ats_warnings.append("These jobs do not open with a measured result: " + ", ".join(openers[:6])
                                   + ". Recruiters read the first bullet of each job first: put the work the post "
                                   "asks for most there, with that project's size and its result.")
    absent, listed_only = done["unshown"]
    if absent or listed_only:
        result.ats_warnings.append(
            "Required by the posting but not shown in the summary or a bullet: " + ", ".join(absent + listed_only)
            + ". An ATS and a recruiter look for these in your experience, not only in the skills list."
        )
    own = validate.project_notes(result.resume.profile, result.plan)  # the person's own, as the model read them
    allowed = f"{result.hints}\n{result.facts}"
    flags = list(done["flags"])
    flags += [  # left in the text after the fix round (or written in by hand): a claim to check
        Flag(section=where, text=term, level="verify",
             reason="Names a certification. Certification names stay out of the headline, summary and bullets; "
                    "remove it from the text.")
        for where, term in done["certifications"]
    ]
    posting = done["posting"]
    result.flags = [f for f in flags if f.level == "verify"] + posting + [f for f in flags if f.level != "verify"]
    dense = done["dense"]
    if dense:
        result.ats_warnings.append(
            "Many bullets carry figures (" + "; ".join(dense) + "). Recruiters read a few strong numbers better "
            f"than many: consider keeping {validate.figure_bullets_rule(result.prompt_version)}."
        )
    rounded = done["rounded"]
    if rounded:
        result.ats_warnings.append(
            "These figures look rounded or approximate: " + ", ".join(rounded[:8])
            + ". Replace them with your real numbers (specific values such as 23.4% or 21% read as measured)."
        )
    if result.cover_letter:  # the years the facts give ('8+ years') are the person's own in the letter too
        result.flags += validate.cover_flags(result.cover_letter, allowed, own)


def _layout_rank(fitted: Fitted) -> tuple[int, float, float, bool]:
    """How a fitted draft is laid out, the best lowest: fewer pages, then the larger size (the design's own sizes before
    each smaller step of the size ladder: the font, then the spacing, then the skills in their column)."""
    return fitted.pages, -fitted.style.font_pt, -fitted.style.spacing, fitted.style.inline_skills


def keeps_as_much(trimmed: Fitted, shorter: Fitted, analyses: list[JDAnalysis], jd: str = "") -> bool:
    """Whether a shorter draft, fitted to its page, is kept over the trimmed first draft (both from fit_new): laid out
    better (fewer pages, or as many at a larger size), or as well with fewer bullets removed and at least as many left,
    so more bullets never make up for an extra page or a smaller font; showing every must-have (of either draft's
    analysis) the trimmed draft shows in its summary or a bullet; ending no more of its texts on a short last line
    than the trimmed draft (rules.short_endings, each draft at its own style, prompt v56); and naming the post's
    programming language at the current job where the trimmed draft does (validate.missing_language with the post's
    text `jd`, the owner's rule since prompt v39), each draft read by its own analysis (the trimmed draft's first in
    `analyses`, the shorter draft's last), as the checks read the one kept: the shorter draft had no fix round to ask
    for them."""
    def bullets(fitted: Fitted) -> int:
        return sum(len(exp.bullets) for exp in fitted.resume.experience)

    rank, first = _layout_rank(shorter), _layout_rank(trimmed)
    if rank > first or (rank == first and (shorter.removed >= trimmed.removed or bullets(shorter) < bullets(trimmed))):
        return False
    before, after = validate.evidence_text(trimmed.resume), validate.evidence_text(shorter.resume)
    terms = dict.fromkeys(term for analysis in analyses for term in analysis.must_have_skills)
    if not all(validate.mentions(after, term) for term in terms if validate.mentions(before, term)):
        return False
    if len(rules.short_endings(shorter.resume, shorter.style.paper, shorter.style)) > len(
            rules.short_endings(trimmed.resume, trimmed.style.paper, trimmed.style)):
        return False
    return not (analyses and validate.missing_language(trimmed.resume, analyses[0], jd) is None
                and validate.missing_language(shorter.resume, analyses[-1], jd) is not None)


def _own_report(resume: Resume, design: FitStyle, page_target: int) -> tuple[FitStyle, int, bool, list[str]]:
    """fit_report for a run in the person's own design: the largest step of its ladder at which the text as it is
    takes its pages, else two pages, else the step with the fewest pages, with a note when it is still too long."""
    ladder = styles(design.paper, design.layout, design.break_before_job, design.design)
    for pages in sorted({page_target, TWO_PAGES}):
        step = own_step(resume, ladder, pages, design.paper)
        if step is not None:
            found = measure(resume, design.paper, step)
            notes = [] if found <= page_target else [(
                f"Still {found} pages in your design: the resume is meant to fit {pages_word(page_target)}. "
                "Shorten the text.")]
            return step, found, True, notes
    step = min(ladder[-2:], key=lambda candidate: measure(resume, design.paper, candidate))
    found = measure(resume, design.paper, step)
    return step, found, False, [f"Still {found} pages at the smallest font (the limit is two). Shorten the text."]


async def fit_report(resume: Resume, paper: str, page_target: int = 0,
                     style: FitStyle | None = None) -> tuple[FitStyle, int, bool, list[str]]:
    """Fit check for a hand-edited resume: never changes the text, only picks the style. A run made since the one-page
    rule (`page_target` 1 or 2) stays at the design's own sizes on its own paper, in its own layout and page break
    (`style`, page_fit.own_design: a run saved before the two-page layout keeps its look), and a note says when the
    text runs past its page: removing bullets would reach it, so the font is not reduced. Text over two pages there
    gets a smaller font only where fit_new would give it one (even with every removable bullet gone, it is over two
    pages there) or where the run has one already (`style`, so an edit keeps its pages), from the size ladder as
    fit_new's last resort uses it (on_the_ladder). A run in the person's own design (layout 5) takes the largest step of
    its own ladder that fits its pages (at most 1 pt smaller, then the gaps closer: fit.own_ladder), as fit_new does
    before it removes a bullet. An older run (0) keeps the old fitting: the largest size that keeps two pages."""
    if page_target:
        design = own_design(style, paper)
        paper = design.paper
        if design.design is not None and design.layout >= OWN_LAYOUT:
            return await asyncio.to_thread(_own_report, resume, design, page_target)
        pages = await asyncio.to_thread(measure, resume, paper, design)
        reduced = style is not None and style != design
        if pages > TWO_PAGES and (reduced or await asyncio.to_thread(shortest_over_two, resume, paper, design)):
            small, pages, _pdf, notes = await asyncio.to_thread(on_the_ladder, resume, paper, "Resume", design)
            if pages > TWO_PAGES:
                notes.append(f"Still {pages} pages at the smallest font (the limit is two). Shorten the text.")
            return small, pages, pages <= TWO_PAGES, notes
        notes = [] if pages <= page_target else [
            (f"Still {pages} pages at the design's own sizes: the resume is meant to fit {pages_word(page_target)}. "
             "Shorten the text.")]
        return design, pages, pages <= TWO_PAGES, notes
    found = await asyncio.to_thread(try_styles, resume, paper)
    if found:
        style, pages, _pdf, notes = found
        return style, pages, True, notes
    style, pages, _pdf = await asyncio.to_thread(render_smallest, resume, paper)
    return style, pages, False, [f"Still {pages} pages at the smallest font (the limit is two). Shorten the text."]


async def refit(resume: Resume, paper: str, page_target: int = 0, analysis: JDAnalysis | None = None,
                jd: str = "", style: FitStyle | None = None) -> tuple[Resume, FitStyle, int, bool, list[str],
                                                                     dict[str, int]]:
    """Fit after the printed certifications changed (ticked on the Tailor page, a run made before layout 3: a new run
    has no rows to tick). A run made since the one-page rule (`page_target` 1 or 2): its pages at the design's own
    sizes in its own layout and page break (`style`, the run's saved style: page_fit.own_design), with the fewest
    bullets removed (page_fit.fit_new; `analysis` and the post's text `jd` keep the posting's must-haves and its
    language at the current job). An older run (0): the largest style
    that keeps two pages, or else the fewest bullets removed (the last bullets of the jobs with the most). Returns
    (resume, style, pages, fits, notes, {employer: bullets removed}); the resume given is never changed."""
    if page_target:
        fitted = await asyncio.to_thread(fit_new, resume, paper, page_target, analysis, jd=jd,
                                         style=own_design(style, paper))
        trimmed, style, pages, notes = fitted.resume, fitted.style, fitted.pages, fitted.notes
        fits = pages <= TWO_PAGES
    else:
        found = await asyncio.to_thread(try_styles, resume, paper)
        if found:
            style, pages, _pdf, notes = found
            return resume, style, pages, True, notes, {}
        trimmed, style, pages, _pdf, notes = await asyncio.to_thread(trim_to_fit, resume, paper)
        fits = pages <= MAX_PAGES
    removed: dict[str, int] = {}
    for before, after in zip(resume.experience, trimmed.experience):
        if len(after.bullets) < len(before.bullets):
            name = resume.profile.companies[before.company_index].name
            removed[name] = removed.get(name, 0) + len(before.bullets) - len(after.bullets)
    return trimmed, style, pages, fits, notes, removed


@keeps_settings  # the Settings are read once, for the whole run
async def run_tailor(
    router: Router,
    db: Database,
    *,
    profile: Profile,
    profile_id: int | None,
    jd: str,
    hints: str = "",
    model_id: str,
    allow_fallback: bool = True,
    cover_letter: bool = False,
    cover_model_id: str | None = None,
    company_name: str = "",
    hiring_manager: str = "",
    job_link: str = "",
    save: bool = True,
    user_id: int | None = None,
    spelling: str = "us",
    steps: Steps | None = None,
    time_limit: float | None = None,
    plan: str = "A",
    auto_pick: AutoPick | None = None,
    picked: Outcome | None = None,
    spent: float = 0.0,
) -> TailorResult:
    """`spelling`: "us" (American) or "eu" (British) for every word the model writes, the Tailor page's US style / EU
    style buttons. `plan`: the Tailor page's Plan A / Plan B switch: Plan B keeps each job's title as the profile
    holds it and builds its bullets from the job's own (the caller checks schemas.plan_b_ready). `steps` (optional)
    gets a mark at the end of each step, for the job's timing line in the server log. `time_limit` (seconds, 0 =
    none) overrides the Settings time limit (the bake-off compares models without one). `cover_letter`: also write
    the cover letter, from the final resume text, while the layout and the trimming run; the one run row then holds
    both, with the letter's cost and tokens. A letter that cannot be written never fails the resume: the run's notes
    say why. The time limit decides whether the rewrite pass runs, except for one that removes a certification claim
    or adds what the post requires (prompt v55: a required skill, the post's language or its keywords, under 80% of
    them), or fills a summary, or 3 or more bullets, that end on a short last line (prompt v56), which always runs, so
    such a resume takes a little longer. When short last lines (and certification names in the text) are the only
    problems, the quick line fix runs instead of the full rewrite (prompt v57, QUICK_FIX_SECONDS); the full rewrite
    runs when it gets no version that passes. The run's timing record names each call and why a fix was asked for.
    The Tailor page's "Automatic" choice (Item 21, app/pipeline/pick_resume.py) picked this resume before the run:
    `auto_pick` says which and why (kept with the run), `picked` is what that AI call spent (its cost, tokens and
    timing entry count in the run's, and the daily cost cap counts its cost before every call of the run), and `spent`
    is the seconds it took, which count against the time limit."""
    started, steps = time.perf_counter(), steps or Steps()
    settings = router.settings()
    paper = settings["paper_size"]
    metrics_mode = settings.get("metrics_mode", "estimate")
    # Every certification the person saved that has not expired is printed (layout 3, Item 17: the Settings switch is
    # gone, and one a database still holds is ignored). So the model is shown none of them and never picks: every
    # prompt takes the switch's old "off" path (certifications_section=False), and the model lists only the job post's
    # own certifications, whose names the checks keep out of the text, as they do the person's own
    limit = float(settings.get("resume_time_limit_s", 30) or 0) if time_limit is None else time_limit  # 0: none
    # with a letter, the time it is expected to take is kept free too, so it is ready when the resume is (by the
    # model asked for: a backup that writes the draft writes the letter too)
    letter_reserve = _LETTER_SECONDS.get(cover_model_id or model_id, LETTER_SECONDS_DEFAULT) if cover_letter else 0.0
    # the time the AI calls may take, counted from when the draft is asked for (`deadline`, set then): time saved or
    # lost before it (the setup, a worker thread that starts late) never decides whether the rewrite pass runs; the
    # automatic pick's time (`spent`) is taken off it
    ai_seconds = limit - CHECKS_RESERVE_SECONDS - letter_reserve - spent if limit > 0 else None
    deadline: float | None = None
    document = "CV" if spelling == "eu" else "Resume"  # names the PDF in its title and language, as the preview does
    today = date.today()  # one date for the facts, the bullet budget and the stay lengths in the prompt
    facts = candidate_facts(profile, today)
    result = TailorResult(  # job_link (the post's address) is kept for History only: no prompt ever holds it
        requested_model=model_id, prompt_version=PROMPT_VERSION, hints=hints, facts=facts, company_name=company_name,
        job_link=job_link, jd=jd, metrics_mode=metrics_mode, spelling=spelling, plan=plan, auto_pick=auto_pick,
    )
    plan_b = plan == "B"
    outcome: Outcome = Outcome()
    if picked is not None:  # the automatic pick's call: the run's cost, tokens and timing record count it
        _absorb(outcome, picked)
    pick_cost = outcome.cost_usd  # spent before the run and not saved yet: the draft's cost-cap check counts it
    notes: list[str] = []
    # The cover letter, written alongside the layout: a task with its own outcome, so it shares nothing with the
    # resume's steps while it runs; the run takes in its outcome once it ends.
    letter_task: asyncio.Task | None = None
    letter_outcome: Outcome = Outcome()
    letter_sending = asyncio.Event()  # set by the letter just before its model is asked
    letter_absorbed, letter_seconds = False, 0.0
    rewrite_reasons: list[str] = []  # why the draft was asked to be fixed (RunTiming.rewrite), set by refine
    warming: asyncio.Task | None = None  # opening the draft model's connection while the run sets up
    steps.mark("setup")

    try:
        chain = router.chain(model_id, allow_fallback)
        warming = asyncio.create_task(router.warm(chain[0]))
        await asyncio.sleep(0)  # under way before anything else: its connection is set up alongside the steps below
        schema = strict_json_schema(TailorOutput)
        revision_schema = strict_json_schema(TailorRevision)
        fill_schema = strict_json_schema(FillLines)
        steps.mark("models")

        # the page plan leaves room for every certification the resume prints (page_fit._plan_resume)
        relevance = job_relevance(profile, jd)
        # Plan B with a design read from the upload (Item 20): the resume is printed in the person's own design
        # (layout 5), and planned, measured and fitted in it; Plan A, and Plan B without one, in the new design
        design = profile.design if plan_b else None

        def plan_bullets() -> tuple[int, list[int]]:
            steps.mark("thread wait")  # from the request for a worker thread until this line runs in it
            return plan_pages(profile, paper, today, relevance, design)

        if plan_is_cached(profile, paper, today, relevance, design):  # answered at once: no worker thread to wait for
            steps.mark("thread wait")
            target, budget = plan_pages(profile, paper, today, relevance, design)
        else:
            target, budget = await asyncio.to_thread(plan_bullets)  # pages (1 or 2), bullets per employer
        # the style the run is laid out at: the design's own sizes, and for a two-page plan of 5 or more jobs page 2
        # starting at the third job (page 1 holds only the two most recent)
        run_style = plan_style(paper, target, len(profile.companies), design)
        # what the texts are measured at: the paper's design sizes, or the run's own design (its font and sizes)
        own_style = run_style if design is not None else None
        measured_at = own_style or paper
        steps.mark("bullet plan")
        # "certifications_section" False: the demo models list only the job post's certifications (none), as the
        # prompt's one-line rule asks a real model; "style": the run's own design, which the demo measures in
        context = {"profile": profile.model_dump(), "jd": jd, "hints": hints, "bullets": budget, "metrics": metrics_mode,
                   "spelling": spelling, "certifications_section": False, "paper": paper, "plan": plan,
                   "prompt_version": result.prompt_version}
        if own_style is not None:
            context["style"] = own_style.model_dump(mode="json")
        lines = line_targets(measured_at)  # the characters a line holds on this paper (or in the run's own design)
        # what the person gave as true: the hints, the facts and their project notes (as the model reads them; Plan B:
        # and each job's title and original bullets)
        own_notes = validate.project_notes(profile, plan)
        own_text = f"{hints}\n{facts}\n{own_notes}"

        def build(out: TailorOutput):
            """(output, resume, notes). The analysis keeps keywords only, titles that step down are corrected, an older
            job's title is one of its time (era_title_fixes: 'Machine Learning Engineer', not 'AI Engineer', at a job
            that ended before 2023, unless the person's notes for it name that title), the headline and the summary's
            first words are the current job's title (same_title: one title in three places), the summary's results
            are in the past tense (rules.summary_tense: 'At Northwind Labs, built ...', prompt v45), and figures and
            their bases are written in varied shapes (a base in brackets at most once), on every draft, for free. Then
            every word follows the spelling style (after the title fixes, which match the posting's own spelling), the
            same way in the three places. Then the specialties after the title keep 4 short areas the summary or a
            bullet shows (prompt v52), read in their final words, never a special posting title's specialty ('Voice'
            for a 'Voice AI Engineer' post: rules.clean_specialties), nor an industry the job is not in (prompt v54:
            one its domain does not name), and with fewer left the line is filled from the post's must-haves, then its
            keywords, that pass the same checks (prompt v56: rules.fill_specialties). Then every AI coding tool the
            bullets or the summary name joins the skills row of the other one (rules.add_ai_coding_tools, prompt v54).
            Last, the skills get their 3 rows of one line each, the Languages row first, measured at the run's design
            style as they are printed, so in their final spelling (rules.shape_skills).
            Plan B: every job keeps the title the profile holds (before the resume is built, so a title left out never
            fails the draft, and again at the end, after the spelling: word for word); the headline is the post's role
            (never a special title: general_role_fixes, which changes no title there) and the summary opens with it
            (same_headline); no title is corrected. Since prompt v57 the analysis's seniority is read from the post's
            title (validate.seniority_of): the model is no longer asked for it."""
            validate.clean_analysis(out.jd_analysis, certification_names(out))
            if validate.quick_line_fix(result.prompt_version):  # read from the post's title, no longer asked (v57)
                out.jd_analysis.seniority = validate.seniority_of(out.jd_analysis.target_role)
            if plan_b:
                for entry in out.sections.experience:
                    if 0 <= entry.company_index < len(profile.companies):
                        entry.job_title = profile.companies[entry.company_index].job_title
            resume = validate.build_resume(profile, out)
            # every one the person saved that has not expired, in the Profile page's order, whatever the model listed
            resume.certifications = unexpired_certifications(profile, today)
            validate.assert_certifications_held(resume)
            # a certification is printed only in its own section, and only when the person has it
            validate.remove_certification_skills(resume, certification_names(out))
            if plan_b:  # the post's role under the name, at its level; the person's own titles below
                written = resume.headline
                validate.general_role_fixes(resume, out.jd_analysis)
                validate.keep_titles(resume)
                notes = validate.role_level_fixes(resume, out.jd_analysis, plan)
                validate.same_headline(resume, written)
            else:
                validate.short_role_headline(resume)  # kept only by a resume with no job: same_title below
                validate.general_role_fixes(resume, out.jd_analysis)  # 'Voice AI Engineer' -> 'AI Engineer'
                # the level fix first, so an older 'Senior AI Engineer' under a current 'AI Engineer' is compared as
                # the same role; then the titles of their time ('AI Engineer' ending in 2022 -> 'Machine Learning
                # Engineer', or 'Machine Learning Engineer II' after a 'Machine Learning Engineer' job and a stay of 2+
                # years), and the level fix again for a renamed title that now meets the same role at a higher level
                # ('Machine Learning Engineer' after 'Machine Learning Engineer II'): it changes nothing when no title
                # was renamed
                notes = validate.fix_title_regressions(resume)
                notes += validate.era_title_fixes(resume)
                notes += validate.fix_title_regressions(resume)
                notes += validate.role_level_fixes(resume, out.jd_analysis)
                validate.same_title(resume)  # 'Senior AI Platform Engineer' under the name, in the summary and job
            notes += rules.official_names(resume, out.jd_analysis, jd)  # PostgreSQL, pytest; the posting's form wins
            notes += validate.tense_bullets(resume, out.jd_analysis)  # every job in the past tense, the current one too
            notes += validate.trim_teamwork_tails(resume, out.jd_analysis)  # no bullet ends on who it was done with
            notes += rules.fix_numbers(resume, out.jd_analysis)  # '7 schools', '500K+': before the figure checks
            notes += rules.summary_trim(resume, out.jd_analysis)  # no self-praise, at most 3 sentences
            notes += rules.summary_tense(resume)  # 'At Northwind Labs, build ...' -> 'built': a result, no instruction
            validate.vary_figures(resume, own_text)  # the candidate's own figures are never dropped
            validate.spell_resume(resume, spelling, out.jd_analysis, (company_name, hiring_manager))
            # 4 short areas after the title that the summary or a bullet shows, in their final words; an industry only
            # when it is the job's own (prompt v54: its domain, or an area the post itself names)
            notes += rules.clean_specialties(resume, certification_names(out), validate.specialty(out.jd_analysis),
                                             result.prompt_version, domain=out.jd_analysis.domain, post=jd)
            # fewer than 4 left: the line is filled from the post's must-haves, then its keywords (prompt v56)
            notes += rules.fill_specialties(resume, out.jd_analysis, certification_names(out),
                                            validate.specialty(out.jd_analysis), result.prompt_version,
                                            domain=out.jd_analysis.domain, post=jd)
            # every AI coding tool the bullets or the summary name, next to the other one in the skills (prompt v54)
            notes += rules.add_ai_coding_tools(resume, result.prompt_version)
            # 3 rows, each one line as printed, the Languages row first: the posting's terms, what the bullets show,
            # then related tools; a phrase from the post that a bullet shows leaves (the bullets hold it)
            notes += rules.shape_skills(resume, out.jd_analysis, own_style or design_style(paper))
            if plan_b:  # word for word, whatever the spelling style or a tool's official name
                validate.keep_titles(resume)
            return out, resume, notes

        def parse(data: dict):
            return build(TailorOutput.model_validate(data))

        # credential abbreviations the job post names ('CISSP required'): certification names in both modes, even
        # when the model did not list them
        posted_credentials = validate.credential_abbreviations(jd)

        def certification_names(out: TailorOutput) -> list[str]:
            """What the checks keep out of the skills and the text: what the model listed (the job post's own
            certifications, as the one-line rule asks), the person's own and the job post's credential
            abbreviations."""
            return ([pick.name for pick in out.certifications] + [cert.name for cert in profile.certifications]
                    + posted_credentials)

        def without_certifications(out: TailorOutput) -> JDAnalysis:
            """The analysis the fix round shows, without certification keywords: it is told to use the keywords."""
            names = certification_names(out)
            return out.jd_analysis.model_copy(update={
                "keywords": [k for k in out.jd_analysis.keywords if not validate.names_certification(k, names)]})

        allowed_figures = f"{hints}\n{facts}"  # and the figures own_notes give whole
        # a figure the person gave (the hints, the project notes and, in Plan B, each job's own bullets) is theirs to
        # use, in either mode: it never counts toward the density (prompt v55)
        own_figures = f"{hints}\n{own_notes}"

        def reviewer_feedback(resume: Resume, asked: bool, analysis: JDAnalysis | None = None) -> list[str]:
            """The one-page rules' rewrite instructions (rules.py): each line when its problem is clear on its own
            (2 weak openings, 2 bullets left in the present tense or 3-line bullets, a summary of 5 lines or more,
            which is over its 4 since prompt v45, self-praise, 3 "so" endings in a job), else all of them only with a
            fix round asked anyway (`asked`): most rules are kept in code for free, and under the time limit the
            rewrite pass is often skipped. A summary that names fewer than 3 of the post's must-haves the bullets show
            (`analysis`), or no figure while the bullets give some, is one of the latter (prompt v52:
            rules.summary_strength)."""
            strong, soft = [], []
            weak = rules.weak_openers(resume)
            if weak:
                (strong if len(weak) >= rules.MIN_WEAK_OPENERS_FOR_RETRY else soft).append(
                    "These bullets open with a weak verb: " + "; ".join(f"'{b}'" for b in weak[:6]) + ". Start each "
                    "with a strong, specific verb that says what was built, changed or decided (BULLETS rule), in the "
                    "past tense, keeping what it says.")
            slips = validate.tense_slips(resume)  # the app could not change these safely
            if slips:
                named = [f"'{b}' ({company}{', the current job' if now else ''})" for company, b, now in slips[:6]]
                (strong if len(slips) >= validate.MIN_TENSE_SLIPS_FOR_RETRY else soft).append(
                    "These bullets are not in the past tense: " + "; ".join(named) + ". Write every bullet in the past "
                    "tense, the current job's too, changing only the verbs (BULLETS rule).")
            long, summary_lines = rules.long_text(resume, paper, own_style)
            if long:
                (strong if len(long) >= rules.MIN_LONG_BULLETS_FOR_RETRY else soft).append(
                    "These bullets run to 3 lines: " + "; ".join(f"'{b}'" for b in long[:6]) + ". Cut each to one "
                    f"sentence that fills one or two full lines (about {lines['bullet_one']} or {lines['bullet_two']} "
                    "characters), keeping its what, how and result and its must-have phrases.")
            if summary_lines:
                words, (fewest, most) = validate.word_count(resume.summary), validate.SUMMARY_WORDS
                # three full lines, as the SUMMARY rule asks (rules.SUMMARY_FULL_LINES): about the words of its own
                # length that fit them, within its 45-60, never the 60 that fit four lines and end the fourth short
                aim = min(most, max(fewest, words * rules.SUMMARY_FULL_LINES // summary_lines))
                (strong if summary_lines >= STRONG_SUMMARY_LINES else soft).append(
                    f"The summary takes {summary_lines} lines: it has {words} words; cut it to about {aim} words on "
                    f"three full lines (about {lines['summary_three']} characters), in 3 sentences: the role with its "
                    "years and what the candidate builds (an industry only when it is the job's own or the JD asks for "
                    "it), the post's must-haves as hands-on work, and the strongest figure with the post's other areas "
                    "(SUMMARY rule).")
            praise = rules.self_praise(resume.summary)
            if praise:
                strong.append("The summary praises the candidate: " + "; ".join(f"'{s.strip()}'" for s in praise[:2])
                              + ". Remove the praise and show it as what the candidate did (SUMMARY rule).")
            listed = rules.summary_skill_list(resume)
            if listed:
                soft.append("The summary lists the skills again (" + ", ".join(listed[:8]) + "). Name the post's "
                            "must-have tools only inside what was built or done, at most "
                            f"{rules.MAX_SENTENCE_SKILLS} in one sentence and {rules.MAX_SUMMARY_SKILLS} in all, never "
                            "as a bare list (SUMMARY rule); the SKILLS section lists the rest.")
            strength = rules.summary_strength(resume, analysis)
            if strength:
                soft.append(summary_strength_fix(*strength))
            for company, bullets in rules.so_endings(resume):
                (strong if len(bullets) > 2 else soft).append(
                    f"{company}: {len(bullets)} bullets end with a \"so ...\" clause: "
                    + "; ".join(f"'{b}'" for b in bullets[:4]) + ". Keep at most one; lead the others with their "
                    "result or join it with \"cutting\", \"saving\", \"letting\" or \"to\".")
            return strong + soft if strong or asked else []

        def refine(value) -> Ask | None:
            """Ask once to fix the draft if it uses too many figures (or too few at the most recent job), round
            guesses, thin text, leaves must-have JD terms out of the summary and bullets, copies the posting's voice,
            repeats its phrases, repeats a word by mistake, copies the posting's sentences or lists its phrases as
            skills, lists qualities as skills, sounds machine-written, names tools a job could not have used, opens
            jobs without a measured result, has job titles that do not read as a career path or never reach the
            target's field (only the job before the current one outside it: along with other fixes), a current job
            that does not name the job post's most wanted programming language, or breaks the one-page rules
            (reviewer_feedback: weak openings, bullets left in the present tense, ...). The model gets the numbered
            draft and returns only what it changes (a TailorRevision): far less to write than a whole new draft, and
            everything that was fine stays word for word. The pass is required, so it runs even past the time limit,
            when it removes a certification claim or adds a must-have the summary and bullets do not show, the post's
            language at the current job or the post's keywords (under 80% of them; prompt v55: the owner wants the
            first resume to be strong), or when the summary, or 3 or more bullets, end on a short last line (prompt v56:
            rules.short_endings, measured at the run's style, each named with the words to add or cut,
            short_ending_fix; a summary over its 4 lines by its own line, the long summary's, from reviewer_feedback);
            a draft whose only problems are polish (weak bullets, figures, plain words, copies, the few-figures line)
            keeps the limit, and 1 or 2 bullets that end short are named only along with other fixes.
            Since prompt v57, a required pass whose only problems are texts that end short and certification names in
            the summary or the bullets (with polish lines only about those same texts) is the quick line fix
            (quick_fix): those texts alone, at low effort, with the full rewrite as its fallback. Why the pass was
            asked is kept for the timing record (rewrite_reasons)."""
            rewrite_reasons.clear()
            feedback = []
            density = validate.metric_density_problems(value[1], own_figures)
            if density:
                feedback.append(
                    "Too many bullets carry numbers (" + "; ".join(density) + "). Keep "
                    f"{validate.FIGURE_BULLETS_RULE}; rewrite the other bullets to describe the impact in words. Keep "
                    "the candidate's own figures."
                )
            openers = validate.first_bullet_problems(value[1], plan) if metrics_mode == "estimate" else []
            first_job = value[1].profile.companies[value[1].experience[0].company_index].name if openers else ""
            if openers and (len(openers) >= validate.MIN_FIRST_BULLETS_FOR_RETRY or openers[0] == first_job):
                feedback.append(
                    "These jobs open without a measured result: " + ", ".join(openers[:8]) + ". A recruiter reads "
                    "only the first bullet of each job in a six-second scan: rewrite it as the work that shows this "
                    + ("JD's core must-haves best, from that job's own original bullets, with that project's size and "
                       "its result: a figure from that project's own original bullet exactly as written, or, when it "
                       "gives none, a realistic estimate as the METRICS rule asks. Never a new project or work they do "
                       "not support. "
                       if plan_b else
                       "JD's core must-haves best, with that project's size and its result as figures (for example "
                       "'for 83K concurrent players, cutting queue-to-lobby time from 41 to 32 seconds'). ")
                    + "If a later bullet of the same job gives a figure for this same project, move it into the first "
                    "bullet and say the later one in words. Never move another project's figure or result into it: a "
                    "bigger figure from other work stays in its own later bullet. Keep "
                    f"{validate.FIGURE_BULLETS_RULE}; the candidate's own figures stay, even beyond these counts."
                )
            # the most recent job's scale and results (prompt v55: 2 or 3 bullets with figures): polish, never a reason
            # on its own to run past the time limit
            few = validate.few_figure_bullets(value[1]) if metrics_mode == "estimate" else None
            if few:
                feedback.append(few_figures_fix(*few))
            unbased = validate.unbased_percentage_problems(value[1]) if metrics_mode == "estimate" else []
            mismatched = validate.base_mismatch_problems(value[1]) if metrics_mode == "estimate" else []
            if len(unbased) >= validate.MIN_UNBASED_FOR_RETRY or mismatched:
                feedback.append(
                    "A percentage means little without its base (20% of 5,000 or of 500,000?). "
                    + (f"These have none: {'; '.join(unbased[:8])}. Give each its base right beside it, in words: the "
                       "amount with its period or the values before and after ('by 17.8%, or $41,000 a year', 'from "
                       "41 to 32 seconds, a 22% drop'), or give the real numbers alone ('cut queue time from 41 to 32 "
                       "seconds'). Write no two figures the same way, and no base in brackets. " if unbased else "")
                    + (f"These bases do not agree with their percentage: {'; '.join(mismatched[:8])}. Make the "
                       "values match the percentage (from 41 to 32 is 22%). " if mismatched else "")
                    + "Keep a figure the candidate gave exactly as it is."
                )
            rounded = validate.figure_style_problems(value[1], allowed_figures, own_notes)
            if len(rounded) >= 2:
                feedback.append(
                    "Some figures look like round guesses or approximations: " + ", ".join(rounded[:8])
                    + ". Rewrite those figures as specific, measured-looking values (for example 23.4%, 21%, "
                    "17.8%, 1.7TB, 38 analysts): no numbers ending in 0 or 5, no '~', no 'approximately'. Keep any "
                    "figure the candidate gave exactly as it is."
                )
            thin = validate.thin_text_problems(value[1], plan, result.prompt_version)
            if thin:
                feedback.append(
                    "The draft is too thin: " + "; ".join(thin) + ". Rewrite the summary as 3 flowing sentences "
                    f"of {validate.SUMMARY_AIM} words, and every weak bullet as one sentence that fills one or two "
                    "full lines, opens with a strong verb and says specifically what was done, how, and what changed, "
                    "following the SUMMARY and BULLETS rules"
                    + (", from what that job's original bullets say: never new work or a result they do not support."
                       if plan_b else ".")
                )
            coverage = coverage_feedback(value[1], value[0].jd_analysis)
            if coverage:
                feedback.append(coverage)
            # under 80% of the post's keywords (prompt v51): the missing ones, where the candidate's work used them
            missing_keywords = keyword_fix_terms(value[1], value[0].jd_analysis, certification_names(value[0]))
            keywords = keyword_feedback(value[1], value[0].jd_analysis, [], missing_keywords)
            if keywords:
                feedback.append(keywords)
            voice = validate.posting_voice_problems(value[1])
            if voice:
                feedback.append(
                    "These sentences copy the posting's own voice (you, your, we, our): "
                    + "; ".join(f"'{text}'" for text in voice[:3]) + ". Rewrite each one as something the candidate "
                    "did at that employer, in resume voice, keeping the skill it shows."
                )
            repeated = validate.repeated_phrase_problems(value[1], value[0].jd_analysis)
            if repeated:
                feedback.append(
                    "These posting phrases are repeated so often that they read as keyword stuffing: "
                    + ", ".join(repeated[:6]) + ". Keep each one at most twice in the summary and bullets, in the "
                    "places where it fits best, and say the same thing in your own words everywhere else."
                )
            doubled = validate.repeated_word_problems(value[1])
            if doubled:
                feedback.append(
                    "These words are repeated by mistake: " + ", ".join(f"'{pair}'" for pair in doubled[:6])
                    + ". Rewrite each sentence so it reads naturally, keeping its meaning."
                )
            qualities = validate.quality_skill_problems(value[1])
            if qualities:
                feedback.append(
                    "The skills list contains qualities, not skills: " + ", ".join(f"'{s}'" for s in qualities[:6])
                    + ". Replace them with real tools, platforms or methods related to the JD, and show those "
                    "qualities in the bullets instead."
                )
            copied = validate.copied_posting_spans(value[1], jd, value[0].jd_analysis)
            if len(copied) >= validate.MIN_COPIED_FOR_RETRY:
                feedback.append(
                    "These parts copy the job description word for word: " + "; ".join(copied[:8]) + ". Match the "
                    "keyword, not the sentence: keep any must-have keyword they contain, but say the rest in your own "
                    "words (what the candidate did there and what changed), keeping the number of bullets."
                )
            phrases = validate.skill_phrase_problems(value[1])
            if phrases:
                feedback.append(
                    "These skills are phrases from the job description, not keywords: "
                    + ", ".join(f"'{s}'" for s in phrases[:8]) + ". Replace each one through skill_changes with the "
                    "keyword itself, as people list it on a resume (for example 'SQL', 'AWS', 'Copilot')."
                )
            plain = validate.plain_word_problems(value[1], value[0].jd_analysis)
            if len(plain) >= validate.MIN_PLAIN_PROBLEMS_FOR_RETRY:
                feedback.append(
                    "These words or patterns sound machine-written: " + "; ".join(plain[:8]) + ". Rewrite those "
                    "sentences in plain, everyday words, following the PLAIN WORDS rule, and keep what they say, the "
                    "must-have phrases they show and the number of bullets. Replace a vague result ('improved "
                    "operational efficiency') with what specifically changed and for whom."
                )
            era = validate.era_problems(value[1], plan)
            if era:
                feedback.append(
                    "Some bullets mention tools that job could not really have used: " + " ".join(era)
                    + (" Replace each one with a tool of that time, or remove it; keep the same number of bullets per "
                       "employer." if plan_b else
                       " Move each one to a later job where it was common (AI tools only to the one or two most "
                       "recent jobs), or replace it with a tool of that time; keep the same number of bullets per "
                       "employer.")
                )
            special = validate.specialty_problems(value[1], value[0].jd_analysis, plan)
            if special:
                common = validate.common_title(value[0].jd_analysis)
                feedback.append(
                    f"The {' and the '.join(special)} name{'s' if len(special) == 1 else ''} the posting's specialty "
                    f"'{validate.specialty(value[0].jd_analysis)}', which belongs only in the bullets: the headline, "
                    f"summary and job titles use the common title '{common[1]}' (the COMMON TITLE rule). Rewrite "
                    "them without it, keeping their length and everything else they say."
                )
            named = validate.certification_mentions(value[1], certification_names(value[0]))
            if named:
                feedback.append(
                    "These certification names appear in the headline, summary or bullets: "
                    + ", ".join(f"'{name}'" for name in dict.fromkeys(term for _where, term in named))
                    + ". Certifications are never named in this resume"  # as the one-line rule says
                    + " (the CERTIFICATIONS rule), so take every "
                    "one out of the text. Keep the skill itself and the work it describes (for example 'AWS', not "
                    "'AWS Certified Solutions Architect'), and keep each sentence's length."
                )
            titles = [] if plan_b else validate.title_growth_problems(value[1])  # Plan B: the person's own
            if titles:
                feedback.append(
                    "The job titles do not read as a believable career path: " + " ".join(titles) + " Choose the "
                    "titles again following the JOB TITLES rule, using the stay lengths given in <employers>."
                )
            # older titles outside the target's field: on its own only when none of them is in it, or (prompt v50) when
            # an older job has a plain title over work in that field
            path, path_strong = (([], False) if plan_b
                                 else validate.title_path_problems(value[1], value[0].jd_analysis))
            earlier = ("; the jobs before it stay in that field at lower levels or in its nearest common titles, a "
                       "plain title only for a job whose bullets show no work in that field"
                       if len(validate.jobs_before_current(value[1])) > 1 else "")  # one older job: it is in the field
            path_fix = (
                "The job titles do not lead into the target's field: " + " ".join(path) + " Choose the older titles "
                "again following the JOB TITLES rule: the job before the current one in the target's field" + earlier
                + "; each title fits that job's own bullets and never steps down."
            )
            if path_strong:
                feedback.append(path_fix)
            missing = validate.missing_language(value[1], value[0].jd_analysis, jd)  # the owner's rule: always asked
            if missing:
                feedback.append(language_fix(*missing, value[0].jd_analysis))
            weak = validate.weak_bullets(value[1], plan)  # two or more, or along with a fix round asked anyway
            if weak and (len(weak) >= validate.MIN_WEAK_BULLETS_FOR_RETRY or feedback):
                feedback.append(
                    "These bullets do not say how the work was done or what changed: " + validate.weak_bullet_list(weak)
                    + ". Rewrite each one following the BULLETS rule: the tool or method used and what changed for "
                    "the business, its users or the team, in the past tense and in one or two full lines; drop an "
                    "ending that only says who the work was done with. Keep the must-have phrases each one shows."
                    + (" Say only what that job's original bullets support." if plan_b else "")
                )
            # texts that end on a short last line (prompt v56), measured as the PDF prints them at the run's style: one
            # line each; one over its lines is named by reviewer_feedback instead (3-line bullets, a long summary). The
            # summary, or 3 or more bullets, ask for the pass (required): the summary also when it runs over its 4
            # lines (README: the pass always runs when the summary ends short); 1 or 2 bullets are polish, named only
            # along with other fixes, as one 3-line bullet is. Every printed bullet counts, an older Plan B job's too;
            # in Plan B the words a bullet takes are only what that job's original bullets support, as for a weak bullet
            found = (rules.short_endings(value[1], paper, run_style) if validate.full_lines(result.prompt_version)
                     else [])
            endings = [ending for ending in found
                       if len(ending.lines) <= (rules.MAX_BULLET_LINES if ending.company_index is not None
                                                else rules.MAX_SUMMARY_LINES)]
            short_bullets = sum(ending.company_index is not None for ending in endings)
            short_required = (any(ending.company_index is None for ending in found)
                              or short_bullets >= SHORT_BULLETS_REQUIRED)
            # the problems found so far that only the full rewrite can fix: all but the certification line
            others = len(feedback) - (1 if named else 0)
            polish = reviewer_feedback(value[1], bool(feedback) or short_required, value[0].jd_analysis)
            feedback += polish
            if endings and (short_required or feedback):
                feedback.append(
                    "These texts end on a short last line, which looks unfinished: "
                    + " ".join(short_ending_fix(ending, value[1]) for ending in endings) + " Rewrite each one so it "
                    "ends near the end of its line (BULLETS and SUMMARY rules), keeping what it says, its figures and "
                    "the must-have phrases it shows."
                    + (" Say only what that job's original bullets support." if plan_b and short_bullets else ""))
            if path and not path_strong and feedback:  # along with a fix round asked anyway
                feedback.append(path_fix)
            if not feedback:
                return None
            output, resume, first_notes = value
            # a certification claim is removed, and a must-have the summary and bullets do not show, the post's
            # language or its keywords (under 80%) written in, even past the time limit (prompt v55), and so is a
            # summary, or 3 or more bullets, that ends on a short last line (prompt v56)
            required = bool(named or coverage or missing or keywords or short_required)
            rewrite_reasons[:] = [reason for reason, why in (
                ("certification", named), ("must-have", coverage), ("language", missing), ("keywords", keywords),
                ("short endings", short_required)) if why] if required else ["polish"]

            def revised(data: dict):
                """The fixed draft, with the first draft's notes that are still true of it (first_draft_notes)."""
                applied = validate.apply_revision(output, resume, TailorRevision.model_validate(data))
                written = {exp.company_index: exp.job_title for exp in applied.sections.experience}  # before build()
                out, fixed, notes = build(applied)
                return out, fixed, first_draft_notes(first_notes, resume, fixed, written) + notes

            full = Ask(
                required=required,
                user=revise_user(jd, profile.companies, hints, facts, bullets=budget, today=today,
                                 analysis=without_certifications(output), plan=output.career_plan,
                                 draft=draft_text(resume), problems=" ".join(feedback),
                                 certifications=profile.certifications, certifications_section=False,
                                 pages=target, plan_mode=plan, paper=measured_at),
                schema=revision_schema, schema_name="tailor_revision",
                parse=revised,
                context={**context, "draft": resume.model_dump(exclude={"profile"})},  # read only by the demo models
            )
            # only texts that end short and certification names in them, and nothing else the full rewrite must fix
            if (required and not others and not path and not coverage and not keywords and not missing
                    and validate.quick_line_fix(result.prompt_version)):
                quick = quick_fix(value, endings, named, bool(polish), revised, full)
                if quick is not None:
                    return quick
            return full

        def quick_fix(value, endings: list[rules.Ending], named: list[tuple[str, str]], polished: bool, revised,
                      full: Ask) -> Ask | None:
            """The quick line fix (QUICK_FIX_SECONDS) for a draft whose only problems are `endings` (texts that end on
            a short last line, each a bullet of one or two lines or a summary of up to 4) and `named` (certification
            names in the text), or None when it cannot be used: a name in the headline or the specialties, a summary
            over its lines, or a polish line (`polished`: reviewer_feedback's) about a text it does not fix. Each text
            is sent with its job, its length, its fix (short_ending_fix: the words to add or cut, line_targets: the
            characters of full lines), the must-have phrases and keywords it shows and its figures, and in Plan B
            that job's original bullets. The answer goes through `revised` (build() and first_draft_notes) as the full
            rewrite's does; `full` is asked instead when it does not pass (quick_parsed)."""
            output, resume, _notes = value
            analysis = output.jd_analysis
            names = certification_names(output)
            if any(not where.startswith(("summary", "experience:")) for where, _term in named):
                return None
            texts: dict[str, tuple[int | None, int | None, str]] = {}  # ref -> (company_index, index, text)
            fixes: dict[str, list[str]] = {}
            for ending in endings:
                ref = "summary" if ending.company_index is None else f"{ending.company_index}.{ending.index}"
                texts[ref] = (ending.company_index, ending.index, _text_at(resume, ending.company_index, ending.index))
                fixes[ref] = [short_ending_fix(ending, resume)]
            for where, _term in named:
                places = ([(None, None, resume.summary)] if where == "summary" else
                          [(exp.company_index, index, bullet) for exp in resume.experience
                           if f"experience:{exp.company_index}" == where for index, bullet in enumerate(exp.bullets)])
                for company_index, index, text in places:
                    found = validate.certifications_named(text, names)
                    if found:
                        ref = "summary" if company_index is None else f"{company_index}.{index}"
                        texts[ref] = (company_index, index, text)
                        fixes.setdefault(ref, []).append(
                            "Remove these certification names: " + ", ".join(f"'{term}'" for term in found)
                            + ". Keep the skill itself and the work it describes, and the text's length.")
            touched = polish_fixes(resume, analysis, paper, own_style) if polished else {}
            if touched is None or not set(touched) <= set(texts):
                return None  # a polish line about another text: the full rewrite names it
            for ref, extra in touched.items():
                fixes[ref] += extra
            terms = list(dict.fromkeys([*analysis.must_have_skills, *analysis.keywords]))
            jobs = ({company_index for company_index, _index, _text in texts.values()} if "summary" not in texts
                    else set(range(len(profile.companies))))
            entries = []
            for ref, (company_index, _index, text) in texts.items():
                shown = [term for term in terms if validate.mentions(text, term)]
                if company_index is None:
                    head = (f"[{ref}] The summary: 3 sentences, {validate.SUMMARY_AIM} words; aim for about "
                            f"{lines['summary_three']} characters on three full lines.")
                else:
                    company = profile.companies[company_index]
                    exp = next(exp for exp in resume.experience if exp.company_index == company_index)
                    end = "Present" if is_current(company, company_index) else company.end
                    head = (f"[{ref}] A bullet of {company.name} ({exp.job_title}, {company.start} - {end}); aim for "
                            f"about {lines['bullet_one']} characters (one full line) or {lines['bullet_two']} (two "
                            "full lines).")
                figures = validate.text_figures(text)
                entry = [head, f"Text: {text}", f"Now: {len(text)} characters.", "Fix: " + " ".join(fixes[ref])]
                if shown:
                    entry.append("Keep word for word: " + ", ".join(shown) + ".")
                if figures:
                    entry.append("Keep every figure exactly as written, and add none.")
                if plan_b:  # the summary draws on every job: all their original bullets are shown
                    entry.append("Say only what that job's original bullets support." if company_index is not None
                                 else "Say only what the jobs' original bullets support.")
                entries.append("\n".join(entry))
            originals = bullets_block([company if index in jobs else company.model_copy(update={"bullets": []})
                                       for index, company in enumerate(profile.companies)]) if plan_b else ""
            copied = set(validate.copied_posting_spans(resume, jd, analysis))
            # the rewrite pass's own checks: a version must add no problem that the draft did not have
            checks = (lambda r: validate.thin_text_problems(r, plan, result.prompt_version),
                      validate.posting_voice_problems, validate.repeated_word_problems,
                      lambda r: validate.plain_word_problems(r, analysis),
                      lambda r: validate.repeated_phrase_problems(r, analysis),
                      lambda r: validate.era_problems(r, plan),
                      lambda r: validate.specialty_problems(r, analysis, plan))
            before = [Counter(check(resume)) for check in checks]
            head = resume.headline.strip().lower()

            def passes(ref: str, text: str) -> bool:
                """Whether a version of the text at `ref` may replace it: it ends on a full line (rules.text_ending,
                the measure short_endings uses, at the run's paper; the page break of a two-page layout changes no
                line's width) within its lines, gives exactly the text's figures, still shows every must-have phrase
                and keyword the text showed, names no certification, adds no span copied from the job post and no
                problem the rewrite pass would fix (`checks`: thin text, the posting's voice, a doubled word,
                machine-sounding words, a posting phrase repeated, a tool its job could not have used, the
                specialty); a bullet is in the past tense, opens with no weak verb, says what changed
                (validate.weak_bullets) and ends on no "so ..." clause; the summary keeps its sentences, its words
                (45-60, or the draft's own count when outside it) and its lines (three, or the draft's four), still
                opens with the headline's title when it did, and neither praises the candidate nor lists the skills
                again (the polish lines polish_fixes sends)."""
                company_index, index, original = texts[ref]
                bullet = company_index is not None
                ending = rules.text_ending(text, paper, bullet, own_style)
                most = (rules.MAX_BULLET_LINES if bullet else
                        max(rules.SUMMARY_FULL_LINES, len(rules.text_ending(original, paper, False, own_style).lines)))
                if ending.fill < rules.FULL_LINE or len(ending.lines) > most:
                    return False
                if not bullet:
                    fewest, most_words = validate.SUMMARY_WORDS
                    words = validate.word_count(original)
                    if (not min(fewest, words) <= validate.word_count(text) <= max(most_words, words)
                            or validate.sentence_count(text) != validate.sentence_count(original)
                            or (head and original.lower().startswith(head) and not text.lower().startswith(head))):
                        return False
                if validate.text_figures(text) != validate.text_figures(original):
                    return False
                if any(validate.mentions(original, term) and not validate.mentions(text, term) for term in terms):
                    return False
                if validate.certifications_named(text, names):
                    return False
                probe = _with_text(resume, company_index, index, text)
                if set(validate.copied_posting_spans(probe, jd, analysis)) - copied:
                    return False
                if any(Counter(check(probe)) - had for check, had in zip(checks, before)):
                    return False
                if not bullet:
                    return not (rules.self_praise(text) or rules.summary_skill_list(probe))
                return not (validate.opens_weakly(text) or text in rules.weak_openers(probe) or rules.ends_on_so(text)
                            or tense.other_tense(text, False) or tense.still_present(text)
                            or any(weak == text for _company, weak, _why in validate.weak_bullets(probe, plan)))

            def quick_parsed(data: dict):
                """The versions that pass (passes), the first of each text's, applied as the full rewrite's answer is
                (revised). Raises ValueError, so the full rewrite is asked instead, when the summary, a text that
                names a certification or a text sent with a polish line (`touched`: a weak verb, the present tense, a
                "so ..." ending) has no version that passes, when 3 or more bullets would still end short, or
                when the fixed draft, as built, still asks for a rewrite pass of its own (the summary or 3 or more
                bullets end short, or a certification is named)."""
                answer = FillLines.model_validate(data)
                offered = {_REF_MARK.sub("", text.ref).strip(): text.candidates for text in answer.texts}
                chosen: dict[str, str] = {}
                for ref in texts:
                    for candidate in offered.get(ref, [])[:3]:
                        text = _REF_MARK.sub("", candidate).strip()
                        if text and passes(ref, text):
                            chosen[ref] = text
                            break
                left = [ref for ref in texts if ref not in chosen]
                short_left = sum(ref != "summary" and ref in fixes and any("ends its" in fix for fix in fixes[ref])
                                 for ref in left)
                if ("summary" in left or short_left >= SHORT_BULLETS_REQUIRED or any(ref in touched for ref in left)
                        or any(fix.startswith("Remove these certification") for ref in left for fix in fixes[ref])):
                    raise ValueError(f"no version passed the checks for {', '.join(left)}")
                bullets = [{"company_index": texts[ref][0], "bullet_index": texts[ref][1], "text": text}
                           for ref, text in chosen.items() if ref != "summary"]
                out, fixed, notes = revised({"summary": chosen.get("summary", ""), "bullets": bullets})
                still = rules.short_endings(fixed, paper, run_style)
                if (any(ending.company_index is None for ending in still)
                        or sum(ending.company_index is not None for ending in still) >= SHORT_BULLETS_REQUIRED
                        or (named and validate.certification_mentions(fixed, certification_names(out)))):
                    raise ValueError("the fixed draft still ends short or names a certification")
                return out, fixed, notes

            return Ask(
                user=fill_user(entries, originals), schema=fill_schema, schema_name="fill_lines", parse=quick_parsed,
                # read only by the demo models: each text, whether it is a bullet, and the terms it shows
                context={**context, "fill": [{"ref": ref, "text": text, "bullet": company_index is not None,
                                              "terms": [term for term in terms if validate.mentions(text, term)]}
                                             for ref, (company_index, _index, text) in texts.items()]},
                required=True, system=fill_lines_system(measured_at),
                light=functools.partial(light_spec, max_tokens=QUICK_FIX_MAX_TOKENS), wait=QUICK_FIX_SECONDS,
                fallback=full)

        system_prompt = tailor_system(metrics_mode, spelling, certifications_section=False, plan=plan,
                                      paper=measured_at)
        user_prompt = tailor_user(jd, profile.companies, hints, facts, bullets=budget, today=today,
                                  certifications=profile.certifications, certifications_section=False,
                                  pages=target, plan=plan)
        steps.mark("prompts")
        deadline = time.perf_counter() + ai_seconds if ai_seconds is not None else None  # the draft is asked now
        await generate_validated(
            router, chain, system=system_prompt, user=user_prompt,
            schema=schema, schema_name="tailor_output", parse=parse, context=context, outcome=outcome,
            refine=refine, deadline=deadline,
            switch_after=SWITCH_AFTER_SECONDS, last_after=LAST_MODEL_SECONDS, pending_cost=pick_cost,
        )
        steps.mark("AI")
        if outcome.final_model_id and outcome.final_model_id != model_id:
            reason = next((e.split(": ", 1)[1] for e in outcome.errors if e.startswith(f"{model_id}: ")),
                          "its API key's quota is used up for now, see the server log")
            notes.append(f"{model_id} could not be used ({reason[:300]}), so {outcome.final_model_id} made this "
                         "resume.")
        if outcome.follow_up:
            notes.append(f"The rewrite pass was {outcome.follow_up} to finish within the time limit of {limit:g} "
                         "seconds (Settings), so this is the first draft with the app's own fixes.")
        output, resume, title_notes = outcome.value  # type: ignore[misc]
        # before the layout and the letter, so the PDF and the letter have the words as they stay: the rewrite pass
        # left some repeats, or there was no pass
        doubled = validate.fix_repeated_words(resume)

        async def write_letter(final: Resume, out: TailorOutput,
                               pending: float) -> tuple[CoverLetter | None, str | None, float]:
            """(letter or None, why not, seconds it took) for the final resume text, within LETTER_WAIT_SECONDS
            in all, however many letter models and attempts that takes: the finished resume is not held longer."""
            began = time.perf_counter()
            letter_model = cover_model_id or outcome.final_model_id
            try:
                letter, why = await asyncio.wait_for(_write_letter(
                    router, final, out.jd_analysis, jd=jd, hints=hints, facts=facts, spelling=spelling,
                    company_name=company_name or out.jd_analysis.company, hiring_manager=hiring_manager,
                    model_id=letter_model, allow_fallback=allow_fallback, wait=LETTER_WAIT_SECONDS,
                    outcome=letter_outcome, pending_cost=pending, sending=letter_sending, plan=plan,
                ), LETTER_WAIT_SECONDS)
            except TimeoutError:  # the call on its way was billed and recorded as stopped (_write_letter)
                letter, calls = None, letter_outcome.calls
                if calls and calls[-1]["result"] != "stopped":  # time ran out in a pause between busy answers
                    # the busy answer it was waiting out, not a later model's other failure in that round
                    error = letter_outcome.busy_error or (letter_outcome.errors[-1] if letter_outcome.errors
                                                          else "no answer")
                    why = f"{LETTER_NOTES[0]}: still busy after {LETTER_WAIT_SECONDS:.0f} seconds ({error[:150]})"
                else:  # the model that was writing it when time ran out
                    model = calls[-1]["model"] if calls else letter_model
                    why = f"{LETTER_NOTES[0]}: {model}: did not answer within {LETTER_WAIT_SECONDS:.0f} seconds"
            return letter, why, time.perf_counter() - began

        async def start_letter(final: Resume, out: TailorOutput) -> None:
            """Start writing the letter (once), from the final text: after the trimming (the letter reads every bullet
            the resume prints) and any shorter draft (a whole new draft with new figures, which a letter written before
            it would not have). Returns once the letter's request is on its way (or the letter has ended; at most
            LETTER_START_SECONDS), so the PDF's thread does not slow its preparation down: the letter takes longer than
            the PDF, so the run ends sooner."""
            nonlocal letter_task
            if cover_letter and letter_task is None:
                # the draft's cost is not saved until the run is: the letter's cost-cap check counts it
                letter_task = asyncio.create_task(write_letter(final, out, outcome.cost_usd))
                sending = asyncio.create_task(letter_sending.wait())
                try:
                    await asyncio.wait({letter_task, sending}, timeout=LETTER_START_SECONDS,
                                       return_when=asyncio.FIRST_COMPLETED)
                finally:
                    sending.cancel()

        # --- its pages (page_fit.py): measure at the design's own sizes and trim bullets (a few milliseconds; on two
        # pages the older jobs first keep exactly their planned counts) -> a shorter draft only with no time limit ->
        # the letter, from the final text -> the PDF, made while it is written
        # a few milliseconds of measuring: no worker thread, which on a busy host can take longer to start
        fitted = fit_new(resume, paper, target, output.jd_analysis, document, jd=jd, style=run_style, plan=budget)
        steps.mark("layout")
        beyond_plan = fitted.removed  # the bullets removed, less any the plan builds in
        if deadline is None and beyond_plan >= MIN_REMOVED_FOR_SHORTER and fitted.pages <= target:
            # a one-page plan that fills its page runs over by less than one bullet, so a draft as long as its plan
            # loses that one by design (page_fit.planned_removals): never a reason for a whole new (paid) draft. On
            # two pages instead (one page out of reach), the shorter draft is its only way back, so it all counts
            beyond_plan -= await asyncio.to_thread(planned_removals, profile, budget, target, paper, run_style)
        if beyond_plan >= MIN_REMOVED_FOR_SHORTER and deadline is None:
            # no time limit (a compare run, or Settings > Time limit 0): the model may say more in fewer bullets than
            # trimming leaves, so it is asked once for a draft with as many bullets as the trimmed one keeps
            second = Outcome()
            smaller = [0] * len(profile.companies)
            for exp in fitted.resume.experience:
                smaller[exp.company_index] = len(exp.bullets)
            shorter_system = tailor_system(metrics_mode, spelling, certifications_section=False, plan=plan,
                                           paper=measured_at)
            shorter_user = tailor_user(jd, profile.companies, hints, facts, shorten=True, bullets=smaller, today=today,
                                       certifications=profile.certifications, certifications_section=False,
                                       pages=target, plan=plan)
            try:
                await generate_validated(
                    router, [outcome.final_model_id], system=shorter_system, user=shorter_user,
                    schema=schema, schema_name="tailor_output", parse=parse,
                    context={**context, "shorten": True, "bullets": smaller}, outcome=second,
                    refine=None,  # the shorten call is already the extra call; never let it ask a third time
                    last_after=LAST_MODEL_SECONDS,  # bounded (its chain is one model)
                    pending_cost=pick_cost,
                )
                _absorb(outcome, second)
                short_output, short_resume, short_title_notes = second.value  # type: ignore[misc]
                short_doubled = validate.fix_repeated_words(short_resume)
                short = await asyncio.to_thread(fit_new, short_resume, paper, target, short_output.jd_analysis,
                                                document, jd=jd, style=run_style, plan=smaller)
                # kept when it reaches the page laid out better (fewer pages, or a larger size), or as well with fewer
                # bullets removed and as many left, and still shows every must-have the trimmed draft shows and the
                # post's language at the current job where it names it, and ends no more texts short (it had no fix
                # round): its bullets are the model's own choice for the smaller budget, which beats removing many
                # from a draft that ignored the plan
                analyses = [output.jd_analysis, short_output.jd_analysis]
                if short.pages <= target and keeps_as_much(fitted, short, analyses, jd):
                    output, resume, title_notes, doubled, fitted = (short_output, short_resume, short_title_notes,
                                                                    short_doubled, short)
                    notes.append(f"The model shortened the resume to fit {pages_word(target)}.")
            except GenerationFailed as exc:
                _absorb(outcome, exc.outcome)
                notes.append("Asking the model for a shorter draft failed, so bullets were removed instead.")
            except (CostCapError, LLMError) as exc:  # the daily cost cap, reached meanwhile: it was never sent
                _absorb(outcome, second)
                notes.append(f"A shorter draft was not asked for, so bullets were removed instead: {str(exc)[:200]}")
            steps.mark("shorter draft")
        resume, style, pages = fitted.resume, fitted.style, fitted.pages
        notes += fitted.notes
        if fitted.removed or style != run_style:
            # a quality only a removed bullet showed leaves the skills too, and a tool only it showed moves after the
            # ones still shown (a phrase that left them because a bullet showed it stays out; the Languages row stays
            # first). Each row is measured again at the style it is printed at: on a smaller step of the size ladder,
            # labels too wide for a column at the design's sizes can fit one, and a row filled in line there would
            # take two lines in the column
            notes += rules.shape_skills(resume, output.jd_analysis, style)
        if fitted.removed:  # a specialty only a removed bullet showed leaves the line under the name too
            notes += rules.clean_specialties(resume, certification_names(output),
                                             validate.specialty(output.jd_analysis), result.prompt_version,
                                             domain=output.jd_analysis.domain, post=jd)
            notes += rules.fill_specialties(resume, output.jd_analysis, certification_names(output),
                                            validate.specialty(output.jd_analysis), result.prompt_version,
                                            domain=output.jd_analysis.domain, post=jd)
        tip = rules.notes_figure_tip(profile)
        if tip:
            notes.append(tip)
        await start_letter(resume, output)  # the final text: trimmed, or the shorter draft when it fits
        # fitted_pdf: the final resume's PDF as it was laid out to fit, with the preview's title and language
        fitted_pdf, pages = await asyncio.to_thread(make_pdf, resume, style, document)
        fits = pages <= TWO_PAGES
        steps.mark("pdf")

        if outcome.input_tokens == 0 and outcome.output_tokens == 0:
            try:
                if router.registry.get(outcome.final_model_id).provider != "fake":
                    notes.append("The provider did not report token usage, so the cost shown ($0) is unknown.")
            except KeyError:
                pass
        notes += title_notes
        if doubled:
            notes.append("Removed a repeated word: " + ", ".join(f"'{pair}'" for pair in doubled) + ".")
        result.resume = resume
        result.analysis = output.jd_analysis
        result.career_plan = output.career_plan
        # no rows to tick (result.certifications stays []): every certification the person saved is printed. The job
        # post's certifications the model listed are kept (never printed), so the checks after an edit or a new cover
        # letter keep their names out of the text too (cleaned as the rows' names were)
        listed = [name for name in (validate.clean_text(pick.name)[:validate.CERT_NAME_LIMIT].strip()
                                    for pick in output.certifications) if name]
        result.posting_certifications = listed[:MAX_CERTIFICATIONS]
        result.style, result.pages, result.fits, result.page_target = style, pages, fits, target
        # the final text and style, as saved: the preview and the first download are served without a new layout
        remember_resume_pdf(resume, style, document, fitted_pdf)
        result.served_model = outcome.served_model
        result.status = "ok"

        # --- the cover letter, written meanwhile from the final resume text; the checks that read only the resume run
        # while it is written (the resume's text no longer changes)
        checked = None
        if letter_task is not None:
            checked = resume_checks(result, jd)
            letter, why, letter_seconds = await letter_task
            steps.mark("cover letter wait")
            _absorb(outcome, letter_outcome)
            letter_absorbed = True
            if letter is not None:
                result.cover_letter = letter
            else:
                notes.append(why or "Cover letter failed.")
        run_checks(result, jd, checked)  # once, for both documents
        steps.mark("checks")
    except GenerationFailed as exc:
        if exc.outcome is not outcome:
            _absorb(outcome, exc.outcome)
        result.status, result.error = "error", str(exc)[:900]
    except (CostCapError, LLMError) as exc:
        result.status, result.error = "error", str(exc)[:900]
    except Exception as exc:  # never let one model's failure break a compare run
        log.exception("Unexpected error while tailoring with %s", model_id)
        result.status, result.error = "error", f"Unexpected error: {type(exc).__name__}: {str(exc)[:300]}"
    finally:
        if warming is not None and not warming.done():  # a connection still being opened is not waited for
            warming.cancel()
        if letter_task is not None:
            if not letter_task.done():  # the resume failed, or the job was cancelled: no letter without it
                letter_task.cancel()
                await asyncio.wait({letter_task})  # until it has stopped; its own error is never raised here
            if not letter_absorbed:  # what it sent is billed: the run's cost counts it
                _absorb(outcome, letter_outcome)
    if result.status != "ok":
        steps.mark("until it failed")

    result.notes = list(dict.fromkeys(notes))  # a fix noted on the draft and again on its rewrite: once
    result.attempts = outcome.attempts
    result.retries = outcome.retries
    result.fallback_chain = outcome.chain
    result.input_tokens = outcome.input_tokens
    result.output_tokens = outcome.output_tokens
    result.cost_usd = round(outcome.cost_usd, 6)
    result.latency_ms = int((time.perf_counter() - started) * 1000)
    result.timing = RunTiming(  # the steps so far: saving is not done yet
        steps=[(name, round(seconds, 3)) for name, seconds in steps.done], letter_seconds=round(letter_seconds, 2),
        calls=outcome.calls, total_seconds=round(steps.total(), 2),
        # why a fix was asked, only when one was sent (a polish pass the time limit skipped sends none)
        rewrite=list(rewrite_reasons) if any(call["kind"] in ("fill_lines", "tailor_revision")
                                             for call in outcome.calls) else [],
    )
    if save:
        db.save_run(result, profile_id, jd_hash(jd), user_id=user_id)
        steps.mark("saving")
    return result


async def _write_letter(
    router: Router, resume: Resume, analysis: JDAnalysis, *, jd: str, hints: str, facts: str, spelling: str,
    company_name: str, hiring_manager: str, model_id: str, allow_fallback: bool, outcome: Outcome,
    wait: float | None = None,
    pending_cost: float = 0.0, steps: Steps | None = None, sending: asyncio.Event | None = None, plan: str = "A",
) -> tuple[CoverLetter | None, str | None]:
    """The cover letter for a final resume: (letter, None), or (None, why no letter was written). It is written in one
    call from the job post, the job's needs (`analysis`), the computed `facts` and every bullet of the resume
    (prompts.cover_user), and the app's own fixes follow at no cost: dashes, names and numbers, the clearest hedges,
    the figures' shapes, the spelling. Never raises, so a letter never fails the resume it goes with; the reason
    starts with one of LETTER_NOTES, so a later letter can replace it. `outcome` gets what it spent. A model is waited
    for as long as for the resume (SWITCH_AFTER_SECONDS before the next model is tried); the last one `wait` seconds
    (LAST_MODEL_SECONDS when not given).
    `pending_cost`: spent on the draft, not saved yet, so the daily cost cap counts it. `steps` (the Add/Rewrite
    cover letter job's) gets a mark after each step. `sending` (a letter written inside a tailoring job) is set just
    before the model is asked, so the job starts its layout then.
    Cancelled while its call is on its way, it counts that call's prompt (the provider bills it), then stops.
    `plan`: the run's (Plan B: the original bullets' figures are the person's own too, validate.project_notes)."""
    style = spelling or "us"
    keep = validate.known_names(resume, analysis, company_name, hiring_manager)
    terms, roles = validate.skill_terms(resume, analysis), validate.role_terms(resume, analysis)
    exact = validate.posting_terms(analysis)
    posting = " ".join(sorted(validate.posting_figures(jd)))  # the post's own figures: a quote keeps its '38.0%'
    notes = validate.project_notes(resume.profile, plan)  # the person's project notes: their figures are their own
    employers = resume.profile.companies
    headline = validate.letter_title(resume, plan)  # the title the letter gives as the person's current one

    def mark(name: str) -> None:
        """A step of the Add/Rewrite job; a letter written inside a tailoring job marks none (it runs alongside)."""
        if steps is not None:
            steps.mark(name)

    def parse(data: dict) -> CoverLetter:
        raw = CoverLetterOut.model_validate(data)
        greeting, paragraphs, closing = validate.clean_cover_letter(raw.greeting, raw.paragraphs, raw.closing)
        paragraphs = rules.letter_fixes(paragraphs, analysis, jd, [company.name for company in employers],
                                        [item for group in resume.skills for item in group.skills])
        letter = CoverLetter(
            greeting=greeting, paragraphs=paragraphs, closing=closing,
            company_name=company_name, hiring_manager=hiring_manager,
        )
        validate.vary_letter_figures(letter, f"{hints}\n{facts}\n{notes}\n{posting}")  # a base in brackets at most once
        validate.spell_letter(letter, style, keep, terms, exact, roles)  # the run's style, its sign-off, CV or resume
        return letter

    attempts, calls = outcome.attempts, len(outcome.calls)  # before this letter
    system_prompt = user_prompt = ""
    try:
        chain = router.chain(model_id, allow_fallback)
        schema = strict_json_schema(CoverLetterOut)
        mark("cover models")
        system_prompt = cover_system(style)
        user_prompt = cover_user(jd, resume, analysis, company_name, hiring_manager, hints, facts, headline)
        mark("cover prompts")
        if sending is not None:
            sending.set()
        await generate_validated(
            router, chain, system=system_prompt, user=user_prompt,
            schema=schema, schema_name="cover_letter", parse=parse,
            # read only by the demo models, which have no prompt to read (never sent to a provider, saved with the
            # run or logged): what the letter is written from, as cover_user gives it; never the job post's link
            context={
                "company_name": company_name, "hiring_manager": hiring_manager,
                "target_role": analysis.target_role, "keywords": analysis.keywords,
                "must_haves": analysis.must_have_skills, "facts": facts, "jd": jd, "headline": headline,
                "jobs": [{"company": employers[exp.company_index].name,
                          "current": is_current(employers[exp.company_index], exp.company_index),
                          "bullets": list(exp.bullets)} for exp in resume.experience],
            },
            outcome=outcome, pending_cost=pending_cost,  # the cost cap's check before each call counts it
            # with a total `wait`, a backup letter model gets its turn after half of it
            switch_after=SWITCH_AFTER_SECONDS if wait is None else min(SWITCH_AFTER_SECONDS, wait / 2),
            last_after=LAST_MODEL_SECONDS if wait is None else wait,
        )
        mark("cover AI")
        took = [call["seconds"] for call in outcome.calls[calls:] if call["result"] == "ok"]
        if took:  # how long the next letter by this model is expected to take
            _LETTER_SECONDS[outcome.final_model_id] = took[-1]
        return outcome.value, None
    except asyncio.CancelledError:
        if outcome.attempts - attempts > len(outcome.calls) - calls:  # a call was on its way: its prompt was sent
            _stopped(outcome, router, "cover_letter", system_prompt, user_prompt)
        raise
    except GenerationFailed as exc:
        message = f"{LETTER_NOTES[0]}: {str(exc)[:200]}"
    except CostCapError as exc:
        message = f"{LETTER_NOTES[1]}: {str(exc)[:200]}"
    except Exception as exc:  # a letter never fails the resume it goes with
        log.exception("Unexpected error while writing a cover letter with %s", model_id)
        message = f"{LETTER_NOTES[0]}: unexpected error: {type(exc).__name__}: {str(exc)[:150]}"
    mark("cover AI failed")
    return None, message


@keeps_settings  # the Settings are read once, for the whole job
async def write_cover_letter(
    router: Router, db: Database, run_id: int, *, jd: str, model_id: str, user_id: int | None = None,
    steps: Steps | None = None, job_link: str = "",
) -> tuple[TailorResult, str | None]:
    """Write (or rewrite) the cover letter of a saved run.

    Returns (updated run, error). The caller has checked that the run exists and has a resume and analysis.
    The spend is saved as its own row dated today (task 'cover_letter'), so the daily cost cap counts it even
    when the run itself is from an earlier day; the run only shows it in cover_cost_usd. The run is read again
    before saving so that edits made on the Review page in the meantime are kept. `steps` (optional) gets a mark at
    the end of each step, for the job's timing line in the server log. With the time limit on (Settings), a model is
    waited for as long as for a resume. `job_link` (checked by the caller): the job post's link the page sent with
    the request, recorded on the run (a corrected link); "" keeps the run's own.
    """
    steps = steps or Steps()
    base = db.get_run(run_id)
    assert base is not None and base.resume is not None and base.analysis is not None
    outcome, notes, started = Outcome(), [], time.perf_counter()
    steps.mark("reading the run")
    letter, error = await _write_letter(
        router, base.resume, base.analysis, jd=jd, hints=base.hints, facts=base.facts, spelling=base.spelling,
        company_name=base.company_name or base.analysis.company, hiring_manager="",
        model_id=model_id, allow_fallback=True, outcome=outcome, steps=steps, plan=base.plan,
    )
    if error:
        notes.append(error)
    if outcome.attempts:
        db.save_run(TailorResult(
            requested_model=model_id, served_model=outcome.served_model, status="error" if error else "ok",
            error=error or "", input_tokens=outcome.input_tokens, output_tokens=outcome.output_tokens,
            cost_usd=round(outcome.cost_usd, 6), attempts=outcome.attempts, retries=outcome.retries,
            fallback_chain=outcome.chain, latency_ms=int((time.perf_counter() - started) * 1000),
            notes=[f"Cover letter for run {run_id}."],
        ), None, "", task="cover_letter", user_id=user_id)
    steps.mark("cost record")
    fresh = db.get_run(run_id) or base
    steps.mark("reading the run again")
    if job_link:
        fresh.job_link = job_link
    if letter is not None:
        fresh.cover_letter = letter  # replaces any earlier letter
    fresh.cover_cost_usd = round(fresh.cover_cost_usd + outcome.cost_usd, 6)
    fresh.notes = [n for n in fresh.notes if not n.startswith(LETTER_NOTES)]
    fresh.notes += notes
    if not fresh.jd:
        fresh.jd = jd
    run_checks(fresh, jd)  # recomputes all flags, so cover-letter flags are never duplicated
    steps.mark("checks")
    db.update_run(fresh)
    steps.mark("saving")
    return fresh, error
