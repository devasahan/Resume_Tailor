"""The automatic pick (the Tailor page's "Automatic" choice, Item 21): one short AI call reads the person's resumes that
are ready for Plan B next to one job post, and picks the one that fits the post best. The run then tailors that resume
with Plan B at once (app/main.py api_tailor, inside the run's background job, so the waiting screen covers it).

The model sees a short, numbered view of each resume (resume_view): job titles, employers, dates, bullets,
certifications and schools, never the person's name, contact details or links. When it cannot pick (an error, no
answer in time, an answer that names no resume in the list or scores another resume higher than the one it chose,
even when asked again), the resume that shares the most words with the post is used, with a note (FELL_BACK): the run
never fails because the pick did. What the pick spent counts in the run's cost
(tailor.run_tailor's `picked`)."""
from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass

from ..llm.base import LLMError
from ..llm.router import Router
from ..llm.schema import strict_json_schema
from ..prompts import pick_resume_system, pick_resume_user
from ..schemas import AutoPick, PickedScore, Profile, ResumePick
from .generate import (
    GenerationFailed,
    Outcome,
    add_call,
    generate_validated,
    record_sent,
)
from .job_facts import light_spec
from .page_fit import _words

log = logging.getLogger(__name__)

PICK_MAX_TOKENS = 1500  # the answer is a number, a sentence and a short list: a light call with little thinking
PICK_WAIT_SECONDS = 20.0  # how long each model's answer is waited for, before the next model in the chain is asked
PICK_SECONDS = 45.0  # the whole pick, every model and attempt included: then the word match decides
MAX_REASON_CHARS = 300
FELL_BACK = "The AI could not pick this time, so the resume that shares the most words with the job post was used."
ONLY_ONE = "It is your only resume that is ready for Plan B."
# An email address or a web address in a bullet: left out of the view, as the contact details are
_ADDRESS = re.compile(r"\S+@\S+\.\S+|(?:https?://|www\.)\S+", re.IGNORECASE)


@dataclass(frozen=True)
class Candidate:
    """One of the person's resumes that the pick may choose: its id, its name as the result shows it (candidate_names:
    the file name, told apart from another of the same name) and what it holds."""
    profile_id: int
    filename: str
    profile: Profile


def resume_view(profile: Profile) -> str:
    """The resume as the pick's model reads it: each job's title, employer and dates with its bullets, then the
    certifications and the schools. No name, no contact details and no links: each of those the text still holds (a
    bullet that names a web address) is taken out, only where it stands as a whole word. The town is never sent."""
    lines: list[str] = []
    for company in profile.companies:
        dates = " - ".join(part for part in (company.start, company.end) if part.strip())
        lines.append(" | ".join(part for part in (company.job_title.strip(), company.name.strip(), dates) if part))
        lines += [f"- {bullet}" for bullet in company.bullets]
    if profile.certifications:
        lines.append("Certifications: " + "; ".join(
            cert.name + (f" ({cert.issuer})" if cert.issuer.strip() else "") for cert in profile.certifications))
    for edu in profile.education:
        degree = " in ".join(part for part in (edu.degree.strip(), edu.field.strip()) if part)
        lines.append("Education: " + ", ".join(part for part in (degree, edu.school.strip(), edu.end.strip()) if part))
    text = _ADDRESS.sub("", "\n".join(lines))
    contact = profile.contact
    for private in (profile.name, contact.email, contact.phone, contact.linkedin, contact.github, contact.website):
        if private.strip():  # only where it stands alone: a short name never cuts a skill word ("Al" in "Alteryx")
            text = re.sub(rf"(?<![\w@./]){re.escape(private.strip())}(?![\w@./])", "", text)
    return text


def candidate_names(entries: list[dict]) -> list[str]:
    """How the pick names each resume (db.list_profiles entries) on the result, in its scores and in History: its file
    name, "saved profile" when it has none (as the Tailor page's list says). When two candidates have the same name,
    each also gets its top job title and its upload time ("resume.docx (Data Engineer, uploaded 2026-11-20
    10:00:00)"), and a number after that when even those are the same. The Tailor page names them the same way."""
    names = [entry["filename"] or "saved profile" for entry in entries]
    seen = Counter(names)
    for i, entry in enumerate(entries):
        if seen[names[i]] > 1:
            top = entry["profile"].companies[0] if entry["profile"].companies else None
            title = (top.job_title.strip() or top.name.strip()) if top else ""
            when = str(entry["created_at"])[:19].replace("T", " ")
            names[i] += f" ({title}, uploaded {when})" if title else f" (uploaded {when})"
    again = Counter(names)
    count: Counter = Counter()
    for i, name in enumerate(names):
        if again[name] > 1:
            count[name] += 1
            names[i] = f"{name} #{count[name]}"
    return names


def word_scores(candidates: list[Candidate], jd: str) -> list[int]:
    """Each resume's share of the post's words (0-100) that its view also has: the free pick when the AI's fails."""
    post = _words(jd)
    if not post:
        return [0] * len(candidates)
    return [round(100 * len(_words(resume_view(c.profile)) & post) / len(post)) for c in candidates]


def only_one(candidate: Candidate) -> AutoPick:
    """The pick when one resume is ready for Plan B: that one, with no AI call."""
    return AutoPick(profile_id=candidate.profile_id, filename=candidate.filename, reason=ONLY_ONE)


def _scored(candidates: list[Candidate], scores: dict[int, int]) -> list[PickedScore]:
    """The candidates with a score (by their place in the list), the highest first (the list's order on a tie)."""
    rows = [PickedScore(profile_id=c.profile_id, filename=c.filename, score=scores[i])
            for i, c in enumerate(candidates) if i in scores]
    return sorted(rows, key=lambda row: -row.score)


def _one_sentence(text: str) -> str:
    text = " ".join(text.split())[:MAX_REASON_CHARS].strip()
    return text if not text or text[-1] in ".!?" else text + "."


async def pick_resume(router: Router, candidates: list[Candidate], jd: str, model_id: str, *,
                      allow_fallback: bool = True) -> tuple[AutoPick, Outcome]:
    """(the pick, what its AI call spent) for two or more candidates, newest first, as the Tailor page lists them. One
    call on the resume model (`model_id`, then Settings > Fallback models unless `allow_fallback` is off), light and
    short: PICK_MAX_TOKENS, each model waited for PICK_WAIT_SECONDS and the whole pick PICK_SECONDS, with no rounds of
    asking a busy model again. Any failure gives the word match (word_scores) with the FELL_BACK note. The outcome
    holds the call's cost, tokens and timing entry ("resume_pick"), for the run to count."""
    views = [resume_view(c.profile) for c in candidates]
    outcome: Outcome = Outcome()
    system, user = pick_resume_system(), pick_resume_user(jd, views)

    def parse(data: dict) -> ResumePick:
        answer = ResumePick.model_validate(data)
        if not 1 <= answer.choice <= len(candidates):
            raise ValueError(f"choice {answer.choice} names no resume: give a number from 1 to {len(candidates)}")
        given = {row.index: row.score for row in answer.scores}
        if answer.choice in given and any(score > given[answer.choice] for score in given.values()):
            raise ValueError("choice must be the resume with the highest score")
        return answer

    try:
        await asyncio.wait_for(generate_validated(
            router, router.chain(model_id, allow_fallback), system=system, user=user,
            schema=strict_json_schema(ResumePick), schema_name="resume_pick", parse=parse,
            context={"jd": jd, "resumes": views}, outcome=outcome, switch_after=PICK_WAIT_SECONDS,
            last_after=PICK_WAIT_SECONDS, busy_give_up=0.0,
            light=functools.partial(light_spec, max_tokens=PICK_MAX_TOKENS),
        ), PICK_SECONDS)
    except TimeoutError:
        if outcome.on_its_way():  # the call on its way had sent its whole prompt, which the provider bills
            sent = record_sent(outcome, router, outcome.asking, system, user)
            add_call(outcome, outcome.asking, "resume_pick", max(0.0, time.perf_counter() - outcome.asking_since), sent,
                     "stopped")
        log.info("resume_pick: no answer within %.0fs: the word match picks", PICK_SECONDS)
    except (GenerationFailed, LLMError) as exc:  # the daily cost cap too: the run then stops at its own check
        log.info("resume_pick failed: the word match picks: %s", str(exc)[:300])
    except Exception:  # never let the pick fail the run
        log.exception("resume_pick: unexpected error: the word match picks")
    answer = outcome.value
    if isinstance(answer, ResumePick):
        scores = {row.index - 1: max(0, min(100, row.score)) for row in answer.scores}
        chosen = candidates[answer.choice - 1]
        return AutoPick(profile_id=chosen.profile_id, filename=chosen.filename, reason=_one_sentence(answer.reason),
                        scores=_scored(candidates, scores)), outcome
    words = word_scores(candidates, jd)
    best = max(range(len(candidates)), key=lambda i: (words[i], -i))  # the newest on a tie
    chosen = candidates[best]
    return AutoPick(profile_id=chosen.profile_id, filename=chosen.filename, fell_back=True, note=FELL_BACK,
                    scores=_scored(candidates, dict(enumerate(words)))), outcome
