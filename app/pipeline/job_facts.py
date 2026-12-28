"""Who is hiring, where a pasted job is done and what it pays, shown under the job box before tailoring. The rules
(app/parsing/job_post.py) answer at once; only a field they did not find (usually the company) is asked of the AI
afterwards, in one small call."""
from __future__ import annotations

import asyncio
import dataclasses
import logging

from ..config import PARSER_PRIORITY, RULES_READER
from ..llm.registry import ModelSpec
from ..llm.router import Router
from ..llm.schema import strict_json_schema
from ..parsing.resume_parser import record_cost
from ..prompts import job_facts_system, job_facts_user
from ..schemas import JobFacts
from ..storage.db import Database
from .generate import GenerationFailed, Outcome, record_sent

log = logging.getLogger(__name__)

FILL_TIMEOUT_SECONDS = 10.0  # an answer that takes longer is given up: the rules' answer stays
FILL_MAX_TOKENS = 4000  # the answer is a few lines; this leaves room for a little thinking


def fill_model(router: Router) -> str | None:
    """The model that looks for what the rules did not find: none with Settings > Base-resume reader "Rules only",
    else the reader chosen there, else the reader's own order (the cheapest first), never the bigger resume model."""
    settings = router.settings()
    if settings.get("parser_model") == RULES_READER:
        return None
    return router.default_model("parser") or router.registry.pick_default(PARSER_PRIORITY,
                                                                           settings["allowed_regions"])


def light_spec(spec: ModelSpec, max_tokens: int = FILL_MAX_TOKENS) -> ModelSpec:
    """The same model asked to think little: low effort (a lower setting is kept; none is added where the model has
    none, since its provider may refuse one), and a short answer (at most `max_tokens`, thinking included: the quick
    line fix of tailor.run_tailor asks for a little more room than the job post's reading)."""
    settings = dict(spec.settings)
    if spec.provider == "anthropic":
        settings["effort"] = "low"
    elif settings.get("reasoning_effort") not in (None, "minimal", "low"):
        settings["reasoning_effort"] = "low"
    settings["max_output_tokens"] = min(spec.max_output_tokens, max_tokens)
    return dataclasses.replace(spec, settings=settings)


async def fill_job_facts(router: Router, db: Database, jd: str, *, user_id: int | None = None) -> JobFacts:
    """The AI's reading of the post: one attempt, no busy rounds. Raises LookupError when no model may be asked,
    CostCapError, GenerationFailed (an error or an unusable answer), or TimeoutError after FILL_TIMEOUT_SECONDS. What
    was spent is recorded either way (task "job_facts")."""
    model_id = fill_model(router)
    if not model_id:
        raise LookupError("No model is chosen to read job posts.")
    system, user = job_facts_system(), job_facts_user(jd)
    outcome = Outcome(chain=[model_id], attempts=1)
    try:
        try:
            result, spec = await asyncio.wait_for(router.call(
                model_id, system=system, user=user, schema=strict_json_schema(JobFacts), schema_name="job_facts",
                context={"jd": jd}, light=light_spec), FILL_TIMEOUT_SECONDS)
        except TimeoutError:
            record_sent(outcome, router, model_id, system, user)  # the provider got the whole prompt
            raise
        outcome.add_usage(result.usage, spec.cost(result.usage))
        try:
            outcome.value = JobFacts.model_validate(result.data)
        except ValueError as exc:  # includes pydantic.ValidationError
            log.info("%s job_facts: unusable answer: %s", model_id, str(exc)[:200])
            raise GenerationFailed(f"{model_id}: unusable answer", outcome) from exc
        outcome.served_model = result.served_model
    finally:
        record_cost(db, model_id, outcome, user_id, task="job_facts")
    return outcome.value
