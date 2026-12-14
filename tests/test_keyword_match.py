"""Keyword match over 80% (prompt v51): a first draft that shows under 80% of the job post's keywords and must-haves
(the Tailor page's chip, green from 80%) gets the one rewrite pass, which names the missing keywords and asks to work
them in where the candidate's work plausibly used them, never stuffed, never a certification, never a sentence of the
post. The prompt aims for 85% or more. Since prompt v55 that rewrite always runs, even past the time limit (the owner:
the first resume must already be strong)."""
import asyncio

import pytest

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import generate, tailor, validate
from app.pipeline.tailor import run_tailor
from app.prompts import PROMPT_VERSION, tailor_system
from app.schemas import Company, Profile

from .test_validate import make_output

# An invented post with 16 of the demo's keywords: the demo's first draft lists 12 of them (a draft short on room),
# so it matches 75%
BIG_POST = (
    "Backend Engineer at Fabrikam. You will design REST APIs and microservices in Go and Java, run them on Kubernetes "
    "and Docker in GCP, and store data in PostgreSQL, Redis and MongoDB. We stream events through Kafka and use "
    "GraphQL for our partner API. You care about Testing, Security, CI/CD and Linux."
)
SMALL_POST = "Data Engineer at Contoso. Build ETL pipelines with Python, SQL, Airflow and Spark on AWS and Snowflake."


@pytest.fixture
def quinn() -> Profile:
    return Profile(name="Taylor Quinn", companies=[
        Company(name="Northwind Labs", start="Apr 2022", end="Present", mode="Remote"),
        Company(name="Contoso", start="Jan 2019", end="Mar 2022", mode="Hybrid"),
        Company(name="Bluefin Commerce", start="Jun 2016", end="Dec 2018", mode="Onsite"),
    ])


class Recorded(LLMClient):
    """The demo model; every call's kind and prompt are kept, and a call can be made slow."""

    def __init__(self, inner, delays=None):
        self.inner, self.delays, self.calls = inner, delays or {}, []

    async def generate_structured(self, **kwargs):
        self.calls.append((kwargs["schema_name"], kwargs["user"]))
        await asyncio.sleep(self.delays.get(kwargs["schema_name"], 0.0))
        return await self.inner.generate_structured(**kwargs)

    def kinds(self):
        return [kind for kind, _user in self.calls]


def run(router, db, registry, profile, jd, model="demo-concise", delays=None, **kwargs):
    client = Recorded(FakeClient(registry.get(model)), delays)
    router.overrides[model] = client
    result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=jd, model_id=model, save=False,
                                    **kwargs))
    return result, client


def first_draft(router, db, registry, profile, jd, model="demo-concise"):
    """The demo's first draft, as the run's own checks read it (no rewrite pass, no time limit)."""
    out = FakeClient(registry.get(model))
    data = asyncio.run(out.generate_structured(
        system="", user="", schema={}, schema_name="tailor_output", max_tokens=1,
        context={"profile": profile.model_dump(), "jd": jd, "bullets": [4, 3, 3], "metrics": "estimate"}))
    return data.data


def test_the_prompt_asks_for_85_percent_since_v51():
    assert PROMPT_VERSION == "v55"
    system = tailor_system("estimate", "us")
    assert "85%" in system


def test_a_draft_under_80_percent_gets_the_rewrite_with_the_missing_keywords_named(router, db, registry, quinn):
    result, client = run(router, db, registry, quinn, BIG_POST)
    assert result.status == "ok"
    assert client.kinds() == ["tailor_output", "tailor_revision"]  # one rewrite, never a second
    [revision] = [user for kind, user in client.calls if kind == "tailor_revision"]
    assert "85%" in revision and "keywords" in revision
    for term in ("Testing", "Security", "CI/CD", "Linux"):  # the draft left these out
        assert f'"{term}"' in revision
    assert "certification" in revision.lower() and "copy" in revision.lower()
    assert result.coverage.score >= 0.85  # the demo's rewrite works them in
    assert not result.coverage.missing


def test_the_demo_draft_of_the_big_post_is_under_80_percent(router, db, registry, quinn):
    data = first_draft(router, db, registry, quinn, BIG_POST)
    listed = {skill.lower() for group in data["sections"]["skills"] for skill in group["skills"]}
    assert "linux" not in listed and "security" not in listed


def test_a_draft_at_80_percent_or_more_gets_no_keyword_rewrite(router, db, registry, quinn):
    result, client = run(router, db, registry, quinn, SMALL_POST)
    assert result.coverage.score >= 0.8
    revisions = [user for kind, user in client.calls if kind == "tailor_revision"]
    assert not any("of the job post's keywords" in user for user in revisions)


def test_the_keyword_fix_names_no_certification_and_only_missing_terms(profile):
    resume = validate.build_resume(profile, make_output())
    analysis = make_output().jd_analysis.model_copy(update={
        "keywords": ["Python", "SQL", "Airflow", "Kafka", "dbt", "CISSP", "Terraform"]})
    fix = tailor.keyword_feedback(resume, analysis, ["CISSP"])
    assert fix is not None
    assert '"Kafka"' in fix and '"dbt"' in fix and '"Terraform"' in fix and '"Airflow"' in fix
    assert "CISSP" not in fix and '"Python"' not in fix  # a certification is never asked for; found terms are not
    assert "85%" in fix
    assert "never" in fix and "list" in fix  # not stuffed


def test_a_match_of_80_percent_asks_nothing(profile):
    resume = validate.build_resume(profile, make_output())
    analysis = make_output().jd_analysis.model_copy(update={"keywords": ["Python", "SQL", "Airflow"],
                                                            "must_have_skills": ["Python", "SQL"]})
    assert validate.keyword_coverage(resume, analysis).score < 0.8  # Airflow is missing: 2 of 3
    assert tailor.keyword_feedback(resume, analysis, []) is not None
    analysis = analysis.model_copy(update={"keywords": ["Python", "SQL", "Spark", "Python 3", "SQL Server"]})
    resume.skills[0].skills += ["Spark", "Python 3"]  # 4 of 5 found: 80%
    assert validate.keyword_coverage(resume, analysis).score == pytest.approx(0.8)
    assert tailor.keyword_feedback(resume, analysis, []) is None


def test_only_runs_since_v51_ask_for_the_keyword_rewrite(profile):
    resume = validate.build_resume(profile, make_output())
    analysis = make_output().jd_analysis.model_copy(update={"keywords": ["Python", "SQL", "Kafka", "dbt"]})
    assert validate.keyword_gaps(resume, analysis) == ["Kafka", "dbt"]
    assert validate.keyword_gaps(resume, analysis, prompt_version="v51") == ["Kafka", "dbt"]
    assert validate.keyword_gaps(resume, analysis, prompt_version="v50") == []
    assert validate.keyword_gaps(resume, analysis, prompt_version="") == []


def test_the_keyword_rewrite_runs_past_the_time_limit(router, db, registry, quinn, monkeypatch):
    """With no time left for a rewrite, a draft under 80% still gets its keyword rewrite since prompt v55: the rewrite
    is required, so it is never skipped (a draft with only polish to do keeps the limit: tests/test_first_try.py)."""
    monkeypatch.setattr(generate, "MIN_FOLLOW_UP_SECONDS", 60.0)
    db.set_settings({"resume_time_limit_s": 10})
    result, client = run(router, db, registry, quinn, BIG_POST)
    assert result.status == "ok" and client.kinds() == ["tailor_output", "tailor_revision"]
    assert not any("rewrite pass was skipped" in note for note in result.notes)
    assert result.coverage.score >= 0.85
