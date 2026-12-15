import asyncio
import io
import itertools

import pytest
from docx import Document
from pypdf import PdfReader

from app.llm.base import LLMClient
from app.llm.fake_client import FakeClient
from app.pipeline import validate
from app.pipeline.tailor import run_tailor
from app.prompts import tailor_system
from app.render.docx import resume_docx
from app.render.pdf import display_url, render_resume_pdf
from app.schemas import FitStyle

from .test_validate import make_output


# ------------------------------------------------------------------ LinkedIn / website: short text, a real link
@pytest.mark.parametrize("raw,shown", [
    ("https://www.linkedin.com/in/taylor-quinn-127360365/", "linkedin.com/in/taylor-quinn-127360365"),
    ("www.linkedin.com/in/taylor/", "linkedin.com/in/taylor"),
    ("HTTP://WWW.Example.com/me", "Example.com/me"),
    ("linkedin.com/in/taylor", "linkedin.com/in/taylor"),
    ("", ""),
])
def test_display_url(raw, shown):
    assert display_url(raw) == shown


def test_pdf_links_the_full_address_and_prints_it_without_the_prefix(profile):
    """The email, LinkedIn and the website are links to the addresses as written (tests/test_contact_links.py), while
    the text stays short: the words 'LinkedIn' and 'Portfolio' (tests/test_header_links.py), with no https:// or www.
    that PDF viewers would turn into links on their own."""
    fancy = profile.model_copy(deep=True)
    fancy.contact.linkedin = "https://www.linkedin.com/in/taylor-quinn-127360365/"
    fancy.contact.website = "https://portfolio.example.com/"
    resume = validate.build_resume(fancy, make_output())
    pdf = render_resume_pdf(resume, FitStyle())[0]
    page = PdfReader(io.BytesIO(pdf)).pages[0]
    text = page.extract_text()
    assert [str(link.get_object()["/A"]["/URI"]) for link in page["/Annots"]] == [
        "mailto:jordan@example.com", "https://www.linkedin.com/in/taylor-quinn-127360365/",
        "https://portfolio.example.com/"]
    assert " · LinkedIn · Portfolio" in text and "linkedin.com" not in text and "portfolio.example.com" not in text
    assert "www." not in text and "http" not in text
    docx_text = "\n".join(p.text for p in Document(io.BytesIO(resume_docx(resume, FitStyle()))).paragraphs)
    assert " · LinkedIn · Portfolio" in docx_text and "www." not in docx_text
    assert resume.profile.contact.linkedin == "https://www.linkedin.com/in/taylor-quinn-127360365/"  # stored value unchanged


# ------------------------------------------------------------------ fewer metrics
def test_has_figure_ignores_plain_years():
    assert validate.has_figure("Cut runtime by 23.4%") and validate.has_figure("Supported 38 analysts")
    assert not validate.has_figure("Migrated the warehouse in 2021") and not validate.has_figure("Built pipelines")


def test_density_limits_per_role_and_overall(profile):
    out = make_output()
    out.sections.experience[0].bullets = ["Cut runtime by 23.4%", "Saved 17.8% of spend", "Served 38 analysts",
                                          "Saved $41,300 a year", "Built pipelines"]
    out.sections.experience[1].bullets = ["Cut runtime by 23.4%", "Saved 17.8% of spend", "Served 38 analysts",
                                          "Built pipelines"]
    out.sections.experience[2].bullets = ["Cut runtime by 23.4%", "Saved 17.8% of spend"]
    problems = validate.metric_density_problems(validate.build_resume(profile, out), "", "v54")  # a run made before v55
    assert any("Northwind Labs: 4 of 5" in p for p in problems)  # the current job may carry 3
    assert any("Contoso Systems: 3 of 4" in p for p in problems)  # every other job 2
    # each job's first and the figure bullets the rule allows (2 more in the current job, 1 more in every other) are
    # not counted in the share (prompt v38): only those over a job's limit, so here it adds nothing to the two above
    assert len(problems) == 2
    # since v55 every other job carries 1, its first: Fabrikam's second figure bullet is one too many there
    assert "Fabrikam: 2 of 2 bullets have figures" in validate.metric_density_problems(validate.build_resume(profile,
                                                                                                             out))
    out = make_output()
    out.sections.experience[0].bullets = ["Cut runtime by 23.4%", "Saved 17.8% of spend", "Served 38 analysts",
                                          "Built pipelines", "Moved the loads to Airflow"]  # 3 figures: allowed here
    out.sections.experience[1].bullets = ["Cut runtime by 23.4%", "Built pipelines", "Moved the loads to dbt"]
    assert validate.metric_density_problems(validate.build_resume(profile, out)) == []
    out.sections.experience[0].bullets = ["Cut runtime by 23.4%", "Served 7 schools", "Built pipelines"]
    assert validate.metric_density_problems(validate.build_resume(profile, out)) == []  # a small count is no figure


def test_prompt_asks_for_fewer_figures():
    text = tailor_system("estimate")
    # prompt v55: the most recent job 2 or 3 bullets with figures, every other job exactly 1, its first
    assert ('The most recent job (the one marked "Present (current role)" in <employers>, else the most recent) has '
            "2 or 3 bullets with figures: its first bullet gives two figures") in text
    assert "and 1 or 2 more of its bullets give one figure each" in text
    assert "Every other job has exactly 1 bullet with figures, its first, with its size and its result." in text
    assert "every other job has at most one more figure bullet" not in text


class Dense(LLMClient):
    """Writes a figure in every bullet first; spreads them out once told."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    async def generate_structured(self, **kwargs):
        self.calls += 1
        result = await self.inner.generate_structured(**kwargs)
        figures = itertools.cycle(["23.4%", "17.8%", "38", "21%", "1.7TB", "12.6%", "47", "8.3%", "19%", "26.1%",
                                   "13.7%", "29", "6.4%", "31.2%", "44", "16.9%", "27.3%", "33", "14.2%", "9.6%"])

        def bullet(i):
            return (f"Improved delivery of reporting stream {'abcdefghijklmnopqrstuvwxyz'[i]} by {next(figures)} by reworking its "
                    "batch schedule and adding checks to every load")

        if kwargs["schema_name"] == "tailor_revision":  # the fix keeps a figure only in each first bullet
            for edit in result.data["bullets"]:
                if edit["bullet_index"] == 0:
                    edit["text"] = bullet(0)
            return result
        for exp in result.data["sections"]["experience"]:
            for i in range(len(exp["bullets"])):
                exp["bullets"][i] = bullet(i)
        return result


def test_too_many_figures_trigger_one_rewrite(router, db, registry, profile, jd):
    client = Dense(FakeClient(registry.get("demo-concise")))
    router.overrides["demo-concise"] = client
    result = asyncio.run(run_tailor(router, db, profile=profile, profile_id=None, jd=jd, model_id="demo-concise"))
    assert result.status == "ok" and client.calls == 2 and result.retries == 1
    assert validate.metric_density_problems(result.resume) == []
    assert not any("Many bullets carry figures" in w for w in result.ats_warnings)
