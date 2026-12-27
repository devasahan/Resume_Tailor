import os

os.environ.setdefault("FAKE_DELAY", "0")  # demo models answer instantly in tests

import pytest
from fastapi.testclient import TestClient

from app import auth
from app.llm.registry import Registry
from app.llm.router import Router
from app.main import create_app
from app.schemas import Company, Contact, Education, Profile
from app.storage.db import Database

SAMPLE_JD = (
    "Senior Data Engineer. You will build ETL pipelines with Python, SQL, Airflow and Spark on AWS and Snowflake, "
    "mentor engineers, and work with stakeholders. We use Agile, CI/CD and Docker. 5+ years of experience required."
)

SAMPLE_RESUME_TEXT = """Jordan Rivera
Austin, TX | jordan.rivera@example.com | (555) 010-2030 | linkedin.com/in/jordanrivera

EXPERIENCE
Northwind Labs | Remote
Mar 2022 - Present
Contoso Systems - Dallas, TX | Onsite  Jun 2019 - Feb 2022
Fabrikam Inc. (Hybrid)  Jul 2016 - May 2019

EDUCATION
University of Texas at Austin
B.S. in Computer Science, 2016
"""


@pytest.fixture
def profile() -> Profile:
    return Profile(
        name="Jordan Rivera",
        contact=Contact(email="jordan@example.com", phone="(555) 010-2030", linkedin="linkedin.com/in/jordanrivera", location="Austin, TX"),
        companies=[
            Company(name="Northwind Labs", start="Mar 2022", end="Present", mode="Remote"),
            Company(name="Contoso Systems", start="Jun 2019", end="Feb 2022", mode="Onsite", location="Dallas, TX"),
            Company(name="Fabrikam", start="Jul 2016", end="May 2019", mode="Hybrid"),
        ],
        education=[Education(school="University of Texas at Austin", degree="B.S.", field="Computer Science", end="2016")],
    )


@pytest.fixture
def jd() -> str:
    return SAMPLE_JD


@pytest.fixture
def db(tmp_path) -> Database:
    return Database(tmp_path / "test.db")


@pytest.fixture
def registry() -> Registry:
    return Registry.load()


@pytest.fixture
def router(registry, db) -> Router:
    return Router(registry, db)


ADMIN_EMAIL = "admin@example.com"
ADMIN_PASSWORD = "admin-test-password"
USER_PASSWORD = "user-test-password"


@pytest.fixture(autouse=True)
def fresh_model_memory(monkeypatch):
    """What a run remembers about the models (a resting model, the last rewrite's time) belongs to that test only."""
    from app.pipeline import generate

    monkeypatch.setattr(generate, "_RESTING_UNTIL", {})
    monkeypatch.setattr(generate, "_FOLLOW_UP_SECONDS", {})


@pytest.fixture(autouse=True)
def fresh_letter_times(monkeypatch):
    """How long the last cover letter took per model (a resume with a letter keeps that much of its time limit free)
    belongs to that test only."""
    from app.pipeline import tailor

    monkeypatch.setattr(tailor, "_LETTER_SECONDS", {})


@pytest.fixture(autouse=True)
def test_accounts(monkeypatch):
    """Test credentials for the admin account, never the developer's real .env values; a cheap scrypt setting
    so hashing does not slow the suite down."""
    monkeypatch.setenv("ADMIN_EMAIL", ADMIN_EMAIL)
    monkeypatch.setenv("ADMIN_PASSWORD", ADMIN_PASSWORD)
    monkeypatch.delenv("COOKIE_SECURE", raising=False)
    monkeypatch.setattr(auth, "SCRYPT_N", 2**4)


@pytest.fixture(autouse=True)
def no_kept_pdfs():
    """A resume or cover letter PDF kept in memory by one test (app/render/pdf.py) is never served in another."""
    from app.render.pdf import forget_resume_pdfs

    forget_resume_pdfs()


def log_in(client: TestClient, email: str, password: str) -> TestClient:
    response = client.post("/api/login", json={"email": email, "password": password})
    assert response.status_code == 200, response.text
    return client


def add_user(client: TestClient, email: str = "user@example.com", status: str = "active") -> int:
    """An account made directly in the database (as if signed up and approved)."""
    user_id = client.app.state.db.create_user(email, auth.hash_password(USER_PASSWORD), role="user", status=status)
    assert user_id is not None
    return user_id


@pytest.fixture
def client(tmp_path):
    """The web app on a fresh database, logged in as the admin. Uploads are read with the rules, so a developer's
    .env keys are never used."""
    db = Database(tmp_path / "api.db")
    db.set_settings({"parser_model": "rules"})
    return log_in(TestClient(create_app(db=db)), ADMIN_EMAIL, ADMIN_PASSWORD)


@pytest.fixture
def user_client(client):
    """A second browser on the same app, logged in as an approved user."""
    add_user(client)
    return log_in(TestClient(client.app), "user@example.com", USER_PASSWORD)


def _forget_measures() -> None:
    """Empty the caches that hold measures of the design new runs are laid out in (the page plan, the line widths, the
    demo model's tail widths)."""
    from app.llm import fake_client
    from app.pipeline import page_fit, rules

    page_fit._plan.cache_clear()
    page_fit._PLANNED.clear()
    rules._widths.cache_clear()
    fake_client._tail_width.cache_clear()
    fake_client._ending.cache_clear()


@pytest.fixture
def layout_three(monkeypatch):
    """New runs laid out in layout 3 (the Inter design before Item 18) for the length of a test: for tests of the page
    plan's and the trimming's own rules, whose drafts were made to fill or overflow that design's pages. The rules are
    the same in every layout; only how much a page holds differs (tests/test_new_design.py checks the new design)."""
    from app.pipeline import page_fit

    _forget_measures()
    monkeypatch.setattr(page_fit, "LAYOUT", 3)
    yield
    _forget_measures()
