"""The reviewer's rules for a one-page resume (prompt v38) that code keeps, on every draft, for free:

  * official_names: a tool written as its maker writes it, one way everywhere (PostgreSQL, pytest, GitHub, Node.js);
    the form the posting's analysis lists wins, else the posting's own form when it uses only another (an ATS matches
    it letter for letter, in any case: letter case alone never wins)
  * fix_numbers: numbers as numerals and every figure written one way (numerals.py)
  * summary_trim: a summary sentence of self-praise ("Brings sound tradeoff judgment ..."), or a 4th sentence, goes
    unless it holds a must-have's only mention
  * summary_tense: the summary's results in the past tense (prompt v45): a bare present verb at a sentence's start or
    after the employer ("At Northwind Labs, build ...", "Most recently at Northwind Labs, a health insurer, build ...")
    reads like an instruction, so it becomes "built"; a name or a noun there stays ("At Northwind Labs, Go services
    cut ...", "At Northwind Labs, review time halved.")
  * clean_specialties: the specialties after the title on the line under the name (prompt v45; 4 short areas since
    prompt v52, 3 at most before) are short areas the summary or a bullet shows, never a title, a level, a quality, a
    soft skill, a certification or a special posting title's specialty ('Voice' for a 'Voice AI Engineer' post: the
    bullets hold it), and since prompt v54 never an industry the job is not in ('Healthcare' for a sports-video post);
    fill_specialties: since prompt v56, with fewer than 4 left, the line takes the post's must-haves, then its
    keywords, that the summary or a bullet shows and that pass the same checks ('Agentic AI', 'RAG'), never the people
    or the practices the post names ('QA', 'documentation'), and a tool only when a bullet shows it
  * add_ai_coding_tools: every AI coding tool the bullets or the summary name is in the skills, right after the other
    one its row lists (prompt v54: 'Claude Code' after 'Copilot')
  * shape_skills: at most 3 rows of one line each as the PDF draws them, 27 items at most (prompt v43), the Languages
    row first (prompt v44: the row whose label names languages, else, for work built in code, one made of the items
    that are only language names, which then takes their main frameworks from a row too long for its line while it
    fits on its own): in each row the posting's terms first, its must-haves leading (job sites scan the skills list),
    then what the summary or a bullet shows, then the related tools no bullet shows; a phrase that describes work
    ('Voice Agent Evaluation') goes when the summary or a bullet shows it (the bullets hold the post's phrases), else
    last; a posting term cut for room, that no other item lists, stays in the room left on its row's line or takes
    the place of related tools in another row (never into or out of a languages row); a quality, soft skill, whole
    field or certification goes unless the posting asks for it or a bullet shows it

and the checks that ask for the rewrite pass, or warn the admin, when the model broke one: weak opening verbs ("Used",
"Supported", "Run"), bullets of 3 lines, a summary over 4 lines (over 3 in a run made before prompt v45), a bullet or
the summary whose last line is short (prompt v56: short_endings, measured as the PDF prints it), self-praise,
a summary that lists the skills, a summary that names too few of the post's must-haves or no figure (prompt v52), more
than one "so ..." ending in a job, a current job with too few figures.

The cover letter (prompt v48: plain, confident statements) gets the same care: letter_fixes writes its names and
numbers as the resume does and takes the clearest hedges out ("I believe that my work ..." -> "My work ...",
drop_hedges), and weak_letter_wording names what is left for the admin ("I hope", "I am writing to", "strong
communication skills").
"""
from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache

from ..render.pdf import MAX_SPECIALTIES, items_on_one_line
from ..schemas import CoverLetter, FitStyle, JDAnalysis, Profile, Resume, SkillGroup
from . import languages, tense
from .facts import is_current
from .numerals import normal
from .page_fit import design_style
from .spelling import us_text, us_word
from .validate import (
    _CREDENTIAL_SUFFIX,
    _PEOPLE_OR_DOCS,
    _QUALITY_WORDS,
    AMBIGUOUS_CREDENTIALS,
    COMMON_YEAR,
    CREDENTIAL_ABBREVIATIONS,
    FULL_LINES,
    JOB_MATCH,
    KNOWN_TOOLS,
    _sentence_pieces,
    _specialty_pattern,
    _title_opening,
    _unique,
    _without_level,
    evidence_text,
    fuller_summary,
    has_figure,
    made_since,
    mentions,
    names_certification,
    note_figures,
    specialty,
    stronger_summary,
    word_count,
)

# ---------------------------------------------------------------------- official names
# Each tool's official name and the forms models write instead. Only forms that can mean nothing else: 'Vault' or
# 'calendar' could be anything, so those are left to the prompt.
OFFICIAL_NAMES: dict[str, tuple[str, ...]] = {
    "PostgreSQL": ("Postgres", "Postgresql", "PostGres", "PostgreSql", "postgres", "postgresql"),
    "pytest": ("Pytest", "PyTest", "py.test"),
    "GitHub": ("Github", "github"),
    "GitHub Actions": ("Github Actions", "Github actions", "GitHub actions", "github Actions", "github actions"),
    "GitLab": ("Gitlab", "gitlab"),
    "JavaScript": ("Javascript", "javascript"),
    "TypeScript": ("Typescript", "typescript"),
    "Node.js": ("NodeJS", "NodeJs", "Nodejs", "nodejs", "Node.JS", "node.js"),
    "Next.js": ("NextJS", "NextJs", "Nextjs", "nextjs"),
    "HashiCorp": ("Hashicorp", "hashicorp"),
    "MongoDB": ("Mongodb", "MongoDb", "mongodb"),
    "MySQL": ("Mysql", "MySql", "mysql"),
    "GraphQL": ("Graphql", "GraphQl", "graphql"),
    "OpenAI": ("Openai", "OpenAi", "openai"),
    "LangChain": ("Langchain", "langchain"),
    "FastAPI": ("FastApi", "Fastapi", "fastapi"),
    "PyTorch": ("Pytorch", "pytorch"),
    "TensorFlow": ("Tensorflow", "tensorflow"),
    "DynamoDB": ("DynamoDb", "Dynamodb", "dynamodb"),
    "OpenTelemetry": ("Opentelemetry", "opentelemetry"),
    "OAuth": ("Oauth", "oauth"),
    "Elasticsearch": ("ElasticSearch", "elasticsearch"),
    "Datadog": ("DataDog", "datadog"),
    "BigQuery": ("Bigquery", "bigquery"),
    "NumPy": ("Numpy", "numpy"),
    "scikit-learn": ("Scikit-learn", "Scikit-Learn", "sklearn"),
    "macOS": ("MacOS", "MacOs", "macos"),
    "Salesforce": ("SalesForce", "salesforce"),
    "WordPress": ("Wordpress", "wordpress"),
    "Power BI": ("PowerBI", "PowerBi", "Powerbi"),
}


_TOOL = {form: canonical for canonical, aliases in OFFICIAL_NAMES.items() for form in (canonical, *aliases)}
# a form as its tool writes it: the first of the tool's forms that differs from it only by letter case, the official
# name first ('github' is GitHub, 'postgres' is Postgres), so letter case alone never makes a form win
_SPELLING = {form: next(f for f in (canonical, *OFFICIAL_NAMES[canonical]) if f.lower() == form.lower())
             for form, canonical in _TOOL.items()}
# any form, on its own (never inside a word, a path, a link or an address: 'github.com', 'postgres://'), the longest
# first, so 'GitHub Actions' is read as one name and never as 'GitHub'
_ANY_FORM = re.compile(r"(?<![\w./@#-])(?:" + "|".join(map(re.escape, sorted(_TOOL, key=len, reverse=True)))
                       + r")(?![\w/@#-]|\.\w|://)")


def _terms(analysis: JDAnalysis | None) -> list[str]:
    if analysis is None:
        return []
    return [*analysis.must_have_skills, *analysis.nice_to_have_skills, *analysis.keywords]


def _spellings_in(texts: list[str]) -> dict[str, list[str]]:
    """For each official name the texts use, the spellings of its forms they use, in order."""
    used: dict[str, list[str]] = {}
    for text in texts:
        for found in _ANY_FORM.finditer(text):
            spellings = used.setdefault(_TOOL[found.group(0)], [])
            if _SPELLING[found.group(0)] not in spellings:
                spellings.append(_SPELLING[found.group(0)])
    return used


def name_targets(analysis: JDAnalysis | None, posting: str = "") -> dict[str, str]:
    """For each official name, the form to write: the form the analysis lists (a must-have's first: coverage looks for
    it word for word), else the official one, unless the posting's text uses only another form, which then wins.
    Letter case never decides (an ATS matches a name in any case), and a form is written in its own case."""
    listed, used = _spellings_in(_terms(analysis)), _spellings_in([posting])
    targets = {}
    for canonical in OFFICIAL_NAMES:
        if canonical in listed:
            targets[canonical] = listed[canonical][0]
        elif canonical in used and canonical not in used[canonical]:
            targets[canonical] = used[canonical][0]
        else:
            targets[canonical] = canonical
    return targets


def _writing(analysis: JDAnalysis | None, posting: str) -> dict[str, str]:
    """How each form is written (name_targets); a form the analysis lists is never written as another one."""
    targets = name_targets(analysis, posting)
    listed = {spelling for spellings in _spellings_in(_terms(analysis)).values() for spelling in spellings}
    return {form: _SPELLING[form] if _SPELLING[form] in listed else targets[canonical]
            for form, canonical in _TOOL.items()}


def _named(text: str, writing: dict[str, str]) -> str:
    return _ANY_FORM.sub(lambda found: writing[found.group(0)], text)


def official_names(resume: Resume, analysis: JDAnalysis | None = None, posting: str = "") -> list[str]:
    """Every tool name in the headline and its specialties, the summary, skills, titles and bullets as name_targets
    says (PostgreSQL, not Postgres; pytest, not Pytest), one way everywhere; the skills are de-duplicated after. Never
    the fixed facts. Returns no notes: it changes how a name is written, never what is said."""
    writing = _writing(analysis, posting)
    resume.headline, resume.summary = _named(resume.headline, writing), _named(resume.summary, writing)
    resume.specialties = [_named(item, writing) for item in resume.specialties]
    for exp in resume.experience:
        exp.job_title = _named(exp.job_title, writing)
        exp.bullets = [_named(bullet, writing) for bullet in exp.bullets]
    seen: set[str] = set()
    for group in resume.skills:
        items = []
        for item in (_named(item, writing) for item in group.skills):
            if item.lower() not in seen:
                seen.add(item.lower())
                items.append(item)
        group.skills = items
    resume.skills = [group for group in resume.skills if group.skills] or resume.skills
    return []


# ---------------------------------------------------------------------- numbers
def _number_keep(analysis: JDAnalysis | None, companies: list[str], skills: list[str]) -> list[str]:
    """The phrases whose number words stay as written, in the resume, its warnings and the letter alike: the posting's
    terms ('three lines of defense'), the employers' names and the skills items ('five whys')."""
    return [*_terms(analysis), *companies, *skills]


def _resume_keep(resume: Resume, analysis: JDAnalysis | None) -> list[str]:
    """_number_keep with the resume's own employers and skills items (fix_numbers and number_words)."""
    return _number_keep(analysis, [company.name for company in resume.profile.companies],
                        [item for group in resume.skills for item in group.skills])


def fix_numbers(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """Numbers as numerals and figures one way (numerals.normal) in the headline, summary and bullets; a posting term
    or a skills item that holds a number word keeps it ('five whys'; 'two-phase commit' is a compound anyway). Returns
    no notes: how a number is written, never what it says."""
    keep = _resume_keep(resume, analysis)
    resume.headline, resume.summary = normal(resume.headline, keep), normal(resume.summary, keep)
    for exp in resume.experience:
        exp.bullets = [normal(bullet, keep) for bullet in exp.bullets]
    return []


def letter_fixes(paragraphs: list[str], analysis: JDAnalysis | None = None, posting: str = "",
                 companies: list[str] | None = None, skills: list[str] | None = None) -> list[str]:
    """A cover letter's paragraphs with the resume's official names and numbers (official_names, fix_numbers), so the
    two documents write them the same way; `companies` and `skills`: the resume's employers and skills items. Then its
    clearest hedges go (drop_hedges). Only a letter the AI wrote comes here: one changed through the editing API keeps
    its words as typed."""
    writing = _writing(analysis, posting)
    keep = _number_keep(analysis, list(companies or []), list(skills or []))
    return [drop_hedges(normal(_named(paragraph, writing), keep)) for paragraph in paragraphs]


def number_words(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """Texts that still write a number as a word or a figure another way (a hand edit): for the admin's warnings. What
    fix_numbers keeps on purpose is never listed: a posting term ('three lines of defense', from `analysis`), an
    employer's name or a skills item ('five whys')."""
    keep = _resume_keep(resume, analysis)
    texts = [resume.summary, *(bullet for exp in resume.experience for bullet in exp.bullets)]
    return [text for text in texts if normal(text, keep) != text]


# ---------------------------------------------------------------------- the summary
# 'Brings 8 years of ... experience', 'Brings nearly a decade of ...', 'Recognized with the 2025 ... Award': facts, no
# praise ('Brings deep experience ...' says nothing measured: it is praise)
SELF_PRAISE = re.compile(
    r"^\s*(?:brings|bringing)\b(?!\s+(?:[\w-]+\s+){0,2}(?:\d|decades?\b))"
    r"|^\s*(?:recognized|recognised)\b(?!\s+(?:with|by)\b|\s+(?:[\w-]+\s+){0,2}\d)"
    r"|^\s*(?:known|passionate|dedicated|proven)\b"
    r"|\b(?:sound|strong|excellent|exceptional|outstanding|proven|solid|keen|superb)\s+(?:[\w-]+\s+){0,2}"
    r"(?:judgment|judgement|communication|communicator|leadership|track\s+record|abilit(?:y|ies)|skills|work\s+ethic"
    r"|eye\s+for|instincts?)\b"
    r"|\b(?:results[- ]driven|detail[- ]oriented|team\s+player|self[- ]starter|go[- ]getter|highly\s+motivated"
    r"|hard[- ]working|passionate\s+about|track\s+record\s+of)\b",
    re.IGNORECASE)
MAX_SUMMARY_SENTENCES = 3
# 'U.S.', 'e.g.', 'vs.', 'etc.', 'Mt.', 'Dr.', 'Inc.', 'Jr.', 'No.', the 'T.' of a name: a full stop that ends no
# summary sentence, whatever follows it
_ABBREVIATION = re.compile(
    r"(?<![\w.])(?:(?:[A-Za-z]\.){2,}|[A-Z]\.|(?:vs|etc|Mt|St|Dr|Mr|Mrs|Ms|Inc|Ltd|Co|Corp|Jr|Sr|No)\.)$")


def _sentence_parts(text: str) -> list[list[str]]:
    """The text's sentences, each as its pieces and the spaces between them (validate._sentence_pieces): a piece after
    an abbreviation or an initial ('U.S. Army', 'e.g. React', 'T. Quinn') belongs to the same sentence."""
    pieces = _sentence_pieces(text)
    parts: list[list[str]] = []
    for index in range(0, len(pieces), 2):
        if not pieces[index].strip():  # the space at the end: no piece
            continue
        if parts and _ABBREVIATION.search(parts[-1][-1]):
            parts[-1] += [pieces[index - 1], pieces[index]]
        else:
            parts.append([pieces[index]])
    return parts


_OPENING_WORD = re.compile(r"\s*([A-Z][a-z]+)(?=\s)")  # never a name's possessive ('T. Read's team')
_TITLE = re.compile(r"(?<![\w.])(?:Mt|St|Dr|Mr|Mrs|Ms)\.$")  # a name follows a title ('Dr. Read'), never a sentence


def _past_verb_opens(piece: str) -> bool:
    """The piece opens with a listed verb in the past tense, a word on its own ('Built the', 'Led 9', 'Cut
    settlement'): a sentence of its own."""
    word = _OPENING_WORD.match(piece)
    return word is not None and (us_word(word.group(1)) in tense.PAST_TO_BASE or word.group(1).lower() in tense.SAME)


def _summary_parts(text: str) -> list[list[str]]:
    """_sentence_parts, with a sentence that opens with praise cut where a piece after its abbreviation opens with a
    past-tense verb ('Known for calm leadership at Contoso Inc. Built the ledger API ...': a new sentence began at
    'Built' for sure); never after a title ('... with Dr. Read on the ledger API')."""
    parts = []
    for pieces in _sentence_parts(text):
        while SELF_PRAISE.search(pieces[0]):
            cut = next((k for k in range(2, len(pieces), 2)
                        if _past_verb_opens(pieces[k]) and not _TITLE.search(pieces[k - 2])), None)
            if cut is None:
                break
            parts.append(pieces[:cut - 1])
            pieces = pieces[cut:]
        parts.append(pieces)
    return parts


def self_praise(summary: str) -> list[str]:
    """The summary's sentences (as summary_trim reads them, _summary_parts) that praise the candidate or name qualities
    instead of showing them. A sentence that runs on after an abbreviation or an initial counts when any of its pieces
    praises ('... in Python and R. Known for ...': SELF_PRAISE's openers count at the start of a piece only), and it is
    named whole."""
    return ["".join(parts) for parts in _summary_parts(summary)
            if any(SELF_PRAISE.search(piece) for piece in parts[0::2])]


MAX_NOTE_QUOTE = 80


def _quote(sentence: str) -> str:
    """A removed sentence as the note names it: whole up to 80 characters, else cut after a whole word, with '...'
    ('from 140 to 12' is never shown as 'from 14')."""
    text = sentence.strip()
    if len(text) <= MAX_NOTE_QUOTE:
        return f"'{text}'"
    return "'" + text[:MAX_NOTE_QUOTE + 1].rsplit(" ", 1)[0].rstrip(",;:") + "...'"


def summary_trim(resume: Resume, analysis: JDAnalysis | None = None) -> list[str]:
    """A summary of at most 3 sentences without self-praise: a praising sentence ('Brings strong judgment to every
    project.'), then any sentence after the 3rd, is removed whole unless it holds a must-have's only mention in the
    summary and the bullets; at least 2 sentences always stay. An abbreviation or an initial ends no sentence ('U.S.
    Army'), unless praise ends with it and a past-tense verb follows ('... at Contoso Inc. Built the ledger API ...',
    see _summary_parts). Other praise that runs on after one into more than praise stays for the rewrite pass
    (self_praise names it), as whether a new sentence began there is unknown; past 3 sentences, though, a sentence that
    opens with praise goes before the last real one. Returns a note when one went."""
    parts = _summary_parts(resume.summary)
    sentences = ["".join(pieces) for pieces in parts]
    must = list(analysis.must_have_skills) if analysis else []
    bullets = "\n".join(bullet for exp in resume.experience for bullet in exp.bullets)

    def needed(index: int, kept: list[int]) -> bool:
        rest = " ".join(sentences[i] for i in kept if i != index) + "\n" + bullets
        return any(mentions(sentences[index], term) and not mentions(rest, term) for term in must)

    kept = list(range(len(sentences)))
    removed = []
    # praise and nothing else: a sentence on its own, or praise that runs on into more praise after an abbreviation
    for index in [i for i in kept if all(SELF_PRAISE.search(piece) for piece in parts[i][0::2])]:
        if len(kept) > 2 and not needed(index, kept):
            kept.remove(index)
            removed.append(sentences[index])
    # past 3 sentences, one that opens with praise and runs on goes first: a sentence has to go, and the rewrite pass
    # would change that one anyway
    for index in [i for i in kept if len(parts[i]) > 1 and SELF_PRAISE.search(parts[i][0])]:
        if len(kept) > MAX_SUMMARY_SENTENCES and not needed(index, kept):
            kept.remove(index)
            removed.append(sentences[index])
    for index in reversed(kept[MAX_SUMMARY_SENTENCES:]):
        if len(kept) > MAX_SUMMARY_SENTENCES and not needed(index, kept):
            kept.remove(index)
            removed.append(sentences[index])
    if not removed:
        return []
    resume.summary = " ".join(sentences[i].strip() for i in kept)
    return ["Summary: removed " + "; ".join(_quote(s) for s in removed) + " (self-praise, or more than 3 sentences)."]


# 'At Northwind Labs, ' before a summary sentence's verb (prompt v45: 'At Northwind, built ..., cutting ...'): any short
# place before a comma ('At Contoso's claims team, '), with a legal form after its own comma ('At Fabrikam, Inc., ') and
# what the employer is after another ('At Northwind Labs, a health insurer, '); a word of time or the role may come
# first, up to the first 'at' ('Most recently at ...', 'Earlier, at ...', 'As AI Engineer at ...', 'In 2024 at ...').
# Only an opening that names its place with 'at': after 'In 2024, ' or 'As a result, ' a noun is as likely ('In Go
# and Python, review tooling cut ...')
_AT_EMPLOYER = re.compile(
    r"(?:(?:most\s+recently|more\s+recently|recently|earlier|previously|before\s+that|also)\b,?\s+)?"
    r"(?:(?:as|in)\s+(?:(?!\bat\b)[^,;:!?]){1,60}?\s)?at\s+[^,;:!?]{1,80}?"
    r"(?:,\s*(?:inc|llc|ltd|limited|plc|gmbh|corp|corporation|co|company|s\.?a|ag|b\.?v|n\.?v|pty|llp|lp)\.?)?"
    r"(?:,\s+(?P<about>(?:a|an|the)\s[^,;:!?]{1,60}?))?,\s+", re.IGNORECASE)
# a result whose subject opens with a verb's form ('review tooling cut triage time from 46 to 19 minutes', 'deploy
# frequency doubled.'): one word or two, then 'cut ... from <figure>' or a word in -ed that ends the clause
_SUBJECT_FIRST = re.compile(
    r"[A-Za-z][\w-]*(?:\s+(?!(?:" + "|".join(sorted(tense._NOT_SUBJECT)) + r")\b)[a-z][\w-]*)?\s+"
    r"(?:cut\s[^,;:.!?]{0,60}?\bfrom\s+[$\u20ac\u00a3]?\d|[a-z]{2,}[^\We]ed\s*(?:[,;:.!?]|$))")
MAX_VERBS_READ = 8  # the opening words the note compares: a verb and those joined to it ('Design, build and run')


def _name_first(text: str) -> bool:
    """After an opening, a word in capitals starts a name, never a verb ('At Northwind Labs, Go services cut ...', 'Step
    Functions workflows ...', 'Excel reports ...'), unless an object follows it: a verb the model wrote in capitals
    ('At Northwind Labs, Build the claims agent ...')."""
    words = text.split(None, 2)
    return text[:1].isupper() and not (len(words) > 1 and words[1] in tense._OBJECT_START)


def summary_tense(resume: Resume) -> list[str]:
    """The summary's results in the past tense (prompt v45): a sentence whose verb, at its start or after the employer
    ('At Northwind Labs, ', 'Most recently at Northwind Labs, a health insurer, ', see _AT_EMPLOYER), is a listed
    present one gets the past tense (tense.past_opening: 'At Northwind Labs, build the intake service ...' -> 'At
    Northwind Labs, built the intake service ...', 'Lead the ...' -> 'Led the ...'), as a bare verb reads like an
    instruction. Whatever past_opening leaves whole stays: a noun opening, another verb phrase in the same form,
    anything that is not a listed verb ('At Northwind Labs, the team ...'); so do a name after the opening ('At
    Northwind Labs, Go services cut ...', _name_first), a result whose subject opens with a verb's form ('At Northwind
    Labs, review time halved.', _SUBJECT_FIRST), a sentence whose verb comes before its second comma ('At Northwind
    Labs, the claims agent cut handle time, review backlog and churn') and the sentence that opens with the headline's
    title ('Lead Platform Security Engineer with 9+ years ...'). Each sentence is read on its own (_sentence_parts),
    and its opening only within about 250 characters (_AT_EMPLOYER), so the scan stays linear. Returns a note naming
    the verbs changed, or none."""
    title = _title_opening(resume.headline) if resume.headline.strip() else None
    sentences, changed = [], []
    for pieces in _sentence_parts(resume.summary):
        sentence = "".join(pieces)
        if title is None or not title.match(sentence):
            found = _AT_EMPLOYER.match(sentence)
            if found and found.group("about") and tense._PAST_FORM.search(found.group("about")):
                found = None  # no description of the employer: a clause with its own verb ('the claims agent cut ...')
            start = found.end() if found else 0
            rest = sentence[start:]
            if (start and _name_first(rest)) or _SUBJECT_FIRST.match(rest):
                new = rest  # a name, or a subject with its own verb ('Go services cut ...', 'review time halved.')
            else:
                new = tense.past_opening(rest)
            if new != rest:
                pairs = zip(rest.split(None, MAX_VERBS_READ)[:MAX_VERBS_READ],
                            new.split(None, MAX_VERBS_READ)[:MAX_VERBS_READ])
                changed += [f"'{old.strip(',.;:')}' as '{now.strip(',.;:')}'" for old, now in pairs if old != now]
                sentence = sentence[:start] + new
        sentences.append(sentence)
    if not changed:
        return []
    resume.summary = " ".join(sentence.strip() for sentence in sentences)
    verbs = ", ".join(dict.fromkeys(changed))
    return [f"Summary: wrote {verbs} in the past tense, so it reads as a result, not an instruction."]


def summary_skill_items(resume: Resume) -> list[str]:
    """The skills items the summary names, in the order the skills list them."""
    return [item for group in resume.skills for item in group.skills if mentions(resume.summary, item)]


# Since prompt v52 the summary names the post's must-have tools inside what was built or done (the owner's model): at
# most 5 in one sentence and 10 in all; more is a list ('Built Python, SQL, Spark, Kafka, dbt and Airflow pipelines')
MAX_SUMMARY_SKILLS, MAX_SENTENCE_SKILLS = 10, 5
# ... and in a run made with prompts v45-v51, the post's two areas, then one or two tools for each of its two results:
# 6 in all, 3 in one sentence ('with 9+ years in Python, SQL, Airflow and Spark' was a list)
SUMMARY_SKILLS_V45, SENTENCE_SKILLS_V45 = 6, 3


def summary_skill_list(resume: Resume, prompt_version: str | None = None) -> list[str]:
    """The skills items the summary names when it lists the skills again, else none: more than 5 in one sentence (that
    sentence's: 'Built Python, SQL, Spark, Kafka, dbt and Airflow pipelines.'), or more than 10 in all. Prompt v52 asks
    for the post's must-have tools inside what was built or done, so 5 in a sentence is the summary it asks for, not a
    list. A run made before it (`prompt_version`; None: a new run) keeps its own limits: 3 in one sentence and 6 in
    all, as prompt v45 asked for the post's two areas and one or two tools for each of its two results."""
    most, in_one = ((MAX_SUMMARY_SKILLS, MAX_SENTENCE_SKILLS) if stronger_summary(prompt_version)
                    else (SUMMARY_SKILLS_V45, SENTENCE_SKILLS_V45))
    items = summary_skill_items(resume)
    if len(items) > most:
        return items
    for pieces in _sentence_parts(resume.summary):
        named = [item for item in items if mentions("".join(pieces), item)]
        if len(named) > in_one:
            return named
    return []


# Prompt v52: the summary names at least this many of the post's must-haves that the bullets show (all of them when
# the bullets show fewer), as hands-on work
MIN_SUMMARY_MUST_HAVES = 3
# The years of experience as the facts write them ('9+ years', '5+ years building data platforms'), never the result
# the summary repeats from a bullet ('Moved 15 years of billing records ...')
_YEARS_FIGURE = re.compile(r"(?<![\w.,])\d{1,2}\+\s*(?:years?|yrs?)\b", re.IGNORECASE)


def summary_strength(resume: Resume, analysis: JDAnalysis | None,
                     prompt_version: str | None = None) -> tuple[list[str], list[str], bool] | None:
    """What a summary of a run made since prompt v52 (None: a new run) lacks for the post, as the SUMMARY rule asks:
    (the must-haves it names, those the bullets show that it does not, no figure) when it names fewer than 3 of the
    post's must-haves that the bullets show (or fewer than all of them, when the bullets show fewer), or gives no
    figure while the bullets give some (its years of experience are no such figure: _YEARS_FIGURE); None when it is
    strong enough, for an older run, or without an analysis. A must-have that names the specialty of a special posting
    title ('voice agents' for a 'Voice AI Engineer' post) is never asked for: it belongs only in the bullets. Read by
    the rewrite pass's soft list (tailor.reviewer_feedback)."""
    if analysis is None or not stronger_summary(prompt_version):
        return None
    bullets = "\n".join(bullet for exp in resume.experience for bullet in exp.bullets)
    niche = [_specialty_pattern(part) for part in _SPECIALTY_JOIN.split(specialty(analysis)) if part.strip()]
    shown = [term for term in _unique(analysis.must_have_skills)
             if mentions(bullets, term) and not any(pattern.search(term) for pattern in niche)]
    named = [term for term in shown if mentions(resume.summary, term)]
    few = len(named) < min(MIN_SUMMARY_MUST_HAVES, len(shown))
    no_figure = (not has_figure(_YEARS_FIGURE.sub(" ", resume.summary))
                 and any(has_figure(bullet) for exp in resume.experience for bullet in exp.bullets))
    if not few and not no_figure:
        return None
    return named, [term for term in shown if term not in named], no_figure


# ---------------------------------------------------------------------- the cover letter's voice
_HEDGE_ADVERB = r"(?:truly|really|firmly|genuinely|strongly)"
_CONTRACTED = r"(?:['\u2019](?:m|ve|d|ll|re|s))?\s"  # a subject may carry its verb: "I'm", "we've", "it's"
_AFTER_THAT = rf"(?:I|my|your|our|this|these|the|we|it|its){_CONTRACTED}"  # what starts the clause after 'that'
_STARTS_CLAUSE = rf"(?:I|my|your|our|we){_CONTRACTED}"  # ... and with no 'that': never 'I believe the numbers.'
# 'I believe that my work ...', 'I am confident I can ...': a hedge in front of a whole clause. Taken out only where
# what is left says the same thing plainly: at the start of a sentence or of a clause (after '; ', ': ', 'and', 'but'
# or 'so'), before 'that' and a subject, or before a subject that can only start a clause ('I', 'my', 'your', 'our',
# 'we'), with at least 3 words after it; after ', ' only before 'I', so the words before the comma still tell of the
# person ('As a data engineer, I am confident that I can ...' -> 'As a data engineer, I can ...', never 'As a data
# engineer, my experience fits ...'). 'I believe in small, tested changes', 'I believe it.', 'I believe the numbers.',
# 'I think about failure modes' and 'I am confident in my SQL work' say something else and stay, and so does 'I feel'
# with no 'that' before 'my', 'your' or 'our', which may start what is felt ('I feel my best when ...', 'I feel your
# pain'); before 'I' or 'we' it goes ('I feel we can ship ...' -> 'We can ship ...').
_HEDGE_WORDS = rf"I(?:(?:\s+{_HEDGE_ADVERB})?\s+(?:believe|think|feel)|\s+am\s+confident|['\u2019]m\s+confident)\s+"
_HEDGE = re.compile(
    r"(?:(?:^|(?<=[.!?]\s)|(?<=[;:]\s)|(?<=\b[Aa]nd\s)|(?<=\b[Bb]ut\s)|(?<=\b[Ss]o\s))"
    rf"{_HEDGE_WORDS}(?:that\s+(?={_AFTER_THAT})|(?<!feel\s)(?={_STARTS_CLAUSE})|(?=(?:I|we){_CONTRACTED}))"
    rf"|(?<=,\s){_HEDGE_WORDS}(?:that\s+)?(?=I{_CONTRACTED}))"
    r"(?=\S+(?:\s+\S+){2})")


def drop_hedges(paragraph: str) -> str:
    """A paragraph of an AI-written cover letter without its clearest hedges (_HEDGE): 'I believe my experience with
    Airflow makes ...' -> 'My experience with Airflow makes ...', 'I am confident that I can cut ...' -> 'I can cut
    ...', '..., and I believe your team needs ...' -> '..., and your team needs ...'. The word that now starts a
    sentence gets its capital. A hedge that cannot be taken out safely stays, and weak_letter_wording names it."""
    parts, last = [], 0
    for found in _HEDGE.finditer(paragraph):
        parts.append(paragraph[last:found.start()])
        last = found.end()
        if found.start() == 0 or paragraph[found.start() - 2] in ".!?":  # a sentence starts here
            parts.append(paragraph[last].upper())
            last += 1
    return "".join(parts) + paragraph[last:]


# What the cover letter prompt's CONFIDENT VOICE rule forbids: a hedge ('I believe', 'I think', 'I feel'; never 'I
# believe in ...' or 'I think about ...'), a wish ('I hope', 'I would love'), a feeling in place of a fact ('I am
# confident', 'I am excited'), the stock opening 'I am writing to', and 'I might', 'I could' (never 'I could not'),
# 'perhaps', 'potentially'
WEAK_LETTER = re.compile(
    rf"\bI\s+(?:{_HEDGE_ADVERB}\s+)?(?:believe|think|feel)\b(?!\s+(?:in|about|of)\b)"
    r"|\bI\s+(?:hope|would\s+love)\b|\bI['\u2019]d\s+love\b"
    r"|\bI(?:\s+am|['\u2019]m)\s+(?:confident|excited|eager|thrilled|writing\s+to)\b"
    r"|\bI\s+would\s+welcome\s+the\s+(?:opportunity|chance)\b|\bI\s+(?:might|could)\b(?!\s+not\b)"
    r"|\b(?:perhaps|potentially)\b", re.IGNORECASE)


# What the post asks for, said back as the post says it (prompt v48, paragraph 2): 'Your post asks for strong SQL
# skills.', 'It also asks for a proven track record ...', 'You want a detail-oriented engineer.', 'Your second
# requirement is ...'. An ask is 'asks for', 'looking for' or 'calls for' anywhere; 'needs', 'wants', 'requires' and
# the like only as the verb of 'you', 'they', 'it' or the post, the job, the role, the team or the company, with its
# object after it (never the noun in 'I understand your needs and bring ...', 'the needs of your team with ...' or
# 'what your post needs: ...'); or 'need is', 'requirement is', 'needs are', 'requirements are' (never 'what your
# team needs is ...')
_POST_ASKS = re.compile(
    r"\b(?:asks?|asked|asking|looks?|looking|calls?|calling)\s+for\b"
    r"|\b(?:you|they|it|post|posting|job|role|team|company|description|listing|opening)(?:['\u2019](?:re|ll))?"
    r"(?:\s+(?:also|are|is|will)){0,2}\s+(?:wants?|needs?|requires?|seeks?|seeking|expects?|mentions?|lists?|names?"
    r"|stresses|puts?)\b(?=\s+(?!(?:and|or|of|is|are|to|that|which|in|at|on|with|by|from|for)\b)\w)"
    r"|\b(?:need|requirement)\s+is\b|\b(?:needs|requirements)\s+are\b", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:I|my|me|mine)\b", re.IGNORECASE)


def _praise(sentence: str) -> list[str]:
    """SELF_PRAISE in one sentence of a letter, but not the words of what the post asks for (_POST_ASKS) when no 'I',
    'my', 'me' or 'mine' comes between the ask and them: 'strong SQL skills' in 'Your post asks for strong SQL
    skills.' is the post's requirement; in 'I bring strong SQL skills.' and 'Your post asks for SQL, and I bring
    strong SQL skills.' it is praise. Each pattern reads the sentence once, so a long text takes linear time."""
    asks = [ask.end() for ask in _POST_ASKS.finditer(sentence)]
    persons = [person.start() for person in _FIRST_PERSON.finditer(sentence)]
    found = []
    for match in SELF_PRAISE.finditer(sentence):
        ask = bisect_right(asks, match.start())  # the asks that end before the praise
        if ask and bisect_left(persons, asks[ask - 1]) == bisect_left(persons, match.start()):
            continue  # no 'I' or 'my' since the last ask: the post's own words
        found.append(match.group(0).strip())
    return found


def weak_letter_wording(letter: CoverLetter) -> list[str]:
    """A cover letter's wording that sounds unsure (WEAK_LETTER) and its praise a reader cannot check (SELF_PRAISE,
    sentence by sentence: 'strong communication skills', 'proven track record'; never the post's words for what it
    asks for, _praise), each with its paragraph, for the admin's warning: "'I hope' (paragraph 4)". Kept apart from
    validate.cover_plain_problems, which names what sounds machine-written."""
    found = []
    for number, paragraph in enumerate(letter.paragraphs, 1):
        found += [f"'{match.group(0)}' (paragraph {number})" for match in WEAK_LETTER.finditer(paragraph)]
        found += [f"'{praise}' (paragraph {number})"
                  for sentence in _sentence_pieces(paragraph)[0::2] for praise in _praise(sentence)]
    return list(dict.fromkeys(found))


# ---------------------------------------------------------------------- skills
MAX_SKILL_ROWS = 3


def _rank(item: str, analysis: JDAnalysis | None) -> int:
    """0 a must-have, 1 a nice-to-have, 2 one of the posting's keywords, 3 anything else."""
    if analysis is None:
        return 3
    for rank, terms in enumerate((analysis.must_have_skills, analysis.nice_to_have_skills, analysis.keywords)):
        if any(item.lower() == term.lower() or mentions(item, term) or mentions(term, item) for term in terms):
            return rank
    return 3


MAX_SKILL_ITEMS = 27  # 3 full rows of about 8 (prompt v43: 21-27 in total)
# in a row, after the posting's terms (_rank 0-2): what a bullet shows, then the related tools no bullet shows, then
# a phrase that describes work no bullet shows (_concept), which a full row cuts first
SHOWN, RELATED, PHRASE = 3, 4, 5
# Soft skills and traits: something a person has, not a tool or method they use, wherever its words stand in the item
# ('Technical Leadership', 'Cross-functional Collaboration', 'Strong Communication Skills', 'Team Player'). A word that
# also names something technical counts only as the whole item ('Communication', 'Ownership'), so 'Inter-service
# Communication' and 'Code Ownership' stay. Like a quality (validate._QUALITY_WORDS), one stays in the skills only
# when the posting asks for it or a bullet shows it
_SOFT = re.compile(
    r"\b(?:leadership|teamwork|team\s+work|team\s+player|collaboration|mentor(?:ing|ship)|interpersonal"
    r"|problem[\s-]+solving|critical\s+thinking|analytical\s+(?:skills?|thinking)|strategic\s+thinking"
    r"|decision[\s-]+making|time\s+management|attention\s+to\s+detail|detail[\s-]+oriented"
    r"|results[\s-]+(?:driven|oriented)|self[\s-]+(?:motivated|starter)|(?:fast|quick)\s+learner|adaptability"
    r"|creativity|work\s+ethic|public\s+speaking|emotional\s+intelligence|growth\s+mindset|business\s+acumen"
    r"|(?:presentation|organi[sz]ational|people|soft)\s+skills?|stakeholder\s+(?:management|communication|engagement)"
    r"|(?:written|verbal|oral|strong|excellent|effective|clear|team|cross[\s-]+(?:functional|team))\s+communication)\b"
    r"|^\s*(?:(?:communication|conflict\s+resolution|negotiations?)(?:\s+skills?)?"
    r"|(?:(?:end[\s-]+to[\s-]+end|full)\s+)?ownership)\s*$",
    re.IGNORECASE)
# Whole fields, as the whole item: what a person works in ('Engineering', 'Software Engineering', 'Business Skills');
# 'Data Engineering' and 'Business Intelligence' stay
_FIELD = re.compile(r"(?:(?:(?:software|computer)\s+)?engineering|computer\s+science|information\s+technology"
                    r"|accounting|marketing|finance|sales|business)(?:\s+skills?)?", re.IGNORECASE)


# Certifications the run does not name, which a model filling its rows may still list. validate's
# remove_certification_skills has already taken out the run's own names (the model's picks, the person's own, the
# posting's abbreviations) and phrases such as 'Certified ScrumMaster'. These are the others: a word of a
# certification's name ('Terraform Associate', 'Azure Fundamentals', 'CompTIA Security+', 'Azure Solutions Architect
# Expert', 'ITIL 4 Foundation', 'Six Sigma Green Belt'), a CompTIA name alone ('Security+'), an abbreviation that names
# nothing else wherever it stands ('CKA', 'CKA/CKAD', 'OSCP+'), and one that also names other things only as the
# whole item ('PMP', 'CISA', 'CEHv12'; 'PMP Deals' is ad tech). 'ITIL', 'PRINCE2' and 'Six Sigma' are methods, and
# 'MCP' is the Model Context Protocol: they stay
_ONLY_CREDENTIALS = CREDENTIAL_ABBREVIATIONS + ("PMI-ACP", "CSPO", "MCSA", "MCSE", "MCSD")
_CREDENTIAL = re.compile(
    r"(?i:\b(?:associate|professional|fundamentals|practitioner|specialist|comptia|isc2|isaca|giac)\b"
    r"|\b(?:architect|engineer|administrator|developer)\s+expert\b"
    r"|\b(?:itil|prince2)(?:\s+v?\d+(?:\.\d+)?)?\s+foundation\b|\b(?:yellow|green|black)\s+belt\b"
    r"|^\s*(?:a|network|security|linux|cloud|server|project|data|cysa|pentest|casp)\+\s*$)"
    r"|(?<![A-Za-z0-9])(?:" + "|".join(map(re.escape, _ONLY_CREDENTIALS)) + ")" + _CREDENTIAL_SUFFIX
    + r"(?![A-Za-z0-9+#])|^\s*(?:" + "|".join(AMBIGUOUS_CREDENTIALS) + ")" + _CREDENTIAL_SUFFIX + r"\s*$")


def _no_tool(item: str) -> bool:
    """A quality ('High-Quality Code'), a soft skill or trait ('Communication', 'Technical Leadership', 'Team Player'),
    a whole field ('Engineering', 'Computer Science') or a certification ('CKA', 'Terraform Associate'): something a
    person is, works in or holds, never a tool or method they use."""
    return bool(_QUALITY_WORDS.search(item) or _SOFT.search(item) or _FIELD.fullmatch(item.strip())
                or _CREDENTIAL.search(item))


# The general nouns of work that end a phrase from a posting, in either number ('Voice Agent Evaluation', 'Large
# Language Models', 'LLM Tool Use'); most tools, platforms and products end in a word of their own ('Google Kubernetes
# Engine', 'Amazon Web Services', 'Microsoft SQL Server'), and the others start with their maker's name (_MAKERS)
_WORK_NOUNS = frozenset({
    "evaluation", "evaluations", "use", "uses", "model", "models", "agent", "agents", "system", "systems",
    "development", "design", "designs", "management", "operations", "engineering", "pipeline", "pipelines",
    "architecture", "architectures", "integration", "integrations", "optimization", "optimizations", "optimisation",
    "optimisations", "monitoring", "analysis", "analyses", "automation", "deployment", "deployments", "application",
    "applications", "solution", "solutions", "workflow", "workflows", "process", "processes", "practice", "practices",
    "technique", "techniques"})
_TOOL_FORMS = frozenset(form.lower() for form in _TOOL)
_INNER_CAPITAL = re.compile(r"[a-z][A-Z]")  # 'GitHub', 'OpenAI', 'PostgreSQL', 'iOS': a maker writes its name so
# a product's name starts with its maker's or its cloud's ('Azure API Management', 'Jira Service Management', 'Vertex AI
# Pipelines', 'Amazon Bedrock Agents')
_MAKERS = frozenset({"amazon", "aws", "azure", "microsoft", "google", "gcp", "vertex", "oracle", "sap", "ibm", "jira",
                     "atlassian", "salesforce", "adobe", "workday", "apache", "databricks", "snowflake", "informatica"})
# a word that joins the one before it, with or without its hyphen ('Test Driven Development' is 'Test-Driven
# Development', a method)
_JOINS = frozenset({"driven", "oriented", "based", "aided", "centered", "centred"})


def _concept(item: str) -> bool:
    """A phrase that describes work, not a name (prompt v44: the bullets show it, the skills list short names): 3 words
    or more (a hyphenated word counts once: 'Speech-to-Text' is one word, and so is 'Test Driven' without its hyphen)
    whose last word is a general noun of work ('Voice Agent Evaluation', 'AI System Evaluation', 'LLM Tool Use',
    'Large Language Models'), and not a known tool (OFFICIAL_NAMES), a product whose first word is its maker's or its
    cloud's ('Azure API Management', 'Jira Service Management', 'Vertex AI Pipelines'), nor holding a word with a digit
    or a capital inside it, as a product's or a maker's name does ('Route 53 Health Monitoring', 'PostgreSQL Schema
    Design'). 'Regression Testing', 'Google Kubernetes Engine', 'Microsoft SQL Server', 'GitHub Actions',
    'Speech-to-Text' and 'Test Driven Development' are names. Linear in the item's length."""
    words = [word for word in item.split() if any(char.isalnum() for char in word)]
    words = [word for index, word in enumerate(words) if not index or word.lower() not in _JOINS]
    if len(words) < 3 or item.strip().lower() in _TOOL_FORMS or words[0].lower() in _MAKERS:
        return False
    if any(any(char.isdigit() for char in word) or _INNER_CAPITAL.search(word) for word in words):
        return False
    return re.sub(r"[\W_]+", "", words[-1]).lower() in _WORK_NOUNS


# A row of programming languages ('Languages', 'Programming Languages', 'Languages and Frameworks'): only a language and
# its frameworks belong there, so it neither takes a posting term another row has no room for nor gives one
# ('Languages: Python, Amazon CloudWatch' is a mistake)
_LANGUAGES_ROW = re.compile(r"\blanguages?\b", re.IGNORECASE)
# ... and it goes first (prompt v44), but a row of spoken languages or of language models does not, though it neither
# takes nor gives one either ('Spoken Languages', 'Large Language Models', 'Natural Language Processing')
_OTHER_LANGUAGES = re.compile(r"\b(?:spoken|human|natural|foreign|large)[\s-]+languages?\b"
                              r"|\blanguages?[\s-]+(?:models?|processing|understanding)\b", re.IGNORECASE)
LANGUAGES_LABEL = "Languages"  # the label of the row code makes from the items that are only language names


def _languages_first(category: str) -> bool:
    """The row's label names programming languages ('Languages', 'Programming Languages'): it goes first."""
    return _LANGUAGES_ROW.search(_OTHER_LANGUAGES.sub(" ", category)) is not None


def _row_order(row: tuple[SkillGroup, list[tuple[int, str]]]) -> tuple[bool, int]:
    """The Languages row first, then each row by its first item (a sort keeps the model's order on a tie)."""
    group, kept = row
    return not _languages_first(group.category), kept[0][0]


def _only_languages(item: str) -> bool:
    """The item is only a language name (languages.only_language: 'Python', 'SQL', 'Python 3'), or language names
    joined by a slash, as a resume lists them ('C/C++', 'Java/Kotlin', 'Go / Rust'); never a slash between other words
    ('CI/CD', 'HTML/CSS', 'SQL/NoSQL', 'Python/Django'). A post's must-have is still read one language at a time
    (wanted_languages). Linear in the item's length."""
    return languages.only_language(item) or ("/" in item and all(map(languages.only_language, item.split("/"))))


def _with_languages_row(rows: list[tuple[SkillGroup, list[tuple[int, str]]]], analysis: JDAnalysis | None = None
                        ) -> list[tuple[SkillGroup, list[tuple[int, str]]]]:
    """The rows with a Languages row (prompt v44): as they are when a row's label names programming languages, or for
    work not built in code (languages.codes: a marketing analyst's 'SQL' stays with its tools), else the items that
    are only a language name or languages joined by a slash ('Python', 'SQL', 'Python 3', 'golang', 'C/C++'; never
    'SQL Server', 'Go-to-Market' or 'CI/CD', _only_languages) leave their rows for a new 'Languages' row at the top,
    by their place and then the model's order, once each; a row they leave empty goes. No language name: the rows as
    they are."""
    if any(_languages_first(group.category) for group, _kept in rows) or (
            analysis is not None and not languages.codes(analysis)):
        return rows
    found: list[tuple[int, str]] = []
    seen: set[str] = set()
    others = []
    for group, kept in rows:
        stays = []
        for place, item in kept:
            if not _only_languages(item):
                stays.append((place, item))
            elif item.lower() not in seen:
                seen.add(item.lower())
                found.append((place, item))
        if stays:
            others.append((group, stays))
    if not found:
        return rows
    return [(SkillGroup(category=LANGUAGES_LABEL, skills=[]), sorted(found, key=lambda pair: pair[0])), *others]


def _frameworks_follow(rows: list[tuple[SkillGroup, list[tuple[int, str]]]], joined: set[str], style: FitStyle
                       ) -> None:
    """The Languages row that code made (rows[0], _with_languages_row) takes its languages' main frameworks
    (languages.FRAMEWORKS: 'FastAPI', 'pandas' after 'Python'), each while it still fits on its one line at `style`
    ('Languages: Python, SQL, FastAPI, Pydantic'), the posting's terms first: first from a row still too long for its
    line, then those that joined the 3rd row from a 4th (`joined`, in lower case). One moves only when no other item
    lists the same and its row's line still holds one of the row's own items, so every row keeps its label and every
    item it would keep, and a framework that moves is never cut; a shorter one may fit after one that did not. One
    measure of the rows, then at most two tries for each framework, however long the rows are. Changes the rows and
    their groups' skills."""
    groups = [group for group, _kept in rows]
    first = rows[0][1]
    frameworks = languages.frameworks_of([item for _place, item in first])
    listed: dict[str, int] = {}  # how often the rows list each framework
    for _group, kept in rows:
        for _place, item in kept:
            if item.lower() in frameworks:
                listed[item.lower()] = listed.get(item.lower(), 0) + 1
    found = sorted(((index, pair) for index, (_group, kept) in enumerate(rows) if index for pair in kept
                    if listed.get(pair[1].lower()) == 1), key=lambda one: one[1][0])  # stable: the model's order
    if not found:
        return
    counts = items_on_one_line(groups, style)
    long = {index for index, (_group, kept) in enumerate(rows) if counts[index] < len(kept)}  # too long for a line

    def follow(index: int, pair: tuple[int, str]) -> None:
        kept = rows[index][1]
        if pair not in kept:
            return  # it moved already
        rest = [other for other in kept if other is not pair]
        trial = sorted([*first, pair], key=lambda pair: pair[0])
        measured = [SkillGroup(category=group.category, skills=[]) for group in groups]  # every label: the column
        measured[0].skills = [item for _place, item in trial]
        measured[index].skills = [item for _place, item in rest]
        counts = items_on_one_line(measured, style)
        if counts[0] >= len(trial) and any(other[1].lower() not in joined for other in rest[:counts[index]]):
            first[:], kept[:] = trial, rest
            groups[0].skills, groups[index].skills = measured[0].skills, measured[index].skills
            if counts[index] >= len(rest):
                long.discard(index)

    for index, pair in found:  # what saves an item its row's line would cut
        if index in long:
            follow(index, pair)
    for index, pair in found:  # then what sits under another row's label
        if pair[1].lower() in joined:
            follow(index, pair)


def _lists(item: str, term: str) -> bool:
    """The skills item lists the posting's term for a job site's scan: the same words, or the item holds them ('AWS
    Lambda' lists 'AWS'; 'Kubernetes' does not list 'Azure Kubernetes Service')."""
    return item.lower() == term.lower() or mentions(item, term)


def _listed(items: list[str]) -> str:
    """A note's list of items: the first 8, then how many more."""
    return ", ".join(items[:8]) + (f" and {len(items) - 8} more" if len(items) > 8 else "")


def _shown(evidence: str, item: str) -> bool:
    """The summary or a bullet shows the skills item: as `mentions` finds it, or with a version right after it ('C++17',
    'C#11', 'Python3'), after a dotted prefix ('ASP.NET' shows '.NET'; a domain such as 'northwind.net' does not),
    or, for a method of two words or more, as the noun of its '-ing' word, plural too ('unit tests' shows 'Unit
    Testing', 'A/B tests' 'A/B Testing'; one word is a field of its own: 'accounts' never shows 'Accounting', nor
    'engineers' 'Engineering')."""
    name = item.strip()
    if not name:
        return False
    if mentions(evidence, name):
        return True
    flags = 0 if len(name) <= 3 else re.IGNORECASE  # as mentions: 'Go' is not 'go'
    after = r"(?![A-Za-z0-9+#])"
    if (not name[-1].isalnum() or len(name) >= 3) and re.search(  # never 'R2' for R
            rf"(?<![A-Za-z0-9]){re.escape(name)}\d+(?:\.\d+)*{after}", evidence, flags):
        return True
    if name.startswith(".") and any(not found.group(0).islower() for found in re.finditer(  # '.net': a domain
            rf"(?<=[A-Za-z]){re.escape(name)}{after}", evidence, flags)):
        return True
    head, _space, last = name.rpartition(" ")
    if not head or not last.lower().endswith("ing") or len(last) < 6:  # never 'Swing' or 'Ping'
        return False
    stem = last[:-3]
    nouns = {stem, stem + "e"} | ({stem[:-1]} if stem[-1] == stem[-2] else set())  # test, cache, log (logging)
    return any(mentions(evidence, f"{head} {noun}".strip()) for noun in nouns)


def _place(item: str, analysis: JDAnalysis | None, evidence: str) -> int | None:
    """Where an item goes in its row: _rank's 0-2 for the posting's terms, SHOWN for what the summary or a bullet
    shows, RELATED for a tool, platform or method no bullet shows, PHRASE for a phrase that describes work (_concept)
    no bullet shows, even one the posting asks for; None for such a phrase the summary or a bullet shows (prompt v44:
    the bullets hold the post's phrases, the skills its tools), and for a quality, soft skill, whole field or
    certification no bullet shows and the posting does not ask for (_no_tool)."""
    rank = _rank(item, analysis)
    if _concept(item):
        if _shown(evidence, item):
            return None
        return None if rank >= SHOWN and _no_tool(item) else PHRASE
    if rank < SHOWN or _shown(evidence, item):
        return rank
    return None if _no_tool(item) else RELATED


# the note of the phrases the summary or a bullet shows; after the rewrite pass, phrases_still_shown reads it again
PHRASES_NOTE = "Skills: left out phrases the bullets already show: "


# The people a post asks the engineer to work with, listed as a skill ('Product Managers', 'Designers', 'Stakeholders'):
# never a skill (prompt v54, SKILLS: the summary or a bullet shows them), read as a plural role noun at its end, after
# any team's or trade's words ('Brand Managers', 'Release Managers', 'UX Researchers', 'Designers and Product
# Managers'), unless a kind of tool comes right before 'Managers': those are tools ('Password Managers', 'Package
# Managers', 'Node Version Managers', 'Context Managers' stay). Before 'Owners' only 'Code' is one ('Code Owners', a
# CODEOWNERS file, stays): the owners of a kind of thing are people ('Workload Owners', whom a cloud post asks the
# engineer to partner with, 'Repository Owners', 'Package Owners'). 'QA' and 'Documentation' stay: they are practices
_PEOPLE_ITEM = re.compile(
    r"^(?!(?:.*\s)?(?:(?:password|package|secrets?|window|tag|display|boot|download|session|key|certificate|credential"
    r"|code|file|task|version|dependency|device|context|queue|volume|repository|artifact|workload)\s+managers"
    r"|code\s+owners)$).*(?:^|\s)(?:managers|designers|researchers|scientists|analysts|stakeholders|owners)$",
    re.IGNORECASE)


def _ai_tools_together(pairs: list[tuple[int | None, str]], named: set[str] | frozenset[str] = frozenset()
                       ) -> list[tuple[int | None, str]]:
    """A row's (place, item) pairs, each AI coding tool it lists that the posting asks for or the summary or a bullet
    shows (place SHOWN or better), or names by another of its names ('Copilot' for the row's 'GitHub Copilot': `named`,
    the keys of the tools the bullets and the summary name, _named_tools), at the best place among them, SHOWN at
    worst, when two or more such tools move together (prompt v54: the skills list every one the bullets or the summary
    name next to each other, add_ai_coding_tools), so the sort keeps them where the model or add_ai_coding_tools put
    them, and a row too long for its line cuts its later items first. One such tool alone keeps its own place: a
    listed 'GitHub Copilot' that only the bullets name, as 'Copilot', stays among the related tools. A tool the posting
    does not ask for and neither the summary nor a bullet names keeps its place among the related tools: it never
    pushes a posting's term off the line."""
    keys = [{key for key, _name in _coding_tools(item, False)} for _spot, item in pairs]
    together = [place is not None and bool(own) and (place <= SHOWN or bool(own & named))
                for (place, _item), own in zip(pairs, keys)]
    tools = [min(place, SHOWN) for (place, _item), tool in zip(pairs, together) if tool]
    if len(tools) < 2:
        return pairs
    return [(min(tools) if tool else place, item) for (place, item), tool in zip(pairs, together)]


def shape_skills(resume: Resume, analysis: JDAnalysis | None = None, style: FitStyle | None = None) -> list[str]:
    """The skills as the owner asked (prompt v43, v44): at most 3 rows, each kept to one line as the PDF draws it at
    `style` (the run's own; the design's sizes on Letter when not given), at most 27 items, the Languages row first. A
    row lists the posting's must-haves, then its nice-to-haves and keywords (they stay for the job sites' scans, shown
    or not), then what the summary or a bullet shows, then the related tools, platforms and methods no bullet shows,
    the model's order within each. A phrase that describes work ('Voice Agent Evaluation', _concept) goes when the
    summary or a bullet shows it: the bullets hold the post's phrases, the skills its tools (prompt v44); one no bullet
    shows stays, after the related tools, even when the posting asks for it, so a full row cuts it first. A quality,
    soft skill, whole field or certification ('High-Quality Code', 'Communication', 'Engineering', 'CKA') goes, unless
    the posting asks for it or a bullet shows it; when every item would go, none does. The row whose label names
    programming languages goes first ('Languages', 'Programming Languages'; never 'Spoken Languages' or 'Large Language
    Models'); when no row does, for work built in code, the items that are only language names ('Python', 'SQL',
    'C/C++'; never 'SQL Server') leave their rows for a 'Languages' row at the top. The other rows follow their first
    item in that order, and a 4th row's items join the 3rd, in that order. That row code made then takes its
    languages' main frameworks ('FastAPI') from a row too long for its line, and those that joined the 3rd, while it
    fits on its own line and each row keeps one of its own items on its line (_frameworks_follow). A row too long for
    one line as the PDF draws it (items_on_one_line) loses its last items, never its first. A posting term it loses
    that no item left lists ('Databricks'; not 'AWS Glue' while 'AWS Lambda' lists 'AWS') then stays when it fits in
    the room left on that line ('dbt' after a longer name that did not fit), else takes the place of related tools or
    phrases no bullet shows at the end of another row, when it fits on that row's line there ('Practices: Terraform,
    Databricks, ...'), the must-haves first: across the rows too, the posting's terms come before the related tools. A
    languages row neither takes one from another row nor gives one. Past 27 items, the least relevant go first, from
    the row with the most. Changes the resume; returns notes naming what was left out, and what moved."""
    style = style or design_style("Letter")
    evidence = evidence_text(resume)
    people = [item for group in resume.skills for item in group.skills if _PEOPLE_ITEM.search(item.strip())]
    for group in resume.skills:  # the post's people are never skills (prompt v54)
        group.skills = [item for item in group.skills if not _PEOPLE_ITEM.search(item.strip())]
    placed = [(group, [(_place(item, analysis, evidence), item) for item in group.skills]) for group in resume.skills]
    if all(place is None for _group, pairs in placed for place, _item in pairs):
        placed = [(group, [(PHRASE if _concept(item) else RELATED, item) for _place_, item in pairs])
                  for group, pairs in placed]
    named = {key for key, _name in _named_tools(resume)}  # the AI coding tools the bullets and the summary name
    placed = [(group, _ai_tools_together(pairs, named)) for group, pairs in placed]
    left_out = [item for _group, pairs in placed for place, item in pairs if place is None]
    rows = []
    for group, pairs in placed:
        kept = sorted(((place, item) for place, item in pairs if place is not None), key=lambda pair: pair[0])
        if kept:  # sorted is stable: the model's order within a place
            rows.append((group, kept))
    if not rows:
        return []
    made = not any(_languages_first(group.category) for group, _kept in rows)  # no row names languages ...
    rows = _with_languages_row(rows, analysis)
    made = made and _languages_first(rows[0][0].category)  # ... and code made the Languages row
    rows.sort(key=_row_order)  # the Languages row, then by each row's first item, the model's order on a tie
    joined: set[str] = set()  # the items a 4th row gave the 3rd, in lower case
    if len(rows) > MAX_SKILL_ROWS:
        last = rows[MAX_SKILL_ROWS - 1][1]
        seen = {item.lower() for _group, kept in rows[:MAX_SKILL_ROWS] for _place_, item in kept}
        for _group, kept in rows[MAX_SKILL_ROWS:]:
            for place, item in kept:
                if item.lower() not in seen:
                    seen.add(item.lower())
                    joined.add(item.lower())
                    last.append((place, item))
        last.sort(key=lambda pair: pair[0])
        rows = rows[:MAX_SKILL_ROWS]
    for group, kept in rows:
        group.skills = [item for _place_, item in kept]
    if made:  # its languages' frameworks fill its line, so a 4th row that joined the 3rd loses less
        _frameworks_follow(rows, joined, style)
    cut: list[tuple[int, str]] = []  # what a row's line does not hold
    terms: list[tuple[int, tuple[int, str]]] = []  # the posting's terms among them, by the row each was cut from
    counts = items_on_one_line([group for group, _kept in rows], style)
    for index, (group, kept) in enumerate(rows):
        cut += kept[counts[index]:]
        terms += [(index, pair) for pair in kept[counts[index]:] if pair[0] < SHOWN]
        del kept[counts[index]:]
        group.skills = [item for _place_, item in kept]
    # a posting term cut for room that lists a term no item left lists (the must-haves first, at most 27: no more can
    # stay) stays when it fits in the room left on its own row's line (only the posting's terms are left there, and a
    # shorter one may fit after one that did not), else takes the place of related tools or phrases no bullet shows
    # at the end of another row, when it then fits on that row's line, the row with the most of them first; never
    # into or out of a languages row
    wanted = [] if analysis is None or not terms else [*analysis.must_have_skills, *analysis.nice_to_have_skills,
                                                       *analysis.keywords]
    others = [index for index, (group, _kept) in enumerate(rows) if not _LANGUAGES_ROW.search(group.category)]
    moved: dict[str, list[str]] = {}  # the items moved, by the row they went to
    for source, pair in sorted(terms, key=lambda term: term[1][0])[:MAX_SKILL_ITEMS]:
        listed = [item for _group, kept in rows for _place_, item in kept]
        if all(any(_lists(item, term) for item in listed) for term in wanted if _lists(pair[1], term)):
            continue  # every posting term it lists is listed already ('AWS' by 'AWS Lambda')
        rivals = [index for index in others if index != source] if source in others else []
        for index in [source, *sorted(rivals, key=lambda i: -sum(place >= RELATED for place, _item in rows[i][1]))]:
            group, kept = rows[index]
            trial = sorted([*kept, pair], key=lambda pair: pair[0])  # stable: after that row's terms of its rank
            group.skills = [item for _place_, item in trial]
            count = items_on_one_line([group for group, _kept in rows], style)[index]
            fits = count >= sum(place < RELATED for place, _item in trial)  # only related tools and phrases give way
            if fits:
                cut.remove(pair)
                cut += trial[count:]
                kept[:] = trial[:count]
                if index != source:  # back on its own row's line, it did not move
                    moved.setdefault(group.category, []).append(pair[1])
            group.skills = [item for _place_, item in kept]
            if fits:
                break
    rows.sort(key=_row_order)  # a must-have moved in may now lead its row
    too_long = [item for _place_, item in cut]
    over: list[str] = []
    total = sum(len(kept) for _group, kept in rows)
    while total > MAX_SKILL_ITEMS:  # every row keeps its first item, so a row of more than one gives
        giving = [index for index, (_group, kept) in enumerate(rows) if len(kept) > 1]
        if not giving:
            break
        # the row whose last item is least relevant, the one with the most items of those, the later on a tie
        index = max(giving, key=lambda i: (rows[i][1][-1][0], len(rows[i][1]), i))
        over.append(rows[index][1].pop()[1])
        total -= 1
    for group, kept in rows:
        group.skills = [item for _place_, item in kept]
    resume.skills = [group for group, _kept in rows]
    notes = [f"Skills: left out the people the post asks you to work with: {_listed(people)}."] if people else []
    # the phrases the summary or a bullet shows, and certifications, get a note of their own
    phrases = [item for item in left_out if _concept(item) and _shown(evidence, item)]
    shown = set(phrases)
    left_out = [item for item in left_out if item not in shown]
    held = [item for item in left_out if _CREDENTIAL.search(item)]
    left_out = [item for item in left_out if not _CREDENTIAL.search(item)]
    if left_out:
        notes.append(f"Skills: left out qualities, soft skills and fields that no bullet shows: {_listed(left_out)}.")
    if held:
        notes.append(f"Skills: left out certifications that no bullet shows: {_listed(held)}.")
    if phrases:
        notes.append(f"{PHRASES_NOTE}{_listed(phrases)}.")
    if too_long:
        notes.append(f"Skills: kept each row to one line, so left out {_listed(too_long)}.")
    for category, items in moved.items():
        notes.append(f"Skills: moved {_listed(items)} to the {category} row, so each row keeps one line.")
    if over:
        notes.append(f"Skills: kept {MAX_SKILL_ITEMS} items, so left out {_listed(over)}.")
    return notes


def phrases_still_shown(note: str, resume: Resume) -> str | None:
    """A first draft's note of phrases the bullets show (PHRASES_NOTE), as it stays true of `resume`, the draft the
    rewrite pass fixed. That pass starts from the skills as shape_skills left them, so build() never sees these phrases
    again: the note keeps the ones the summary or a bullet still shows and the skills do not list ('... show: Voice
    Agent Evaluation, LLM Tool Use.' becomes '... show: LLM Tool Use.' once no bullet says 'voice agent evaluation').
    The note as it is when it keeps them all; None when it keeps none, for a list it cannot read back (a phrase with a
    comma in it: 'Model Serving (Batch, Online) Pipelines'), and for any other note."""
    if not note.startswith(PHRASES_NOTE):
        return None
    names = re.sub(r" and \d+ more$", "", note[len(PHRASES_NOTE):].removesuffix(".")).split(", ")
    if not all(_concept(name) for name in names):
        return None
    evidence = evidence_text(resume)
    items = {item.lower() for group in resume.skills for item in group.skills}
    kept = [name for name in names if name.lower() not in items and _shown(evidence, name)]
    if len(kept) == len(names):
        return note
    return f"{PHRASES_NOTE}{_listed(kept)}." if kept else None


# ---------------------------------------------------------------------- the specialties (prompt v45)
# MAX_SPECIALTIES (4 since prompt v52, from app/render/pdf.py): after the title on the line under the name ('Senior
# Data Engineer | Data Platforms | Streaming Pipelines | Snowflake | Healthcare'), the most the line shows; a run made
# with prompts v45-v51 kept 2-3 (SPECIALTIES_V45). The prompt asks for one to three words each since v52 (and for 6
# areas since v56, the first 4 that pass printed); a model's area of four short words still fits the line, so code
# keeps those as it did
SPECIALTIES_V45 = 3
MAX_SPECIALTY_WORDS, MAX_SPECIALTY_CHARS = 4, 32
MAX_SPECIALTIES_READ = 12  # a model writes 6 (4 before v56): any after the first 12 go unread (a broken answer)
SPECIALTIES_NOTE = "Specialties: left out "
# A word of a specialty holds a letter or a digit: '&' and '/' join two words and count as none ('Google Cloud &
# Vertex AI' is 4 words)
_SPECIALTY_WORD = re.compile(r"[^\W_]")
# Where a specialty of two or more areas is read as its parts: a spaced '&', 'and', '/' or '+', and a comma ('LLM
# Agents & RAG', 'Search, Ranking & Recommendations'); never inside a name ('R&D', 'CI/CD')
_SPECIALTY_JOIN = re.compile(r"\s+(?:&|and|/|\+)\s+|\s*,\s*", re.IGNORECASE)
# Words that name a level or a stay, never an area: a specialty of only these ('Senior', 'Senior-level', '8+ Years',
# '10 Years of Experience'), digits included, is the title's level. 'Senior Care' and 'Lead Generation' are areas.
_LEVEL_WORDS = frozenset({"senior", "sr", "staff", "lead", "principal", "junior", "jr", "associate", "graduate", "mid",
                          "entry", "level", "executive", "intern", "year", "years", "yrs", "experience", "of", "plus"})
# A role's noun at the end makes a job title, never an area ('Machine Learning Engineer', 'Data Scientist', 'Tech
# Lead'); 'AI Engineering' and 'Leadership' end otherwise. A 'Manager' after its maker's name is a platform
# (_maker_manager: 'Google Tag Manager', 'AWS Secrets Manager')
_ROLE_END = re.compile(r"\b(?:engineer|developer|programmer|architect|scientist|analyst|manager|designer|consultant"
                       r"|specialist|administrator|director|lead)s?\s*$", re.IGNORECASE)
# The makers whose platforms end in 'Manager' ('Azure Resource Manager', 'Meta Ads Manager', 'LinkedIn Campaign
# Manager'): _MAKERS and the ad platforms. Only 'Manager': 'Salesforce Administrator' and 'AWS Architect' stay titles
_MANAGER_MAKERS = _MAKERS | {"meta", "facebook", "linkedin", "tiktok"}
# Two names joined by a bare slash ('AWS/GCP', 'AI/ML'): each counts as shown on its own ('CI/CD' is one name, shown
# whole first)
_NAME_SLASH = re.compile(r"(?<=\S)/(?=\S)")


def _maker_manager(text: str) -> bool:
    """The text's last area is a platform named '<maker> ... Manager' ('Google Tag Manager', also in 'GA4 & Google Tag
    Manager'; 'AWS Secrets Manager'), not a job title ('Product Manager')."""
    words = _SPECIALTY_JOIN.split(text)[-1].split()
    return len(words) > 1 and words[0].lower() in _MANAGER_MAKERS and words[-1].lower() in ("manager", "managers")


def _role_or_level(text: str, role: str) -> bool:
    """The text is a job title or a level: it holds the headline's `role` ('AI Engineer' in 'Senior AI Engineer'),
    ends with a role's noun ('Machine Learning Engineer', 'Tech Lead'; not a maker's platform, _maker_manager) or is
    only level words ('Senior', '8+ Years')."""
    words = [word.lower() for word in re.findall(r"[^\W_]+", text)]
    if words and all(word in _LEVEL_WORDS or word.isdigit() for word in words):
        return True
    return (bool(_ROLE_END.search(text)) and not _maker_manager(text)) or bool(role and mentions(text, role))


def _names_a_role(item: str, title: str) -> bool:
    """The specialty is the title or a level, not an area (_role_or_level, with the headline's title without its
    level), whole or in one of its parts ('Docker & Senior'), or only words the title already shows ('AI Engineering'
    or 'AI' after 'AI Engineer'; 'AI Agents' is an area). An item over MAX_SPECIALTY_CHARS is not read against the
    title (the length check drops it), so a long one builds no long pattern."""
    role = _without_level(title)
    if role and len(item) <= MAX_SPECIALTY_CHARS and _shown(role, item):
        return True
    return any(_role_or_level(part, role) for part in [item, *_SPECIALTY_JOIN.split(item)] if part.strip())


def _names_shown(evidence: str, area: str) -> bool:
    """Each name of a bare slash pair is shown on its own ('AWS/GCP': 'AWS' and 'GCP')."""
    names = [name for name in _NAME_SLASH.split(area) if name.strip()]
    return len(names) > 1 and all(_shown(evidence, name) for name in names)


def _specialty_shown(evidence: str, item: str) -> bool:
    """The summary or a bullet shows the specialty: whole (_shown, as a skills item), or each of its parts when it
    joins two or more areas ('LLM Agents & RAG': 'LLM agents' and 'RAG'); a bare slash pair, alone or as a part, by
    each of its names ('AWS/GCP', 'AWS/GCP & Kubernetes'). Read after the length check, so each part is short."""
    if _shown(evidence, item):
        return True
    parts = [part for part in _SPECIALTY_JOIN.split(item) if part.strip()]
    if len(parts) < 2:
        return _names_shown(evidence, item)
    return all(_shown(evidence, part) or _names_shown(evidence, part) for part in parts)


def specialties_kept(prompt_version: str | None = None) -> int:
    """The most specialties a run made with `prompt_version` keeps (None: a new run): 4 since prompt v52, 3 before."""
    return MAX_SPECIALTIES if stronger_summary(prompt_version) else SPECIALTIES_V45


# Industries a specialty may be (prompt v54: the line under the name names an industry only when it is the job's own,
# its domain), a short list, one industry to a group: the words and phrases a specialty or a domain names it by, in
# American spelling ('Health Tech' is named by a 'healthcare technology' domain). A skill area that only holds such a
# word ('Media Pipelines', 'Payments APIs') is no industry.
INDUSTRY_NAMES: tuple[tuple[str, ...], ...] = (
    ("healthcare", "health care", "health", "health tech", "healthtech", "health technology", "digital health",
     "medical", "medtech", "medical technology", "health it", "healthcare technology", "healthcare tech",
     "healthcare it", "digital healthcare", "telehealth", "telemedicine"),
    ("biotech", "biotechnology", "pharma", "pharmaceuticals", "life sciences"),
    ("fintech", "financial services", "financial technology", "finance", "banking"),
    ("insurance", "insurtech"),
    ("e-commerce", "ecommerce", "online retail"),
    ("retail",),
    ("edtech", "education", "education technology", "higher education", "e-learning", "elearning"),
    ("logistics", "supply chain", "transportation", "freight"),
    ("gaming", "games", "video games", "esports"),
    ("media", "digital media", "entertainment", "publishing"),
    ("sports", "sport", "sports tech", "sports technology"),
    ("real estate", "proptech"),
    ("travel", "travel tech", "hospitality"),
    ("telecom", "telecommunications"),
    ("automotive",),
    ("energy", "oil and gas", "renewable energy", "cleantech"),
    ("defense", "aerospace"),
    ("government", "public sector", "govtech"),
    ("nonprofit", "non-profit"),
    ("manufacturing",),
    ("adtech", "ad tech", "advertising"),
)
_INDUSTRY_TAIL = re.compile(r"(?:industry|industries|sector)$")  # 'Healthcare Industry' is 'Healthcare'


def _compact(text: str) -> str:
    """The text in American spelling, lower case, without spaces or hyphens ('Health-Tech' -> 'healthtech')."""
    return re.sub(r"[\s-]+", "", us_text(text))


_INDUSTRY_OF = {_compact(name): group for group in INDUSTRY_NAMES for name in group}


def _industry(text: str) -> tuple[str, ...] | None:
    """The industry the text is, whole ('Healthcare', 'Health Tech', 'E-commerce', 'Healthcare Industry'), else
    None."""
    key = _compact(text)
    return _INDUSTRY_OF.get(key) or _INDUSTRY_OF.get(_INDUSTRY_TAIL.sub("", key)) if key else None


def _domain_names(group: tuple[str, ...], domain: str) -> bool:
    """The job's `domain` names the industry `group` in one of its forms, in either spelling (mentions: 'Healthcare' is
    named by 'healthcare technology'), or as a run of one to three of its words written together or apart, as a
    specialty is read (_industry: 'Ed-tech' and 'Ed tech' name 'EdTech', 'SportsTech' names 'Sports')."""
    if any(mentions(domain, name) for name in group):
        return True
    words = [word for word in re.split(r"[\s-]+", domain) if word]
    return any(_industry(" ".join(words[start:start + size])) == group
               for size in (1, 2, 3) for start in range(len(words) - size + 1))


# The industry names that have no other sense in a skill area: a specialty holding one names that industry ('Healthcare
# AI', 'AI for Healthcare', 'Fintech APIs': the owner's review read such a line as a healthcare AI specialist's). A word
# with another sense ('health' of a system, a software supply chain, threat defense, media pipelines) counts only as a
# whole specialty or a joined part
_INDUSTRY_ONLY = frozenset(_compact(name) for name in (
    "healthcare", "healthtech", "medtech", "medical", "digital health", "telehealth", "telemedicine", "biotech",
    "pharma", "life sciences", "fintech", "banking", "insurtech", "insurance", "e-commerce", "edtech", "proptech",
    "real estate", "govtech", "adtech", "cleantech", "oil and gas", "esports", "nonprofit"))


# A job post's benefits name what the job gives, never its work ('Benefits: health insurance, dental and vision
# insurance, a 401(k) match'): a benefits heading starts them, to the post's end, and before it each sentence or line
# that names benefits, perks, a 401(k), paid time off or what 'we offer' is one of them. A heading starts a line. It is
# its words alone on the line, marks around them allowed ('Benefits', '**Perks & Benefits**', 'Salary & Benefits'),
# also with 'Compensation' or a '/' joined ('Benefits & Compensation', 'Benefits/Perks'), with one heading word after
# them ('Benefits Overview', 'Benefits Package', 'Benefits Summary', 'Benefits Offered', 'Total Rewards Package') or
# with 'at' and 'a Glance' or a name of up to 4 words, each starting with a capital, either apostrophe allowed in it
# ('Benefits at a Glance', 'Benefits at Tailspin Sports'). It is also its words with a ':' right after them
# ('Benefits: health insurance ...', 'What we offer you:', 'Pay and benefits:', "What you'll get:", with either
# apostrophe), or its words and a few more before a ':' that ends the line ('Our benefits include:'). A post's title
# or a line of its work that goes on past such words with no ':' is no heading ('Benefits Verification Specialist', a
# common title in hospital billing, 'Benefits Package Coordinator', '- Benefits verification for 90 patients a day'):
# the work after it still counts, and only that line goes, as it names benefits. Nor is a heading of the work that
# starts as "What you'll get:" does, with 'to', 'done', 'up', 'involved' or 'stuck' next on its line ("What you'll get
# to do:", 'What you will get to work on:', "What you'll get done in 90 days:", "What you'll get up to:", "What you'll
# get stuck into:", "What you'll get involved in:"): it names no benefits, so it stays with the work after it. The
# cost: "What you'll get to enjoy:" is no heading either. "What you'll get" alone on its line is one, whatever the
# next line starts with. Known limits: a heading in other words ('Why join us?'), with a word before its words ('The
# perks:') or with more words and no ':' ('Benefits & Wellbeing') is missed, so the lines under it count as the work
# unless they name benefits, perks, a 401(k), paid time off or what 'we offer'. A sentence of the work that names
# benefits is left out with them. A perks section placed before the work, or a line read as a heading that is not one
# ('We offer billing services to 40 clinics:', a title 'Perks at Work Coordinator'), cuts the rest of the post. An
# area only such a sentence or the part cut names is read against the job's domain alone, as it was before the post
# was read: the safe failure
_BENEFITS_HEADING = re.compile(
    r"^[^\w\n]*(?:(?:our|employee|salary|pay|compensation)(?:\s*(?:&|and))?\s+)?"
    r"(?:benefits|perks|(?:what\s+)?we\s+offer(?:\s+you)?|total\s+rewards"
    r"|what\s+you(?:['\u2019]ll|\s+will)?\s+get(?![ \t]+(?:to|done|up|involved|stuck)\b))"
    r"(?:\s*(?:&|and|/)\s*(?:benefits|perks|compensation))?(?:\s+(?:overview|package|summary|offered)"
    r"|\s+at\s+(?:a\s+glance|(?-i:[A-Z])[\w&.'\u2019-]*+(?:\s+(?-i:[A-Z])[\w&.'\u2019-]*+){0,3}))?"
    r"(?:[^\w\n:]*(?::|$)|[^\n:]{0,40}:[ \t]*$)", re.IGNORECASE | re.MULTILINE)
_BENEFITS = re.compile(r"\b(?:benefits?|perks|401\s*\(?k|403\s*\(?b|paid\s+time\s+off|pto|we\s+offer)\b", re.IGNORECASE)
_POST_PIECE = re.compile(r"(?<=[.!?])\s+|\n+")  # where a post's sentences and lines end


def _job_part(post: str) -> str:
    """The job post without its benefits, whose 'health insurance' is no area of the job's own: the post before its
    first benefits heading ('Benefits', 'Benefits & Compensation', 'Benefits Overview', 'Benefits at Tailspin Sports',
    'What we offer:', "What you'll get:", never "What you'll get to do:"), without each sentence or line that names
    benefits, perks, a 401(k), paid time off or what 'we offer' (_BENEFITS_HEADING, _BENEFITS). Known limits, as the
    comment above them says: the lines under a heading it misses ('Why join us?', 'The perks:') stay in the work; a
    sentence of the work that names benefits is left out; a perks section placed before the work, or a line read as a
    heading that is not one ('We offer billing services to 40 clinics:'), cuts the rest, and an area only the part cut
    names is read against the job's domain alone: the safe failure. Linear in the post's length: each line start reads
    only that line's marks, a heading's few words and what ends its line, and each run of spaces or marks a few times
    at most (the '&' or 'and' a heading may hold after 'Our' or 'Salary' comes after its own spaces, never between two
    runs that may share them: that took about 12 s on 20,000 spaces; a name after 'at' keeps the marks it ends with,
    never giving them back one at a time to what ends the line: that took about 5 s on 20,000 marks)."""
    heading = _BENEFITS_HEADING.search(post)
    work = post[:heading.start()] if heading else post
    return "\n".join(piece for piece in _POST_PIECE.split(work) if not _BENEFITS.search(piece))


def _other_industry(item: str, domain: str, post: str = "") -> bool:
    """The specialty, or one of its joined parts ('AI Agents & Healthcare', 'Healthcare/AI'), is an industry the job's
    `domain` does not name in any of that industry's forms (_domain_names), or a run of one to three of its words is
    one of _INDUSTRY_ONLY that the domain does not name ('Healthcare AI', 'AI for Healthcare'), unless the job `post`
    (its work without its benefits: _job_part) itself names the specialty: such an area is the job's own ('Insurance
    Verification' for a hospital's billing post, 'Medical Writing', 'Corporate Real Estate'); 'Health Insurance' that
    only the post's benefits name is not."""
    parts = [item, *_SPECIALTY_JOIN.split(item)]
    for part in [*parts, *(name for joined in parts for name in _NAME_SLASH.split(joined))]:
        group = _industry(part) if part.strip() else None
        if group and not _domain_names(group, domain):
            return True
    words = [word for word in re.split(r"[\s/&+,()-]+", item) if word]
    runs = {_compact(" ".join(words[start:start + size])) for size in (1, 2, 3)
            for start in range(len(words) - size + 1)}
    return (any(not _domain_names(_INDUSTRY_OF[run], domain) for run in runs & _INDUSTRY_ONLY)
            and not (post and _shown(post, item)))  # an area the post itself names is the job's own


def _specialty_checks(resume: Resume, names: list[str] | tuple = (), special: str = "",
                      prompt_version: str | None = None, domain: str = "", post: str = ""):
    """The checks clean_specialties applies to one specialty, as a function of (the specialty, the keys of those read
    before it, in any letter case) that gives why it goes, or None when it stays; read against the resume's final
    words. Each call reads one specialty, the evidence once per part and the post's work at most once."""
    evidence, title = evidence_text(resume), resume.headline
    # the specialty's words, in either spelling, each joined part on its own ('Voice', 'Conversational')
    niche = [_specialty_pattern(part) for part in _SPECIALTY_JOIN.split(special) if part.strip()]
    industries = made_since(prompt_version, JOB_MATCH) and bool(domain.strip())  # the job's own industry only
    work = _job_part(post) if industries and post else ""  # the post without its benefits

    def reason_for(item: str, seen: set[str]) -> str | None:
        if "|" in item:
            return "holds a bar"
        if _no_tool(item) or names_certification(item, names):
            return "a quality, soft skill, field or certification"
        if _names_a_role(item, title):
            return "a title or a level"
        if len(item) <= MAX_SPECIALTY_CHARS and any(pattern.search(item) for pattern in niche):
            return "the specialty of the post's special title, shown only in the bullets"
        if industries and len(item) <= MAX_SPECIALTY_CHARS and _other_industry(item, domain, work):
            return "an industry this job is not in"
        if (len(item) > MAX_SPECIALTY_CHARS
                or sum(1 for word in item.split() if _SPECIALTY_WORD.search(word)) > MAX_SPECIALTY_WORDS):
            return f"over {MAX_SPECIALTY_WORDS} words or {MAX_SPECIALTY_CHARS} characters"
        if item.casefold() in seen:
            return "a repeat"
        if not _specialty_shown(evidence, item):
            return "not in the summary or a bullet"
        return None

    return reason_for


def clean_specialties(resume: Resume, names: list[str] | tuple = (), special: str = "",
                      prompt_version: str | None = None, domain: str = "", post: str = "") -> list[str]:
    """The specialties as the SPECIALTIES rule asks (prompt v45), run once the summary and the bullets have their final
    words (after the spelling style and the official names, so 'Postgres Tuning' is read as 'PostgreSQL Tuning'). Each
    is stripped, and one goes when it holds a '|' (the line's own bar), is a quality, soft skill, whole field or
    certification (_no_tool, or one of the run's certification `names`), names the title or a level (_names_a_role),
    names `special`, the specialty of a special posting title, or one of its joined parts (validate.specialty:
    'Voice Agents & RAG' for a 'Voice AI Engineer' or a 'Voice and Conversational AI Engineer' post, which shows
    it only in the bullets, as the COMMON TITLE rule asks; only a specialty within 32 characters is read for it, a
    longer one goes for its length), is an industry the job is not in (prompt v54, a run made since: one of
    INDUSTRY_NAMES, or a joined part that is one, that the job's `domain` from the analysis does not name, or an area
    named by a word that only ever means such an industry, 'Healthcare AI', unless the job `post` itself names that
    area in its work, 'Insurance Verification' for a hospital's billing post, never only in its benefits, 'Health
    Insurance' (_job_part); an empty domain, an older run's, drops none), has more than 4 words or 32 characters,
    repeats one before it in any letter case, or is shown neither by the summary nor by a bullet (_specialty_shown);
    the first 4 left stay (3 for a run made before prompt v52: `prompt_version`, the run's own; None: a new run, see
    specialties_kept), in the model's order. Only the first 12 are read (MAX_SPECIALTIES_READ), and any after them go
    unread. Changes the resume; returns a note naming each one left out and why. The post's benefits are left out
    once; each check reads one specialty, the evidence once per part and the post's work at most once, so it stays
    linear (_specialty_checks, which fill_specialties applies too)."""
    most = specialties_kept(prompt_version)
    reason_for = _specialty_checks(resume, names, special, prompt_version, domain, post)
    kept: list[str] = []
    seen: set[str] = set()
    dropped: list[tuple[str, str]] = []
    read = unread = 0
    for raw in resume.specialties:
        item = " ".join(raw.split())
        if not item:
            continue
        if read == MAX_SPECIALTIES_READ:
            unread += 1
            continue
        read += 1
        key = item.casefold()
        reason = reason_for(item, seen)
        if reason is None and len(kept) >= most:
            reason = f"only {most} are kept"
        if reason is None:
            kept.append(item)
            seen.add(key)
            continue
        seen.add(key)
        dropped.append((item, reason))
    resume.specialties = kept
    if not dropped:  # with any unread, at least 8 of the 12 read went: at most 4 stay
        return []
    named = [f"{_quote(item)} ({reason})" for item, reason in dropped]
    more = max(0, len(named) - 8) + unread
    return [f"{SPECIALTIES_NOTE}{', '.join(named[:8])}{f' and {more} more' if more else ''}."]


# ---------------------------------------------------------------------- AI coding tools in the skills (prompt v54)
# The AI coding tools a resume may name, as their makers write them: the skills list every one the bullets or the
# summary name. 'GitHub Copilot' and 'Copilot' are one tool, and so are 'OpenAI Codex' and 'Codex' (_SAME_TOOL).
AI_CODING_TOOLS = ("GitHub Copilot", "Copilot", "Claude Code", "Cursor", "OpenAI Codex", "Codex", "Windsurf", "Codeium",
                   "Amazon Q Developer", "Gemini Code Assist", "Tabnine", "Sourcegraph Cody", "JetBrains AI Assistant")
_SAME_TOOL = {"github copilot": "copilot", "openai codex": "codex"}
# Each name as a whole name, the longest first ('GitHub Copilot' before 'Copilot'): never inside a word or a compound
# ('CodexDB', 'Codexes', 'Cursor-based', 'windsurfing')
_AI_TOOL = re.compile(r"(?<![\w.@/-])(?:" + "|".join(re.escape(name) for name in sorted(AI_CODING_TOOLS, key=len,
                                                                                         reverse=True))
                      + r")(?![\w@/+-])", re.IGNORECASE)
# A word before 'Copilot' or 'Cursor' that makes it something else: an article or an owner within the two words before
# it ('the claims Copilot', a product's own feature) ...
_NOT_TOOL_OWNER = frozenset({"the", "a", "an", "our", "its", "their", "this", "that", "each", "every", "his", "her",
                             "your"})
# ... or, right before it or before its version number, another maker's assistant ('Microsoft Copilot', 'Microsoft 365
# Copilot', 'Security Copilot', 'Windows 11 Copilot') or a database cursor ('a database Cursor', 'SQL Server Cursor').
# Two words back otherwise, such a word belongs to the work ('Wrote the GraphQL server with Cursor', 'Coached 4 teams on
# Copilot', 'Migrated to Azure with Copilot')
_NOT_TOOL_BEFORE = frozenset({"microsoft", "m365", "365", "security", "sales", "service", "dynamics", "windows",
                              "office", "bing", "edge", "azure", "fabric", "power", "viva", "teams", "database", "db",
                              "sql", "query", "mouse", "text", "server", "client", "result"})
# ... and a word just after it ('Copilot Studio', 'Copilot Pro', 'Cursor pagination'), or 'for' with another maker's
# product ('Copilot for Microsoft 365')
_NOT_TOOL_AFTER = frozenset({"studio", "pro", "pages", "pagination", "paging", "position", "positions", "based",
                             "style", "styles", "alimentarius", "connection", "connections"})
_OTHER_MAKERS = frozenset({"microsoft", "m365", "365", "sales", "service", "security", "dynamics"})
# A word that joins a name in a skills item to another tool or to the work ('Copilot and Cursor', 'Copilot and/or
# Cursor', 'Pair Programming with Copilot'): no product's own name, nor is a mark ('Claude Code / Cursor', 'Copilot &
# Cursor')
_TOOLS_JOINED = frozenset({"and", "or", "and/or", "with"})
_SENTENCE_STOP = re.compile(r"[.!?;:()\n]")
AI_TOOLS_NOTE = "Skills: added "  # the note of the tools added; first_draft_notes keeps it while no skill changed


def _tool_key(name: str) -> str:
    return _SAME_TOOL.get(name.lower(), name.lower())


def _product_word_before(text: str) -> bool:
    """A capitalised word right before a name, within its sentence (`text`: from the sentence's start to the name),
    that is not the sentence's first word and ends no list item: the name is part of a product's own name ('Launched
    Claims Copilot', 'Built AI Copilot', 'with Relay Cursor Connections'), never 'Adopted Copilot' or 'Cursor,
    Copilot and Windsurf'."""
    words = text.split()
    return len(words) > 1 and words[-1][:1].isupper() and not words[-1].endswith(",")


def _another_sense(name: str, before: list[str], after: list[str], product: bool = False) -> bool:
    """Whether the words around an ambiguous name make it something else (`before`: the two words before it, in lower
    case): for 'Copilot' and 'Cursor', an article or an owner within those two words (_NOT_TOOL_OWNER: 'the claims
    Copilot'), or another maker's or a database's word right before it or before its version number right before it
    (_NOT_TOOL_BEFORE: 'Microsoft Copilot', 'Microsoft 365 Copilot', 'Windows 11 Copilot', 'a database Cursor'; never
    two words back otherwise: 'the GraphQL server with Cursor' is the tool); for those and 'Codex', a product's own
    name (`product`: a capitalised word before it in a sentence, _product_word_before, 'Claims Copilot'; a word before
    it in a skills item, 'AWS Copilot'), the word after it (_NOT_TOOL_AFTER: 'Copilot Studio', 'Cursor pagination',
    'Codex Alimentarius', 'Cursor Connections'), or 'Copilot for' another maker's product ('Copilot for Microsoft
    365'). Other names are only ever the tool. Missing the tool is the safe failure."""
    if name not in ("Copilot", "Cursor", "Codex"):
        return False
    words = [word.strip(".,;:") for word in after]
    near = [word.strip(",") for word in before]
    maker = bool(near) and (near[-1] in _NOT_TOOL_BEFORE  # 'Windows 11 Copilot': the maker before its version
                            or (len(near) == 2 and near[-1].isdigit() and near[0] in _NOT_TOOL_BEFORE))
    return (product or (name != "Codex" and (any(word in _NOT_TOOL_OWNER for word in near) or maker))
            or (bool(words) and words[0] in _NOT_TOOL_AFTER)
            or (name == "Copilot" and words[:1] == ["for"] and len(words) > 1 and words[1] in _OTHER_MAKERS))


def _coding_tools(text: str, written: bool = True) -> list[tuple[str, str]]:
    """(key, name as its maker writes it) of each AI coding tool the text names, in its order, once each. `written`: in
    a sentence, a name counts only as its maker writes it ('cursor' and 'codex' are words), and an ambiguous one only
    where nothing around it makes it something else (_another_sense: the two words before it, within its sentence,
    and the word after it); a skills item is read in any letter case ('Github Copilot'), and a word before an
    ambiguous name within the item makes it a product's own name ('AWS Copilot', 'Einstein Copilot', 'PL/SQL
    Cursor'), unless that word ends a list item, is only a mark between two tools or joins the name to another tool or
    to the work (_TOOLS_JOINED: 'Cursor, Copilot', 'Claude Code / Cursor', 'Copilot | Cursor', 'Copilot and/or
    Cursor', 'Pair Programming with Copilot'). Linear in the text's length: each name is read with the few words
    around it."""
    found: dict[str, str] = {}
    for match in _AI_TOOL.finditer(text):
        name = match.group(0)
        canonical = next(tool for tool in AI_CODING_TOOLS if tool.lower() == name.lower())
        if written and name != canonical:
            continue
        sentence = _SENTENCE_STOP.split(text[max(0, match.start() - 60):match.start()])[-1]
        after = text[match.end():match.end() + 40].lower().split()[:2]
        words = sentence.split()  # in a skills item, a word before the name ('AWS Copilot', 'Einstein Copilot')
        product = (_product_word_before(sentence) if written
                   else bool(words) and not words[-1].endswith(",") and words[-1].lower() not in _TOOLS_JOINED
                   and any(char.isalnum() for char in words[-1]))  # never a mark: 'Claude Code / Cursor'
        if not _another_sense(canonical, sentence.lower().split()[-2:], after, product):
            found.setdefault(_tool_key(name), canonical)
    return list(found.items())


def _joined(items: list[str]) -> str:
    """'A', 'A and B', 'A, B and C'."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _named_tools(resume: Resume) -> list[tuple[str, str]]:
    """(key, name) of each AI coding tool the bullets (the most recent job first) and then the summary name, in that
    order, once each (_coding_tools)."""
    return _coding_tools("\n".join([*(b for exp in resume.experience for b in exp.bullets), resume.summary]))


def add_ai_coding_tools(resume: Resume, prompt_version: str | None = None) -> list[str]:
    """Every AI coding tool the bullets or the summary name is in the skills (prompt v54, a run made since: None, a new
    run): one the skills do not list ('Claude Code' in a bullet, 'Copilot' alone in the skills) joins the first row
    that lists another AI coding tool, in the order the bullets (the most recent job first) and then the summary name
    them, as the text writes it ('GitHub Copilot'), right after the last tool there that the summary or a bullet shows
    or names by another of its names ('Copilot' for the row's 'GitHub Copilot'): shape_skills keeps those next to each
    other. When the text names none of the row's tools, they go after the last one there, and shape_skills puts what
    the bullets show before a related tool nothing names, or cuts that tool for room. The note names what was added,
    never where ('Skills: added Claude Code, as the bullets or the summary name it.'): the skills are shaped again
    after the page fit removes bullets (run_tailor) and after the rewrite pass rewrites them (its build(), while
    first_draft_notes keeps this note when no skill changed), and when the bullet that named the other tool goes or no
    longer names it, that tool may drop among the related tools, away from the added one. With no such row, nothing is
    added: the row is the model's to choose. 'GitHub Copilot' and 'Copilot' are one tool. Runs before shape_skills,
    which keeps each row to one line. Changes the resume; returns a note naming what was added."""
    if not made_since(prompt_version, JOB_MATCH):
        return []
    named = _named_tools(resume)
    listed = {key for group in resume.skills for item in group.skills for key, _name in _coding_tools(item, False)}
    new = [name for key, name in named if key not in listed]
    row = next((group for group in resume.skills if any(_coding_tools(item, False) for item in group.skills)), None)
    if not new or row is None:
        return []
    evidence, keys = evidence_text(resume), {key for key, _name in named}
    tools = [index for index, item in enumerate(row.skills) if _coding_tools(item, False)]
    shown = [index for index in tools if _shown(evidence, row.skills[index])
             or any(key in keys for key, _name in _coding_tools(row.skills[index], False))]
    at = max(shown or tools)
    row.skills[at + 1:at + 1] = new
    them = "it" if len(new) == 1 else "them"
    return [f"{AI_TOOLS_NOTE}{_joined(new)}, as the bullets or the summary name {them}."]


# ---------------------------------------------------------------------- the line under the name, filled
# Prompt v56 (the owner: "the headline is too simple"): the model gives 6 areas, the most important first, and when
# fewer than MAX_SPECIALTIES pass, the app fills the line from the post's terms (fill_specialties), naming what it added
SPECIALTIES_ADDED_NOTE = "Specialties: added "
# a tool's or a maker's name, whole, as its maker writes it (kept as written, and named only when a bullet shows it)
_TOOL_NAMES = frozenset(name.casefold() for name in (*OFFICIAL_NAMES, *_TOOL, *KNOWN_TOOLS, *COMMON_YEAR,
                                                     *AI_CODING_TOOLS))
_SMALL_WORDS = frozenset({"a", "an", "and", "as", "at", "by", "for", "from", "in", "of", "on", "or", "the", "to", "via",
                          "with"})


def _tool_term(term: str) -> bool:
    """The post's term names a tool, a platform or a language ('PostgreSQL', 'Kubernetes', 'Python', 'gRPC', 'S3'):
    one the app knows by name, or a word written as a product's name, with a capital or a digit inside it."""
    def named(word: str) -> bool:  # 'PostgreSQL', 'gRPC', 'S3', 'EC2'
        digits = any(ch.isdigit() for ch in word) and any(ch.isalpha() for ch in word)
        return bool(_INNER_CAPITAL.search(word)) or digits

    return term.casefold() in _TOOL_NAMES or languages.only_language(term) or any(map(named, term.split()))


def _proper_name(term: str) -> bool:
    """The post's term is one word written as a name, with a capital first and not all in capitals ('Pinecone',
    'Dagster'): a tool the app may not know by name, so the fill takes it only when a bullet shows it. Never an
    industry ('Healthcare')."""
    return len(term.split()) == 1 and term[:1].isupper() and not term.isupper() and _industry(term) is None


def _as_printed(term: str, text: str) -> str | None:
    """The term as `text` prints it whole, the first time it does so with a capital ('PostgreSQL' for the post's
    'postgresql', 'React' after a 'react to', 'Go' after a 'go live'); in small letters only when the post writes it so
    too ('pytest'); else None, and the post's own form is printed (_capitalized): never 'react' the verb, the 'go' of
    'go live' or 'observability' written mid-sentence."""
    forms = [found.group(0) for found in re.finditer(rf"(?<![\w.]){re.escape(term)}(?![\w+#])", text, re.IGNORECASE)]
    written = [form for form in forms if form != form.lower()]
    return written[0] if written else (forms[0] if forms and term == term.lower() else None)


# What a post's analysis may list that is no area of the line under the name, though the summary or a bullet shows it
# (prompt v56: the fill takes skill areas, platforms and tools): the people the engineer works with or serves and the
# practices step 1 adds to the must-haves ('QA', 'stakeholders', 'customers', 'security teams', 'nurses', 'founders',
# 'vendors', 'documentation': with validate._PEOPLE_OR_DOCS and _PEOPLE_ITEM; an area about them, such as 'Identity
# Providers' or 'Vendor Management', stays), a soft must-have or a phrase any post uses ('technical tradeoffs', 'best
# practices'), a spoken language, also with its level ('Fluent English', 'English (C1)'), a degree, and the way or the
# terms of the work ('remote', 'remote-first', 'on-call rotation', 'full-time', 'equity')
_NOT_AN_AREA = re.compile(
    r"(?:^|\s)(?:customers|clients|users|teams?|pms|clinicians|patients|people|nurses|physicians|doctors|executives"
    r"|leaders|founders|partners|vendors|merchants|sellers|students|teachers|staff)$"
    r"|^(?:(?:fluent|business|written|spoken|native)\s+)?(?:english|german|french|spanish|italian|portuguese|dutch"
    r"|polish|japanese|mandarin|chinese|korean|hindi|arabic)(?:\s+(?:fluency|\(?(?:fluent|[abc][12])\)?))?$"
    r"|\bdegree\b|\bbachelor'?s?\b|\bmaster's\b|\bph\.?d\b|\bcitizenship\b"
    r"|^(?:remote|hybrid|on-?site|on[\s-]?call|hiring|equity)(?:[\s-](?:first|rotation|support|only))?$"
    r"|^(?:full|part)[\s-]time$"
    r"|^(?:technical\s+)?trade-?offs$|^software\s+development$|^best\s+practices$|^production\s+systems$",
    re.IGNORECASE)


def _capitalized(term: str) -> str:
    """A post's term as the line under the name prints it: each word in small letters takes a capital ('agentic AI' ->
    'Agentic AI', 'data platform' -> 'Data Platform', 'end-to-end testing' -> 'End-to-End Testing'), but a small word
    after the first ('and', 'of'); acronyms and names written with capitals stay as written ('RAG', 'PostgreSQL',
    'gRPC'), and so does a tool's name the app knows, such as one its maker writes in small letters ('pytest', 'dbt'):
    the fill prints a tool as a bullet prints it whole with its capitals, or in small letters as the post writes it
    (_as_printed), when it finds it there."""
    if term.casefold() in _TOOL_NAMES:  # a tool's name, as the post writes it
        return term

    def word(part: str, first: bool) -> str:
        if not (part.isalpha() and part.islower()) or (not first and part in _SMALL_WORDS):
            return part
        return part[0].upper() + part[1:]

    return " ".join("-".join(word(piece, first and not k) for k, piece in enumerate(token.split("-")))
                    for first, token in ((index == 0, token) for index, token in enumerate(term.split())))


def _area_parts(item: str) -> list[str]:
    """A specialty and each area it joins ('LLM Agents & RAG': 'LLM Agents' and 'RAG'), a bare slash pair's names too
    ('LLM Agents/RAG')."""
    return [part for joined in [item, *_SPECIALTY_JOIN.split(item)] for part in [joined, *_NAME_SLASH.split(joined)]
            if part.strip()]


def fill_specialties(resume: Resume, analysis: JDAnalysis | None, names: list[str] | tuple = (), special: str = "",
                     prompt_version: str | None = None, domain: str = "", post: str = "") -> list[str]:
    """The line under the name filled to MAX_SPECIALTIES (prompt v56, a run made since: `prompt_version`, None for a new
    run), run right after clean_specialties with the same arguments: while fewer areas are left, the post's must-have
    skills, then its keywords (`analysis`, the run's), in the post's order, that the summary or a bullet shows, each
    passing every check clean_specialties applies (_specialty_checks: never a title or a level, a quality or soft skill,
    a whole field, a certification, an industry the job is not in, the special title's specialty, over 4 words or 32
    characters), never a repeat in any letter case or form ('Data Platform' after 'Data Platforms'), also of one area
    that an item of the line, or the term, joins with another ('RAG' after 'LLM Agents & RAG', 'LLM Agents and RAG'
    after 'RAG': _area_parts), never an employer's name (the hiring company's or one of the person's), never what is
    no area (_NOT_AN_AREA: the people and the practices the post names, 'QA', 'stakeholders', 'nurses',
    'documentation', a soft must-have, a spoken language, a degree or the way of work), and a tool, a platform or a
    language (_tool_term), or a word written as a name (_proper_name: 'Pinecone'), only when a bullet shows it. A tool
    or a name is written as a bullet prints it with its capitals ('PostgreSQL' for the post's 'postgresql'; never
    'react' the verb, or 'observability' mid-sentence: _as_printed), else as the post writes it, and any other term
    with capitals (_capitalized).
    The title line still leaves off the last ones that do not fit on its one line (pdf.title_line). Changes the resume;
    returns a note naming what was added (the admin's, as the notes of what was left out), or none: a full line, an
    older run or no analysis."""
    if analysis is None or not made_since(prompt_version, FULL_LINES) or len(resume.specialties) >= MAX_SPECIALTIES:
        return []
    reason_for = _specialty_checks(resume, names, special, prompt_version, domain, post)
    bullets = "\n".join(bullet for exp in resume.experience for bullet in exp.bullets)
    seen = {item.casefold() for item in resume.specialties}
    # never an employer's name: the hiring company's (an analysis may list it as a keyword) or one of the person's
    employers = {" ".join(name.split()).casefold() for name in [analysis.company, *(company.name for company in
                                                                                    resume.profile.companies)]}
    added: list[str] = []
    for raw in [*analysis.must_have_skills, *analysis.keywords]:
        term = " ".join(raw.split())
        if len(resume.specialties) + len(added) >= MAX_SPECIALTIES:
            break
        line = [part for item in [*resume.specialties, *added] for part in _area_parts(item)]  # each joined area too
        term_parts = _area_parts(term)
        tool = _tool_term(term) or _proper_name(term)
        if (not term or reason_for(term, seen) is not None or term.casefold() in employers
                or _NOT_AN_AREA.search(term) or _PEOPLE_ITEM.search(term) or _PEOPLE_OR_DOCS.search(term)
                or any(mentions(item, part) and mentions(part, item) for item in line for part in term_parts)
                or (tool and not _specialty_shown(bullets, term))):
            seen.add(term.casefold())
            continue
        seen.add(term.casefold())
        added.append((_as_printed(term, bullets) if tool else None) or _capitalized(term))
    if not added:
        return []
    resume.specialties = [*resume.specialties, *added]
    quoted = [_quote(item) for item in added]
    listed = quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} and {quoted[-1]}"
    return [(f"{SPECIALTIES_ADDED_NOTE}{listed} from the job post, as the summary or a bullet shows "
             f"{'it' if len(added) == 1 else 'them'}.")]


# ---------------------------------------------------------------------- checks
_WEAK_OPENING = re.compile(
    r"^\s*(?P<word>used|use|uses|using|supported|support|supports|supporting|ran|run|runs|running|helped|help|helps"
    r"|handled|handle|handles)\b(?:\s+(?P<next>[A-Za-z][\w-]*))?",
    re.IGNORECASE)
_WEAK_BASE = {"used": "use", "uses": "use", "using": "use", "supported": "support", "supports": "support",
              "supporting": "support", "ran": "run", "runs": "run", "running": "run", "helped": "help",
              "helps": "help", "handled": "handle", "handles": "handle"}


def weak_openers(resume: Resume) -> list[str]:
    """Bullets that open with a weak verb ('Used ...', 'Supported ...', 'Run ...'): it says nothing about what was
    built, changed or decided. An opening that is a noun is fine ('Support tickets fell ...', 'Use cases ...', 'Running
    costs fell ...'); a past or third-person form is never one ('Supported engineer onboarding ...' is the verb)."""
    found = []
    for exp in resume.experience:
        for bullet in exp.bullets:
            match = _WEAK_OPENING.match(bullet)
            if not match:
                continue
            word = match.group("word").lower()
            base = _WEAK_BASE.get(word, word)
            # only the bare verb ('Support tickets', 'Use cases') or 'Running' ('Running costs') can open a noun
            if word in (base, "running") and (match.group("next") or "").lower() in tense.NOUN_AFTER.get(base, ()):
                continue
            found.append(bullet)
    return found


MIN_WEAK_OPENERS_FOR_RETRY = 2


def text_lines(resume: Resume, paper: str = "Letter", style: FitStyle | None = None) -> tuple[int, list[list[int]]]:
    """(the summary's lines, each job's bullets' lines) at the design's own sizes, or at `style` (a saved run's own)."""
    from ..render.pdf import resume_sheet

    sheet = resume_sheet(resume, style or design_style(paper))
    line = sheet.size * sheet.line
    summary = len(sheet.wrap([sheet.text_run(resume.summary)], sheet.width, sheet.size))
    return summary, [[round(sheet.bullet_height(bullet) / line) for bullet in exp.bullets]
                     for exp in resume.experience]


MAX_BULLET_LINES, MAX_SUMMARY_LINES = 2, 4  # the summary: four lines at most since prompt v45
SUMMARY_LINES_V38 = 3  # ... and three in a run made before it (the one-page rule, prompt v38)
MIN_LONG_BULLETS_FOR_RETRY = 2


def summary_line_limit(prompt_version: str | None = None) -> int:
    """The most lines the summary of a run made with `prompt_version` takes (None: the current prompt): 4 since
    prompt v45, 3 before it (validate.fuller_summary)."""
    return MAX_SUMMARY_LINES if fuller_summary(prompt_version) else SUMMARY_LINES_V38


def long_text(resume: Resume, paper: str = "Letter", style: FitStyle | None = None,
              prompt_version: str | None = None) -> tuple[list[str], int]:
    """(bullets of 3 lines or more, the summary's lines when over its limit, else 0) at the design's own sizes, or at
    `style` (a saved run's own); the limit is that of the prompt the run was made with (summary_line_limit: 4 lines
    since prompt v45, 3 before; None: the current prompt)."""
    summary, lines = text_lines(resume, paper, style)
    long = [bullet for exp, counts in zip(resume.experience, lines) for bullet, n in zip(exp.bullets, counts)
            if n > MAX_BULLET_LINES]
    return long, summary if summary > summary_line_limit(prompt_version) else 0


# ---------------------------------------------------------------------- full last lines (prompt v56)
# The owner's rule since prompt v56: every bullet ends near the end of its line, one full line or two full lines, and
# the summary's last line is nearly full. A last line that fills less than FULL_LINE of its line's width ends short;
# the words to add bring it to about FILL_AIM. The prompt's ranges end at LINE_TOP of a line: a line breaks between
# words, so a text that would fill its last line to the end may run onto one more (prompts.line_targets). The summary
# aims at SUMMARY_FULL_LINES full lines, about 45-50 usual words, within its 45-60: four full lines would need about 65
FULL_LINE = 0.7
FILL_AIM = 0.9
LINE_TOP = 0.93
SUMMARY_FULL_LINES = 3


@dataclass(frozen=True)
class Ending:
    """How a text ends as the PDF prints it (text_endings): the summary (`company_index` and `index` None) or a bullet,
    named as the draft numbers it (its job's company_index, and its number in the job from 0). `lines` are its
    wrapped lines, `fill` how much of its line's width the last one fills (0..1), `add` the words to add to bring that
    line to about FILL_AIM (0 when it is there already), from the text's own average word width, and `cut` the words
    to cut so it ends one line sooner (0 for a text of one line): as many as its last line is wide in that average
    word, and never fewer than the words it holds (a last line of short words, '41 to 6 a week.', holds more)."""
    company_index: int | None
    index: int | None
    lines: tuple[str, ...]
    fill: float
    add: int
    cut: int


def _ending(wrapped: list, text: str, width: float, size: float, company_index: int | None = None,
            index: int | None = None, weight: str = "") -> Ending:
    """One text's Ending from its lines as the renderer wraps it at `width` and `size` (`wrapped`), its words measured
    in the body text's `weight` (the sheet's: EB Garamond since layout 4; Inter's regular when not given)."""
    from ..render.pdf import REGULAR, text_width

    lines = tuple("".join(piece.text for piece in line) for line in wrapped) or ("",)
    last = sum(piece.width for piece in wrapped[-1]) if wrapped else 0.0
    words = len(text.split())
    average = text_width(text, weight or REGULAR, size) / words if words else 0.0  # a word and its space
    add = max(0, math.ceil((FILL_AIM * width - last) / average)) if average else 0
    cut = max(math.ceil(last / average), len(lines[-1].split())) if average and len(lines) > 1 else 0
    return Ending(company_index, index, lines, last / width if width > 0 else 1.0, add, cut)


def text_endings(resume: Resume, paper: str = "Letter", style: FitStyle | None = None) -> list[Ending]:
    """How the summary, then each bullet in order, ends as the PDF prints it (Ending), at the design's own sizes for
    `paper`, or at `style` (a saved run's own): the same sheet, wrap, widths and runs as text_lines and the renderer
    (resume_sheet and Sheet.wrap: the summary across the text's width, a bullet from its hanging indent)."""
    from ..render.pdf import resume_sheet

    sheet = resume_sheet(resume, style or design_style(paper))

    def ending(text: str, width: float, company_index: int | None = None, index: int | None = None) -> Ending:
        return _ending(sheet.wrap([sheet.text_run(text)], width, sheet.size), text, width, sheet.size, company_index,
                       index, sheet.body_weight)

    endings = [ending(resume.summary, sheet.width)]
    for exp in resume.experience:
        endings += [ending(bullet, sheet.width - sheet.text_x, exp.company_index, index)
                    for index, bullet in enumerate(exp.bullets)]
    return endings


def measure_style(measure: str) -> FitStyle:
    """The style a run's texts are measured at, from its `measure`: a paper ('Letter', 'A4': the design's own sizes on
    it), or a run's own style as JSON (a Plan B run in the person's own design, FitStyle.layout 5). A measure is a
    string, so the measures below can be cached by it; the demo model is given it (measure_of)."""
    return FitStyle.model_validate_json(measure) if measure.startswith("{") else design_style(measure)


def measure_of(context: dict) -> str:
    """A run's measure (measure_style) from what the model is sent alongside the prompt: its own style when it is laid
    out in the person's own design (`style`, as JSON), else its paper."""
    style = context.get("style")
    if style:
        return FitStyle.model_validate(style).model_dump_json()
    return context.get("paper") or "Letter"


@lru_cache(maxsize=8)
def _widths(paper: str) -> tuple[float, float, float, str]:
    """(a bullet's width, the summary's width, the size, the body text's weight) at the design's own sizes for
    `paper`, or at a run's own style (`paper` its measure: measure_style)."""
    from ..render.pdf import _resume_page

    sheet = _resume_page(measure_style(paper))
    return sheet.width - sheet.text_x, sheet.width, sheet.size, sheet.body_weight


def text_ending(text: str, paper: str = "Letter", bullet: bool = True, style: FitStyle | None = None) -> Ending:
    """How one text ends as the PDF prints it (Ending): a bullet (`bullet`), or the summary, at the design's own sizes
    for `paper` (or a measure, measure_style), or at a run's own `style` (a Plan B run in the person's own design), at
    the widths text_endings reads and with the wrap the sheet uses (wrap_runs), without laying a resume out: the demo
    model measures what it writes with it."""
    from ..render.pdf import Run, wrap_runs

    bullet_width, summary_width, size, weight = _widths(style.model_dump_json() if style else paper)
    width = bullet_width if bullet else summary_width
    return _ending(wrap_runs([Run(text, weight=weight)], width, size), text, width, size, weight=weight)


def short_endings(resume: Resume, paper: str = "Letter", style: FitStyle | None = None) -> list[Ending]:
    """The texts that end short (text_endings): each bullet whose last line fills less than FULL_LINE of its line, one
    of one line too, and the summary when its last line does, the summary first. The rewrite pass names each one with
    its words to add or cut (tailor.short_ending_fix)."""
    return [ending for ending in text_endings(resume, paper, style) if ending.fill < FULL_LINE]


# A resume's usual text (a bullet with figures, a summary's opening), whose full lines as the renderer wraps it at the
# design's sizes give the characters a line holds (line_chars): what the prompt tells the model (prompt v56)
LINE_SAMPLE = ("Rebuilt the order sync service behind the partner REST API in Go with idempotent retries, cutting "
               "failed syncs from 41 to 6 a week for 4.6K merchants. Senior Data Engineer with 9+ years of experience "
               "building data platforms for healthcare companies (HIPAA).")


def line_chars(paper: str = "Letter", style: FitStyle | None = None) -> tuple[int, int]:
    """(a bullet line's characters, a summary line's characters), spaces included, at the design's own sizes for `paper`
    (or `style`): the characters of a full line, with the space it breaks at, as the renderer wraps LINE_SAMPLE said 6
    times over (the average of its full lines). A line breaks between words, so it holds a little less than its width
    over the average character's."""
    from ..render.pdf import _resume_page, wrap_runs

    sheet = _resume_page(style or design_style(paper))
    sample = [sheet.text_run(" ".join([LINE_SAMPLE] * 6))]

    def held(width: float) -> int:
        full = wrap_runs(sample, width, sheet.size)[:-1]  # the last line is not full
        return round(sum(len("".join(piece.text for piece in line)) + 1 for line in full) / len(full))

    return held(sheet.width - sheet.text_x), held(sheet.width)


_SO_ENDING = re.compile(r",?\s+so\s+(?:that\s+)?(?!(?:far|much|many|few|long|well)\b)[a-z]", re.IGNORECASE)
MAX_SO_ENDINGS_PER_JOB = 1


def ends_on_so(bullet: str) -> bool:
    """Whether a bullet ends with a "so ..." clause, as so_endings reads one (after its first 30%)."""
    return any(m.start() > len(bullet) * 0.3 for m in _SO_ENDING.finditer(bullet))


def so_endings(resume: Resume) -> list[tuple[str, list[str]]]:
    """(employer, its bullets) for each job where more than one bullet ends with a "so ..." clause: the reviewer asked
    for varied endings."""
    found = []
    for exp in resume.experience:
        ending = [bullet for bullet in exp.bullets if ends_on_so(bullet)]
        if len(ending) > MAX_SO_ENDINGS_PER_JOB:
            found.append((resume.profile.companies[exp.company_index].name, ending))
    return found


MIN_CURRENT_FIGURE_BULLETS = 2


def notes_figure_tip(profile: Profile) -> str | None:
    """A tip when the current job's project notes give fewer than 2 figures: the AI uses the person's own numbers
    first, and the reviewer wants that job's scale and results."""
    from .notes import clean_notes

    for index, company in enumerate(profile.companies):
        if is_current(company, index):
            if len(note_figures(clean_notes(company.projects))) >= MIN_CURRENT_FIGURE_BULLETS:
                return None
            return (f"Tip: add numbers for {company.name} to its project notes on the Profile page (users or runs per "
                    "day, tests run and regressions caught, a cost saved): the AI uses your own numbers first.")
    return None


def summary_words(resume: Resume) -> int:
    return word_count(resume.summary)
