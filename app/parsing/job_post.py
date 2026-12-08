"""Who is hiring, where the job is done and what it pays, read from a pasted job post with plain rules: free, nothing is
sent, and quick (a few milliseconds even for the longest post the site takes). The Tailor page shows this at once; the
AI is asked afterwards only for what these rules did not find (app/pipeline/job_facts.py). The demo model reads with
the same rules.

Every pattern here is linear in the text's length: no pattern can try again at every position of a long run of the
same character (each one starts at a word's start, a currency sign or a fixed word), and names have at most 4 words."""
from __future__ import annotations

import re

from ..schemas import JobFacts

# ------------------------------------------------------------------ work mode
HYBRID_RE = re.compile(r"\bhybrid\b", re.IGNORECASE)
REMOTE_RE = re.compile(
    r"\bremote\b(?![- ](?:teams?|customers?|colleagues|users|clients|partners)\b)"
    r"|\bwork(?:ing)?[- ]from[- ]home\b|\bWFH\b", re.IGNORECASE)
# "Remote: No", "not a remote role", "no remote work": the post says it is not remote
NOT_REMOTE_RE = re.compile(r"\bremote[ \t]*:[ \t]*no\b|\bnot[ \t]+(?:a[ \t]+|fully[ \t]+)?remote\b|\bno[ \t]+remote\b",
                           re.IGNORECASE)
ONSITE_RE = re.compile(
    r"\bon-?site\b|\bin[- ]office\b|\bin the office\b|\boffice[- ]based\b"
    r"|\b(?:5|five)[ \t]+days?[ \t]+(?:a|per)[ \t]+week\b", re.IGNORECASE)
_DAYS = r"(?:\d(?:[ \t]*[-–][ \t]*\d)?|one|two|three|four)"
OFFICE_DAYS_RE = re.compile(  # "3 days a week in our Austin office", "2-3 days a week on site", "2 days/week in office"
    rf"\b{_DAYS}[ \t]+days?[ \t]*(?:(?:a|per|each)[ \t]+week|/[ \t]*week)\b"
    r"(?:[ \t]+(?:in|at|on|from)[ \t][^.;,()\n]{0,30}?(?=[.;,()\n]|$))?"
    rf"|\b{_DAYS}[ \t]+days?[ \t]+(?:in|at)[ \t]+(?:the[ \t]+|our[ \t]+)?office\b",
    re.IGNORECASE)
REMOTE_DETAIL_RE = re.compile(r"\bremote[ \t]*\(([^()\n]{2,40})\)", re.IGNORECASE)  # "Remote (US only)"

# ------------------------------------------------------------------ salary
_NUMBER = r"(?<![\d,.])(?:\d{1,3}(?:[,.]\d{3})+|\d+)(?:\.\d{1,2})?"  # 140,000 or 70.000 or 22.50, from its start
_AMOUNT = rf"{_NUMBER}(?:[ \t]?[kK])?(?![\w%])"  # 140,000 or 120k, never the 50 of "$50M" or "40%"
_SIGN = r"(?:[$£€]|\b(?:USD|EUR|GBP|CAD|AUD)[ \t]?)"
_SIGN_AFTER = r"(?:[ \t]?[$£€]|[ \t](?:USD|EUR|GBP|CAD|AUD)\b)"
_TO = r"[ \t]?(?:-|–|—|to)[ \t]?"
_PERIOD = (r"(?:[ \t]*(?:per|a|an|/)[ \t]*(?:year|yr|annum|hour|hr|month)\b"
           r"|[ \t]+(?:annually|yearly|hourly|monthly)\b)")
SALARY_RE = re.compile(
    # a range ("$140,000 - $180,000 per year", "USD 95,000 - 115,000"), then one amount with its period ("$45/hr")
    rf"{_SIGN}[ \t]?{_AMOUNT}{_TO}{_SIGN}?[ \t]?{_AMOUNT}{_PERIOD}?"
    rf"|{_AMOUNT}{_SIGN_AFTER}{_TO}{_AMOUNT}{_SIGN_AFTER}{_PERIOD}?"  # 70.000 € - 85.000 €
    rf"|{_SIGN}[ \t]?{_AMOUNT}{_PERIOD}|{_AMOUNT}{_SIGN_AFTER}{_PERIOD}"
)
# one amount without a period counts only after a pay label ("Salary: $90,000", not "$5,000 signing bonus")
LABELLED_PAY_RE = re.compile(
    rf"\b(?:salary|pay|compensation|base pay|pay range|salary range)\b[^\n$£€]{{0,24}}?({_SIGN}[ \t]?{_AMOUNT})",
    re.IGNORECASE)

# ------------------------------------------------------------------ company
_WORD = r"[A-Z][A-Za-z0-9&'-]{0,40}(?:\.[A-Za-z0-9&'-]{1,40}){0,3}"  # a dot only inside: 'Contoso.io'
NAME = rf"{_WORD}(?:[ \t]+(?:&[ \t]+)?{_WORD}){{0,3}}\.?"  # 1 to 4 capitalised words: 'Northwind Labs', 'Contoso Ltd.'
LABEL_RE = re.compile(  # "Company: Contoso", "Employer: Fabrikam Health" on a line of its own
    rf"^[ \t*#-]*(?i:Company(?:[ \t]+name)?|Employer|Hiring[ \t]+company|Organi[sz]ation)[ \t]*:[ \t]*({NAME})",
    re.MULTILINE)  # the label in any case, the name with its capital
HIRING_RE = re.compile(  # "Bluefin Commerce is hiring", "Fabrikam is seeking a ...", at a line's or sentence's start
    rf"(?:^|(?<=[.!?][ \t]))[ \t]*({NAME})[ \t]+(?:is|are)[ \t]+(?:hiring|looking|seeking|searching|recruiting)\b",
    re.MULTILINE)
AT_START_RE = re.compile(rf"^[ \t]*At[ \t]+({NAME})[ \t]*,", re.MULTILINE)  # "At Contoso, we build ..."
WE_ARE_RE = re.compile(rf"\bWe(?:'re|[ \t]+are)[ \t]+({NAME})[ \t]*[,.]")  # "We are Tailspin Toys, a studio ..."
ABOUT_RE = re.compile(rf"\bAbout[ \t]+({NAME})")  # "About Northwind Labs"
JOIN_RE = re.compile(rf"\bJoin[ \t]+(?:us[ \t]+at[ \t]+)?({NAME})")  # "Join Tailspin Toys as ...", "Join us at X"
AT_RE = re.compile(rf"\bat[ \t]+({NAME})")  # "Senior Engineer at Northwind Labs", near the top only
TOP_CHARS = 400  # how far "at X" is looked for: the post's first lines, where its title and company are
HOST_RE = re.compile(r"(?:@|https?://)([A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){1,4})")  # careers@contoso.com
CAPITALS_RE = re.compile(NAME)
HOST_PARTS = {"www", "careers", "jobs", "job", "apply", "boards", "hr", "recruiting", "talent", "work", "team"}
JOB_SITES = {"greenhouse", "lever", "workday", "myworkdayjobs", "ashbyhq", "smartrecruiters", "linkedin", "indeed",
             "example", "gmail", "outlook", "glassdoor", "workable", "bamboohr", "recruitee", "teamtailor"}

# Words that start no company name ("About the role", "Join our team", "at Scale"), and words that end one ("Contoso
# Senior Data Engineer" is Contoso)
STOP = {
    "The", "And", "With", "You", "Our", "We", "This", "That", "Will", "Have", "For", "Are", "Your", "From", "About",
    "Join", "Experience", "Requirements", "Responsibilities", "Role", "Team", "Company", "Job", "Work", "Years",
    "Strong", "Ability", "Must", "Preferred", "Required", "Us", "Who", "What", "Why", "How", "Here", "Remote",
    "Hybrid", "Least", "Scale", "Home", "Senior", "Junior", "Lead", "Principal", "Staff", "Benefits", "Salary",
    "Location", "Apply", "Position", "Opportunity", "Overview", "Summary", "Description", "Qualifications",
    "Skills", "Nice", "Bonus", "Perks", "Equal", "Hiring", "Looking", "Seeking", "Careers", "Career",
    "Life", "Culture", "Values", "Mission", "Diversity", "It", "They", "He", "She", "Its", "Their", "All", "Any",
    "Each", "Every", "Some", "One", "A", "An", "If", "In", "On", "At", "To", "Of", "As", "Is", "Be", "By", "Or",
    "Not", "No", "Yes", "Please", "Note", "Pay", "Compensation", "Full", "Part", "Time", "Contract", "Engineer",
    "Engineering", "Developer", "Manager", "Office", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December", "Today", "Now", "Then", "When", "Where", "Which", "While", "Day", "Week", "Month", "Year",
}
END_WORDS = {"Senior", "Junior", "Lead", "Principal", "Staff", "Remote", "Hybrid", "Engineer", "Developer", "Manager",
             "Designer", "Analyst", "Is", "Are", "Careers", "Jobs", "Hiring", "We", "Our", "The", "As", "In", "At"}
TECH = {  # tools a post names that are no company ("Senior Python Engineer at Python" reads none)
    "Python", "Java", "JavaScript", "TypeScript", "SQL", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Terraform",
    "React", "Spark", "Airflow", "Kafka", "Snowflake", "Linux", "Agile", "Scrum", "Go", "Ruby", "PHP", "Swift",
    "Kotlin", "PostgreSQL", "MySQL", "MongoDB", "Redis", "Excel", "Salesforce", "SAP", "Figma", "Jira", "Git",
}


def _clean(name: str, skip: frozenset[str] | set[str]) -> str:
    """The name as the post writes it, cut before a word that ends one; '' when it is no company name."""
    words = []
    for word in name.split():
        word_bare = word.strip(".,'-")
        if words and (word_bare in END_WORDS or word_bare in TECH):
            break
        words.append(word)
    out = " ".join(words).strip(" .,'-&")
    first = out.split()[0].strip(".,'-") if out else ""
    if not out or first in STOP or first in TECH or out in TECH or out in skip or len(out) < 2:
        return ""
    return out


def _host_name(jd: str, skip: frozenset[str] | set[str]) -> str:
    """The name of the company whose address the post gives ('careers@contosopharma.com'), as the post writes it
    ('Contoso Pharma'): only a name the post writes in capitals elsewhere, so it is never made up from an address."""
    wanted: set[str] = set()  # a set: a post with many addresses and names is still read in linear time
    for match in HOST_RE.finditer(jd):
        parts = [part.lower() for part in match.group(1).split(".")[:-1] if part.lower() not in HOST_PARTS]
        if parts and parts[-1] not in JOB_SITES and len(parts[-1]) >= 3:
            wanted.add(parts[-1].replace("-", ""))
    if not wanted:
        return ""
    for match in CAPITALS_RE.finditer(jd):
        words = match.group(0).split()
        for size in range(len(words), 0, -1):  # the longest run of words that spells the address's name
            name = " ".join(words[:size]).strip(".,'-")
            if re.sub(r"[^a-z0-9]", "", name.lower()) in wanted:
                return _clean(name, skip)
    return ""


def read_company(jd: str, skip: frozenset[str] | set[str] = frozenset()) -> str:
    """'Company: Globex', 'Bluefin Commerce is hiring', 'At Contoso, ...', 'We are X,', 'About Acme Corp', 'Join X',
    '... at Stripe' near the top, or the name an email or web address spells -> the
    name, in that order; '' when the post names none. `skip`: words that are no company here (the demo's keywords)."""
    top = jd[:TOP_CHARS]
    for pattern, text in ((LABEL_RE, jd), (HIRING_RE, jd), (AT_START_RE, jd), (WE_ARE_RE, jd), (ABOUT_RE, jd),
                          (JOIN_RE, jd), (AT_RE, top)):
        for match in pattern.finditer(text):
            name = _clean(match.group(1), skip)
            if name:
                return name
    return _host_name(jd, skip)


def read_work_mode(jd: str) -> tuple[str, str]:
    """(work mode, detail): hybrid before remote before on-site; the office days of a hybrid job, the place of a remote
    one ('US only')."""
    if HYBRID_RE.search(jd):
        days = OFFICE_DAYS_RE.search(jd)
        return "Hybrid", days.group(0).strip() if days else ""
    if REMOTE_RE.search(jd) and not NOT_REMOTE_RE.search(jd):
        detail = REMOTE_DETAIL_RE.search(jd)
        return "Remote", detail.group(1).strip() if detail else ""
    if ONSITE_RE.search(jd) or NOT_REMOTE_RE.search(jd):
        return "On-site", ""
    return "Not stated", ""


def read_salary(jd: str) -> str:
    """The pay as the post writes it, with its currency and period: a range, one amount with its period, or one amount
    after a pay label; '' when it states none."""
    pay = SALARY_RE.search(jd)
    if pay:
        return pay.group(0).strip(" .,")
    labelled = LABELLED_PAY_RE.search(jd)
    return labelled.group(1).strip(" .,") if labelled else ""


def read_job_facts(jd: str, skip: frozenset[str] | set[str] = frozenset()) -> JobFacts:
    mode, detail = read_work_mode(jd)
    return JobFacts(company=read_company(jd, skip), work_mode=mode, work_mode_detail=detail, salary=read_salary(jd))


def missing_fields(facts: JobFacts) -> list[str]:
    """The fields the rules did not find, of 'company', 'work_mode' and 'salary'."""
    return [name for name, empty in (("company", not facts.company), ("work_mode", facts.work_mode == "Not stated"),
                                     ("salary", not facts.salary)) if empty]
