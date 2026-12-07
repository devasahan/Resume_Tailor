"""The tense of resume bullets.

Every job is written in the past tense, the current one too ("Built", "Led"; app/prompts/system.md, BULLETS, prompt
v46). A model sometimes slips ("Build the claims agent ...", "Lead the claims API migration ..."), so a bullet's
opening verb, and the verbs joined to it ("Design and run ..."), are put in the past here (past_opening); after a
verb that fits both tenses, only the verbs joined to it ("Set up and run ..." -> "Set up and ran ..."). As in
spelling.py, only words in the lists below are changed: an unknown word stays as written, and so does an opening that
reads as a noun or a name ("Lead time fell from ...", "Lead data engineer on ...", "Partner integrations replaced
..."). No other word is ever changed: a bullet with a second verb phrase in its opening's own form ("Design the claims
API, write the OpenAPI spec and ...", "Leads ..., owns ... and ships ...") is left whole, as changing its opening alone
would leave its verbs in two forms. Only that form counts: "Leads the data team and automated ..." becomes "Led the
data team and automated ...", as its later verb was in the past already. A bullet left whole in the present only
because changing it was not safe is named instead (other_tense), so the rewrite pass and the admin are told; so is one
the app cannot tell from a noun ("Build data pipelines in Airflow ..."), one kept for a posting term, and one whose
verb that fits both tenses goes on in the present ("Set up Grafana dashboards and add PagerDuty alerts ..."):
still_present, read only for a run made since prompt v46.

A run made before prompt v46 wrote its current job in the present tense ("Build", "Lead"), and its checks still read
it by that rule (other_tense with `current`), so a saved run's notes stay as they were. present_opening is that rule's
step, which put a past opening there in the present, the same way: an adjective opening stays ("Shared dashboards
replaced ...", "Automated Spark tests catch ..."), and so does a bullet with a second past verb phrase ("Rebuilt ...,
wrote 300 pytest cases and caught ..."). A past opening is never turned into a weak present one ("Ran" into "Run",
"Used" into "Use"): such a bullet is rewritten instead (validate.weak_openers); nor into a command when it is true only
in the past ("Promoted to ...", "Won the 2025 hackathon"). A duty is, also before "to" or "as" ("Reported to the CTO"
-> "Report to the CTO").
"""
from __future__ import annotations

import re

from .spelling import EU_ONLY, _with_case, us_word

# base -> past, where the past is not the base plus -ed
IRREGULAR = {
    "become": "became", "begin": "began", "break": "broke", "bring": "brought", "build": "built", "buy": "bought",
    "catch": "caught", "choose": "chose", "deal": "dealt", "do": "did", "draw": "drew", "drive": "drove",
    "fall": "fell", "fight": "fought", "find": "found", "fly": "flew", "get": "got", "give": "gave", "go": "went",
    "grow": "grew", "hold": "held", "keep": "kept", "lay": "laid", "lead": "led", "lend": "lent", "make": "made",
    "meet": "met", "outgrow": "outgrew", "overcome": "overcame", "oversee": "oversaw", "pay": "paid",
    "rebuild": "rebuilt", "redo": "redid", "remake": "remade", "rerun": "reran", "rethink": "rethought",
    "rewrite": "rewrote", "rise": "rose", "run": "ran", "see": "saw", "seek": "sought", "sell": "sold", "send": "sent",
    "shrink": "shrank", "speak": "spoke", "speed": "sped", "spend": "spent", "spin": "spun", "stand": "stood",
    "take": "took", "teach": "taught", "tell": "told", "think": "thought", "understand": "understood",
    "undertake": "undertook", "uphold": "upheld", "win": "won", "withdraw": "withdrew", "write": "wrote",
}
# an opening that is always the verb, never an adjective before its noun ('Made nightly builds 21% faster', 'Built
# ranking models that make ...'): a simple past whose participle differs, and 'built', 'made', 'led'. Not 'Paid search
# campaigns drove ...', 'Thought leadership posts drove ...', 'Rebuilt onboarding flows lift ...' or 'Custom-built ...'
_VERB_ONLY_PASTS = frozenset({"built", "made", "led", "wrote", "rewrote", "grew", "outgrew", "drove", "took",
                              "undertook", "gave", "began", "broke", "chose", "drew", "flew", "rose", "saw",
                              "oversaw", "shrank", "spoke", "withdrew", "overcame", "did", "redid"})
# the past is the base itself: nothing to change ("Cut", "Set up")
SAME = frozenset({
    "bid", "broadcast", "cast", "cut", "forecast", "hit", "let", "offset", "put", "quit", "read", "reset", "rid",
    "set", "shed", "shut", "split", "spread", "upset",
})
# the last consonant doubles: plan -> planned
DOUBLED = frozenset({
    "admit", "chat", "commit", "compel", "control", "debug", "dub", "emit", "equip", "excel", "flag", "format", "log",
    "map", "omit", "patrol", "permit", "pin", "plan", "plot", "plug", "prep", "program", "propel", "refer", "remap",
    "replan", "rig", "scan", "scrap", "scrub", "ship", "slot", "spot", "step", "stop", "submit", "swap", "tag",
    "transfer", "trim", "unpin", "unplug", "unwrap", "vet", "wrap",
})
# the past adds -ed, -d (after a final e) or -ied (after a consonant and y)
REGULAR = frozenset({
    "accelerate", "achieve", "acquire", "adapt", "add", "address", "adjust", "administer", "adopt", "advise",
    "advocate", "align", "allocate", "analyze", "answer", "anticipate", "apply", "approve", "architect", "archive",
    "arrange", "assemble", "assess", "assign", "assist", "attain", "audit", "augment", "author", "automate", "balance",
    "benchmark", "boost", "brief", "budget", "calculate", "calibrate", "capture", "catalog", "centralize", "certify",
    "chair", "champion", "change", "chart", "check", "clarify", "classify", "clean", "close", "coach", "codify",
    "collaborate", "collect", "combine", "communicate", "compare", "compile", "complete", "compose", "compress",
    "compute", "conduct", "configure", "connect", "consolidate", "construct", "consult", "containerize", "contribute",
    "convert", "coordinate", "correct", "craft", "create", "cultivate", "curate", "customize", "decommission",
    "decouple", "decrease", "deduplicate", "define", "delegate", "deliver", "demonstrate", "deploy", "deprecate",
    "derive", "design", "detect", "determine", "develop", "devise", "diagnose", "digitize", "direct", "discover",
    "dispatch", "distribute", "document", "double", "draft", "earn", "edit", "educate", "eliminate", "embed", "enable",
    "encrypt", "enforce", "engage", "engineer", "enhance", "enrich", "ensure", "establish", "estimate", "evaluate",
    "examine", "execute", "expand", "expedite", "experiment", "explain", "explore", "export", "expose", "extend",
    "extract", "facilitate", "finalize", "fix", "follow", "formalize", "formulate", "gather", "generate", "govern",
    "guide", "halve", "handle", "harden", "harmonize", "help", "hire", "host", "identify", "implement", "import",
    "improve", "incorporate", "increase", "index", "influence", "inform", "ingest", "initiate", "inspect", "install",
    "institute", "instrument", "integrate", "interpret", "interview", "introduce", "invent", "invest", "investigate",
    "isolate", "iterate", "join", "justify", "label", "launch", "lift", "load", "localize", "locate", "lower",
    "maintain", "manage", "market", "maximize", "measure", "mediate", "mentor", "merge", "migrate", "minimize",
    "mobilize", "model", "moderate", "modernize", "modify", "modularize", "monetize", "monitor", "motivate", "move",
    "navigate", "negotiate", "normalize", "notify", "obtain", "onboard", "open", "operate", "optimize", "orchestrate",
    "organize", "outline", "outperform", "overhaul", "own", "package", "pair", "parallelize", "participate", "partner",
    "patch", "perform", "pilot", "pinpoint", "pioneer", "port", "position", "predict", "prepare", "present",
    "preserve", "prevent", "price", "prioritize", "process", "procure", "produce", "profile", "promote", "propose",
    "protect", "prototype", "prove", "provide", "provision", "publish", "purchase", "pursue", "qualify", "quantify",
    "query", "raise", "rank", "reach", "realign", "rearchitect", "rebalance", "recommend", "reconcile", "record",
    "recover", "recruit", "redesign", "reduce", "refactor", "refine", "reform", "reinforce", "relaunch", "release",
    "relocate", "remediate", "remove", "render", "renegotiate", "reorganize", "repair", "replace", "replatform",
    "report", "represent", "research", "reshape", "resolve", "respond", "restore", "restructure", "retain", "retire",
    "retrain", "return", "reuse", "revamp", "review", "revise", "revitalize", "rework", "roll", "route", "safeguard",
    "save", "scale", "schedule", "scope", "score", "screen", "script", "secure", "segment", "select", "serve",
    "service", "shape", "share", "shift", "shorten", "showcase", "simplify", "simulate", "solve", "source", "specify",
    "sponsor", "stabilize", "standardize", "start", "steer", "store", "streamline", "strengthen", "structure",
    "study", "summarize", "supervise", "supply", "support", "survey", "sustain", "switch", "synchronize",
    "synthesize", "tackle", "target", "test", "track", "train", "transcribe", "transform", "transition", "translate",
    "triage", "triple", "troubleshoot", "tune", "uncover", "unify", "unlock", "update", "upgrade", "use", "utilize",
    "validate", "verify", "visualize", "volunteer", "widen", "wire", "work",
})
VERBS = frozenset(IRREGULAR) | SAME | DOUBLED | REGULAR
# words after an opening verb that make it a noun ('Lead time fell', 'Test suites now run in four minutes')
NOUN_AFTER = {
    "build": {"time", "times", "failure", "failures", "minutes", "cache", "pipeline", "pipelines", "server", "servers"},
    "design": {"review", "reviews", "doc", "docs", "token", "tokens", "sprint", "sprints", "team", "teams", "debt"},
    "lead": {"time", "times", "engineer", "engineers", "developer", "developers", "designer", "architect", "analyst",
             "generation", "scoring", "nurturing", "list", "lists", "role", "roles", "conversion", "conversions"},
    "load": {"time", "times", "balancer", "balancers", "balancing", "test", "tests", "testing"},
    "model": {"accuracy", "performance", "latency", "drift", "training", "output", "outputs", "quality"},
    "process": {"improvement", "improvements", "change", "changes", "map", "maps", "documentation", "owner", "owners"},
    "query": {"latency", "time", "times", "volume", "cost", "costs", "plan", "plans"},
    "release": {"cadence", "frequency", "note", "notes", "cycle", "cycles", "time", "times", "train", "trains"},
    "report": {"generation", "accuracy", "request", "requests"},
    "run": {"time", "times", "rate", "rates", "cost", "costs", "books", "book"},
    "score": {"accuracy", "drift"},
    "support": {"tickets", "ticket", "volume", "queue", "queues", "cost", "costs", "request", "requests", "staff",
                "engineer", "engineers", "agent", "agents", "teams", "team", "call", "calls", "escalation",
                "escalations"},
    "test": {"suite", "suites", "coverage", "case", "cases", "result", "results", "run", "runs", "failure", "failures",
             "time", "times", "environment", "environments", "data", "plan", "plans", "automation"},
    "track": {"record", "records"},
    "use": {"case", "cases"},
    "work": {"order", "orders", "item", "items", "streams", "stream", "flow", "flows", "load", "loads"},
}
# nouns as often as verbs: such an opening is changed only when its object follows ('Lead the move', 'Lead 5 engineers',
# 'Build CI pipelines', 'Build dashboards'), never in a noun opening ('Lead data engineer on ...', 'Model serving
# platform for ...', 'Self-service analytics for ...')
NOUN_VERBS = frozenset(NOUN_AFTER) | {"lead", "model", "process", "program", "report", "service"}
# a job title after such an opening: it is a noun ('Lead Python developer for ...')
ROLE_NOUNS = frozenset({
    "engineer", "engineers", "developer", "developers", "scientist", "scientists", "designer", "designers",
    "architect", "architects", "analyst", "analysts", "manager", "managers", "contributor", "contributors",
    "researcher", "consultant", "specialist",
})
# true only once, so never a command for the current job ('Won the 2025 company hackathon', 'Promoted twice')
ONE_TIME = frozenset({"win", "earn", "become", "award", "name", "elect", "promote", "hire", "select"})
# after an opening past participle, a passive ('Promoted to ...', 'Selected as ...', 'Recognized by ...')
_PASSIVE_NEXT = frozenset({"to", "as", "by"})
# verbs that are a duty, never a passive, before their word: the current job's own work ('Reported to the CTO', 'Served
# as tech lead'). Only these, each with its own word: a change made once stays as written ('Moved to ...', 'Migrated to
# ...'), and so do 'Reported by ...' and 'Reported as ...'
_ACTIVE_BEFORE = {"contribute": "to", "respond": "to", "report": "to", "present": "to", "serve": "as", "partner": "as"}
# a word after the opening verb group that shows it is a verb: an object or a particle comes next
_VERB_NEXT = frozenset({
    "a", "an", "the", "its", "their", "his", "her", "our", "each", "every", "all", "both", "this", "that", "these",
    "those", "several", "multiple", "new", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "dozens", "hundreds", "thousands", "up", "out", "down", "off", "over", "into", "through",
    "across", "away", "back",
})
# an object's first word after a verb ('saves the team', 'gives 38 analysts'), never a particle
_OBJECT_START = _VERB_NEXT - {"up", "out", "down", "off", "over", "into", "through", "across", "away", "back", "that",
                              "new"}
# words after which a verb form is not a subject's own verb ('for automated tests', 'to spot instances', 'that cut')
_NOT_SUBJECT = _VERB_NEXT | frozenset({
    "for", "with", "without", "to", "on", "in", "at", "by", "from", "onto", "using", "via", "of", "under", "per",
    "after", "before", "within", "between", "around", "about", "behind", "during", "toward", "towards", "against",
    "like", "than", "and", "or", "but", "nor", "so", "which", "who", "where", "when", "while", "as", "once", "until",
    "because", "if", "many", "more", "most", "some", "any", "no", "other",
})
# words between a subject and its verb ('Automated tests in CI run ...', 'Shared dashboards across 6 teams give ...')
_SUBJECT_PREP = frozenset({"in", "on", "at", "across", "from", "of"})
# a subject's verb that is not in the lists: an auxiliary or a modal, or 'now' / 'still' before the verb
_FINITE_WORDS = frozenset({"is", "are", "was", "were", "has", "have", "had", "now", "still", "can", "could", "will",
                           "would", "should", "may", "might", "must"})
# a finite verb in the opening clause: the opening word is part of its subject ('Lead time dropped from 9 to 4 days')
_FINITE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|now|still|" + "|".join(sorted(set(IRREGULAR.values()))) + r")\b"
    r"|\b[a-z]{2,}ed\s+(?:from|to|by|under|below|above|over|after|within|across|in|for|\d|[$€£])"
)
_FIRST_WORD = re.compile(r"\s*([A-Za-z][A-Za-z'-]*)")
_JOINED = re.compile(r"(\s*,\s*(?:and\s+|&\s+)?|\s+(?:and|&)\s+)([A-Za-z][A-Za-z-]*)")
_NEXT_WORD = re.compile(r"\s+([A-Za-z0-9][\w'-]*)")
_CLAUSE_END = re.compile(r"[,;:.!?]")
_SUBJECT_END = re.compile(r"[,;:](?:\s|$)|[.!?](?:\s|$)")  # the first comma, not the one in '1,200'
_TOKEN = re.compile(r"[A-Za-z0-9][\w'-]*")
# the first word of another phrase: '..., wrote 300 pytest cases and caught ...', also after '(and' or a comma with no
# space ('... in Go (and automated its tests)', '... in Go,and automated ...'); with 'by' after it: a participle;
# a run of spaces is tried from its start only, so a long run costs linear time
_PHRASE_START = re.compile(r"(?:[,;]\s*(?:(?:and|&)\s+)?|(?:(?<!\s)\s+|\()(?:and|&)\s+)(?:(?:then|also)\s+)?"
                           r"([A-Za-z][A-Za-z-]*)(\s+by\b)?")
# the last part of a hyphenated adjective ('role-based access', 'short-lived tokens'), no second verb
_MODIFIER_TAILS = frozenset({"based", "lived", "focused", "oriented", "related", "powered", "backed", "minded",
                             "grained", "centered", "centred"})
# a first part that makes the word a verb ('re-based 40 branches', 'co-founded the guild')
_VERB_PREFIXES = frozenset({"re", "co", "de", "pre", "un", "up", "over", "out", "under", "mis", "dis"})
# a particle after a verb that fits both tenses ('Set up', 'Shut down', 'Cut back'): the verbs joined after it are the
# candidate's own too ('Set up and run the on-call rotation ...')
_PARTICLES = frozenset({"up", "out", "down", "off", "back"})
# a word that starts a clause of its own: a verb after it is that clause's, never the opening's ('Set up Airflow
# sensors to detect and report late loads', 'Set up dbt tests that catch and report schema changes')
_CLAUSE_OPENERS = frozenset({"that", "which", "who", "whose", "where", "when", "while", "so", "because", "if", "until"})
MAX_JOINED = 3  # 'Design, build, test and ship' at most
MAX_PREFIX = 6  # 'Co-lead', 'Re-architect', 'Fine-tune', 'Self-host'


def past(base: str) -> str:
    """The past tense of a listed verb's base form (lowercase)."""
    if base in IRREGULAR:
        return IRREGULAR[base]
    if base in SAME:
        return base
    if base in DOUBLED:
        return base + base[-1] + "ed"
    if base.endswith("e"):
        return base + "d"
    if base.endswith("y") and len(base) > 1 and base[-2] not in "aeiou":
        return base[:-1] + "ied"
    return base + "ed"


def base_of(word: str) -> str | None:
    """The listed verb a present-tense word is ('Leads' -> 'lead', 'optimises' -> 'optimize', 'applies' -> 'apply'),
    or None for any other word (a past form, a noun, an unknown verb). A British noun is never the American verb it is
    spelled like ('programme' is not 'program', 'cheques' not 'checks')."""
    if word.lower() in EU_ONLY:
        return None
    lower = us_word(word)
    if lower in VERBS:
        return lower
    if lower.endswith("ies") and lower[:-3] + "y" in VERBS:
        return lower[:-3] + "y"
    if lower.endswith("s") and lower[:-1] in VERBS:
        return lower[:-1]
    if lower.endswith("es") and lower[:-2] in VERBS:
        return lower[:-2]
    return None


def _converted(word: str) -> str | None:
    """The word in the past tense, keeping its case and a short prefix ('Co-lead' -> 'Co-led'); None when it is not a
    listed present-tense verb or its past is the same word."""
    if any(ch.isupper() for ch in word[1:]):  # 'API', 'GraphQL': a name, never a verb
        return None
    prefix, rest = "", word
    if "-" in word:
        head, tail = word.rsplit("-", 1)
        if not head.isalpha() or len(head) > MAX_PREFIX:
            return None
        prefix, rest = head + "-", tail
    base = base_of(rest)
    if base is None:
        return None
    new = past(base)
    if new == rest.lower():
        return None
    return prefix + _with_case(new, rest if not prefix else rest.lower())


def _plural(word: str) -> bool:
    """A plural noun's shape ('tests', 'dashboards', 'APIs'); not a name ('Kubernetes', 'Redis') nor a word such as
    'process', 'status', 'analysis' or 'analytics'."""
    if re.fullmatch(r"[A-Z]{2,}s", word):
        return True
    return word.islower() and len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is", "ics"))


def _form(word: str) -> str | None:
    """Which form of a listed verb the word is: 'past' ('wrote', 'automated', and any word ending in -ed, also after a
    short first part: 're-based', and a modifier such as 'role-based', which _second_verb tells apart), 'third' ('owns')
    or 'base' ('write'). None for a name, a word with a long or non-letter first part ('add-to-cart',
    'customer-focused'), any other word, and a verb whose past is the same word ('cut', 'set'), which fits either
    tense."""
    if not word.islower():
        return None
    if "-" in word:
        head, word = word.rsplit("-", 1)
        if not head.isalpha() or len(head) > MAX_PREFIX:
            return None
    lower = us_word(word)
    if lower in PAST_TO_BASE:
        return "past"
    base = base_of(word)
    if base is not None and base != lower:
        return "third"
    if base is not None:
        return "base" if past(base) != base else None
    return "past" if re.fullmatch(r"[a-z]{3,}ed", lower) else None


def _second_verb(text: str, at: int, old: set[str]) -> bool:
    """Whether a verb in one of the old forms starts another phrase after the opening verbs ('..., wrote 300 pytest
    cases and caught ...', '... to design and implement ...'): changing the opening alone would leave the bullet in
    two tenses, so it is left whole. A past participle before 'by' is no verb of its own ('..., used by 40 teams'), nor
    is a hyphenated adjective ('... and role-based access', see _modifier)."""
    for match in _PHRASE_START.finditer(text, at):
        form = _form(match.group(1))
        if (form in old and not (form == "past" and match.group(2))
                and not _modifier(match.group(1), text, match.end(1))):
            return True
    return False


def _modifier(word: str, text: str, end: int) -> bool:
    """Whether the word (ending at `end` in the text) is a hyphenated adjective ('role-based access', 'short-lived
    tokens'): its last part in _MODIFIER_TAILS, its first part no verb prefix ('re-based' is a verb), and no object or
    particle after it ('laser-focused the team', 'piggy-backed on the stream' are verbs)."""
    head, _, tail = word.lower().rpartition("-")
    if not head or head in _VERB_PREFIXES or tail not in _MODIFIER_TAILS:
        return False
    nxt = _NEXT_WORD.match(text, end)
    after = nxt.group(1).lower() if nxt else ""
    return not (after in _VERB_NEXT or after in {"on", "onto", "it", "them"} or after[:1].isdigit())


def _object_follows(words_after: str) -> bool:
    """Whether the words after an opening that is as often a noun start its object: a name or a plural noun ('Build
    CI pipelines', 'Build dashboards'), and no job title follows within three words ('Lead Python developer for')."""
    words = _TOKEN.findall(words_after)[:3]
    if not words or any(word.lower() in ROLE_NOUNS for word in words):
        return False
    return words[0][:1].isupper() or _plural(words[0])


def _both_tenses(word: str) -> bool:
    """Whether the word is a listed verb whose past is the word itself ('Set', 'Cut', 'Put'; never 'Sets')."""
    return _converted(word) is None and base_of(word) in SAME


def _after_particle(text: str, at: int) -> int:
    """The end of a particle right after a verb that fits both tenses ('Set up', 'Shut down'), else `at`."""
    particle = _NEXT_WORD.match(text, at)
    return particle.end(1) if particle and particle.group(1).lower() in _PARTICLES else at


def _noun_with_verb(text: str, at: int) -> bool:
    """Whether the words after an opening that fits both tenses, and the words joined to it, read as a subject with
    its own present verb, so the opening is a noun ('Split and merge rules in the dedup service handle 2M records a
    day'); never when an object or a number starts next ('Set up and run the on-call rotation ...')."""
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1).lower() if nxt else ""
    return next_word not in _VERB_NEXT and not next_word[:1].isdigit() and _subject_verb(text, at)


def past_opening(text: str) -> str:
    """The bullet with its opening verb, and the verbs joined to it, in the past tense: 'Lead the move ...' -> 'Led the
    move ...', 'Design and run ...' -> 'Designed and ran ...'; after a verb that fits both tenses, and a particle, only
    the verbs joined to it: 'Set up and run ...' -> 'Set up and ran ...'. No later word is changed. Unchanged when the
    opening word is not a listed present-tense verb, when it reads as a noun or a name ('Lead time fell from 9 to 4
    days', 'Test suites now run in four minutes', 'Partner integrations replaced ...', see _own_verb; a word that is as
    often a noun needs its object after it, see NOUN_VERBS), and when another verb phrase follows in the opening's own
    form ('Design the claims API, write the OpenAPI spec and ...')."""
    first = _FIRST_WORD.match(text)
    if not first:
        return text
    same = _both_tenses(first.group(1))  # 'Set up and run ...': only the verbs joined to it change
    if not same and _converted(first.group(1)) is None:
        return text
    words = [] if same else [(first.start(1), first.end(1))]
    at = _after_particle(text, first.end(1)) if same else first.end(1)
    for _ in range(MAX_JOINED):
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper() or base_of(joined.group(2).rsplit("-", 1)[-1]) is None:
            break  # a capital is a name ('Plan and Build Co.'); an unlisted word ends the verbs
        words.append((joined.start(2), joined.end(2)))
        at = joined.end(2)
    if not words:
        return text  # 'Set up the CI pipeline ...', 'Cut cloud spend ...': right in both tenses
    if same and _noun_with_verb(text, at):
        return text  # 'Split and merge rules in the dedup service handle ...': a noun with its own verb
    bases = {base_of(text[start:end].rsplit("-", 1)[-1]) for start, end in words}
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1).lower() if nxt else ""
    opening_base = base_of(first.group(1).rsplit("-", 1)[-1])
    if next_word not in _VERB_NEXT and not next_word[:1].isdigit():
        if next_word in NOUN_AFTER.get(opening_base or "", ()):
            return text
        clause = _CLAUSE_END.search(text, at)
        words_after = text[at:clause.start() if clause else len(text)][:200]
        if _FINITE.search(words_after) or _own_verb(text, at):
            return text  # a noun or a name with its own verb: 'Partner integrations replaced weekly CSV uploads ...'
        if bases <= NOUN_VERBS and not _object_follows(words_after):
            return text  # 'Lead data engineer on ...': a noun ('Track and reduce' has a verb that is never one)
    if _second_verb(text, at, {_form(text[start:end].lower()) for start, end in words} & {"base", "third"}):
        return text
    for start, end in sorted(words, reverse=True):
        new = _converted(text[start:end])
        if new:
            text = text[:start] + new + text[end:]
    return text


# past -> base for every listed verb whose past differs from it ('built' -> 'build', 'shipped' -> 'ship')
PAST_TO_BASE = {past(base): base for base in sorted(VERBS) if past(base) != base}
# never made the opening verb: a weak one, which says nothing about what was built or changed (the bullet is rewritten)
WEAK_BASES = frozenset({"run", "use", "support", "help", "assist", "work", "utilize", "handle", "participate"})
# words that end the opening clause before its object's details: a finite verb after them is not the subject's
_CLAUSE_STOP = re.compile(r"[,;:.!?]|\s(?:for|with|to|on|in|at|by|from|into|across|through|using|via|so|that|which|"
                          r"while|and|or)\s")
_PAST_FORM = re.compile(r"\b(?:[a-z]{3,}ed|" + "|".join(sorted(set(IRREGULAR.values()) | SAME)) + r")\b")


def present_base(word: str) -> str | None:
    """The listed verb a past-tense or third-person word is ('Built' -> 'build', 'shipped' -> 'ship', 'Leads' ->
    'lead'), or None for any other word (a present base form, a noun, an unknown verb)."""
    lower = us_word(word)
    if lower in PAST_TO_BASE:
        return PAST_TO_BASE[lower]
    base = base_of(word)
    return base if base is not None and base != lower else None


def _present(word: str) -> str | None:
    """The word in the present tense ('Built' -> 'Build', 'Co-led' -> 'Co-lead', 'Designs' -> 'Design'), keeping its
    case; None when it is not a listed past or third-person verb."""
    if any(ch.isupper() for ch in word[1:]):  # 'API', 'GraphQL': a name, never a verb
        return None
    prefix, rest = "", word
    if "-" in word:
        head, tail = word.rsplit("-", 1)
        if not head.isalpha() or len(head) > MAX_PREFIX:
            return None
        prefix, rest = head + "-", tail
    base = present_base(rest)
    if base is None:
        return None
    return prefix + _with_case(base, rest if not prefix else rest.lower())


def _subject_verb(text: str, at: int) -> bool:
    """Whether the words after the opening, up to the first comma, are a subject with its own verb ('Automated Spark
    tests catch ...', 'Shared Looker dashboards replaced ...', 'Automated tests in CI run ...'): the opening is then an
    adjective. A verb form after a preposition, an article, 'and' or 'that' is not that verb ('for automated test
    suites', 'to spot instances'), nor a present one after a singular noun or a possessive ('a vector index', 'each
    partner's export jobs') unless an object follows ('triage in Zendesk saves the team 10 hours')."""
    end = _SUBJECT_END.search(text, at)
    tokens = _TOKEN.findall(text[at:end.start() if end else len(text)][:200])
    plural = False  # a plural subject so far: 'tests', 'tests in CI' (not 'tests for the', 'jobs to spot')
    for before, word, after in zip(tokens, tokens[1:], [*tokens[2:], ""]):
        if _plural(before) and "'" not in before:  # 'each partner's export jobs': a possessive is no subject
            plural = True
        elif before.lower() in _NOT_SUBJECT and before.lower() not in _SUBJECT_PREP:
            plural = False
        if (not word.islower() or before.lower() in _NOT_SUBJECT or before[:1].isdigit()
                or _PAST_FORM.fullmatch(before.lower())):  # 'a shared automated pipeline': an adjective before
            continue
        if word in _FINITE_WORDS or _PAST_FORM.fullmatch(word):
            return True
        base = base_of(word)
        if base is None or after.lower() in NOUN_AFTER.get(base, ()):
            continue
        if (base == us_word(word) and plural) or after.lower() in _OBJECT_START or after[:1].isdigit():
            return True
    return False


# after a past participle, a word that makes it part of a noun phrase, never its subject's verb ('dashboards used by 38
# analysts', 'engineers hired in 2025')
_PARTICIPLE_NEXT = frozenset({"by", "in", "on", "at", "for", "with", "from", "to", "into", "onto", "across", "via",
                              "through", "over", "under", "as", "and", "or", "within", "during", "after", "before"})
# a word that ends a subject: a clause or a phrase of its own follows ('runbooks that help on-call engineers ...',
# 'Rethink why merchants abandoned checkout')
_SUBJECT_STOP = frozenset({"that", "which", "who", "whom", "whose", "where", "when", "while", "so", "to", "and", "or",
                           "but", "for", "with", "by", "using", "via", "what", "how", "why", "whether", "if",
                           "because"})
# a time after a past form, also a participle's ('engineers hired last year', 'jobs scheduled nightly on 6 servers',
# 'services deployed years ago'); not 'replaced weekly CSV uploads', whose noun is the verb's object
_TIME_FIRST = frozenset({"last", "this", "next", "each", "every", "past"})
_TIME_NOUNS = frozenset({"year", "quarter", "month", "week", "day", "night", "morning", "sprint", "spring", "summer",
                         "fall", "autumn", "winter", "season", "release", "monday", "tuesday", "wednesday", "thursday",
                         "friday", "saturday", "sunday"})
_EVERY = frozenset({"nightly", "daily", "weekly", "monthly", "quarterly", "yearly", "hourly", "overnight"})
_SPANS = frozenset({"years", "months", "weeks", "days"})


def _time_next(after: list[str]) -> bool:
    """Whether the words after a past form (lowercase) start a time, so it is a participle about the noun before it
    ('engineers hired last year', 'tests introduced this quarter', 'services deployed years ago', 'engineers hired 2
    years ago'); both _own_verb and still_present read it."""
    first, second, third = (after + ["", "", ""])[:3]
    return ((first in _TIME_FIRST and second in _TIME_NOUNS) or (first in _SPANS and second == "ago")
            or (first[:1].isdigit() and "ago" in (second, third)))


def _own_verb(text: str, at: int) -> bool:
    """Whether the words after an opening that past_opening would change are a subject with its own past verb, so the
    opening is a noun or a name, never the candidate's verb: 'Partner integrations replaced weekly CSV uploads ...',
    'Go microservices replaced the PHP monolith ...', 'Market research across 3 regions shaped ...'. The word before
    that verb ends the subject: a plural noun, or a name or a noun right after the opening when the verb's object
    starts next ('Market research shaped the 2026 pricing', 'Pilot clinics in Texas adopted the triage agent'). A past
    form after any other word describes the opening's object ('Automate retries of failed syncs', 'Build Grafana
    dashboards tracking failed payments', 'Design value based pricing tiers', 'Deploy Kubernetes based services'); so
    does a participle before a preposition, a time ('every', 'each', 'last year', 'years ago', see _time_next) or
    nothing ('Build dashboards used daily by 38 analysts', 'Automate reports delivered every Monday', 'Mentor junior
    engineers hired last year ...', 'Keep runbooks updated, ...'), and a verb whose own subject follows the opening's
    object, as a clause on it ('Ship features customers requested most', 'Fix bugs QA reported each sprint', 'Fix bugs
    our users reported')."""
    end = _SUBJECT_END.search(text, at)
    tokens = _TOKEN.findall(text[at:end.start() if end else len(text)][:200])
    for index, word in enumerate(tokens[:7]):
        lower = word.lower()
        if lower in _SUBJECT_STOP:
            return False
        if index and lower in _OBJECT_START and tokens[index - 1].lower() not in _NOT_SUBJECT:
            return False  # a new noun phrase right after a noun: a clause on the object ('bugs our users reported')
        if not index or not word.islower() or not (lower in _FINITE_WORDS or _PAST_FORM.fullmatch(lower)):
            continue
        before = tokens[index - 1]
        after = [token.lower() for token in tokens[index + 1:index + 4]] + ["", ""]
        if not after[0] or after[0] in _PARTICIPLE_NEXT or after[0] in {"every", "each"} or _time_next(after) or (
                (after[0].endswith("ly") or after[0] in {"most", "often", "first"})
                and (not after[1] or after[1] in _PARTICIPLE_NEXT)):
            continue  # a participle: 'dashboards used by ...', 'engineers hired last year', 'runbooks updated, ...'
        if index > 1 and _plural(tokens[index - 2]):
            return False  # the opening's object, then a clause on it: 'features customers requested most'
        if _plural(before) and "'" not in before:
            return True  # 'Partner integrations replaced ...', 'Merge queues cut wait time ...'
        if (before[:1].isupper() or index == 1) and (after[0] in _OBJECT_START or after[0][:1].isdigit()):
            return True  # 'Market research shaped the 2026 pricing', never 'Kubernetes based services'
    return False


def present_opening(text: str) -> str:
    """The bullet with its opening verb, and the verbs joined to it, in the present tense, as a run made before prompt
    v46 wrote its current job (other_tense reads that rule for such a run's checks): 'Added RAG over ...' -> 'Add RAG
    over ...', 'Designed and shipped the ...' -> 'Design and ship the ...', 'Leads the ...' -> 'Lead the ...'. No
    later word is changed. Unchanged when the opening is not a listed past or
    third-person verb; when the words after it, up to the first comma, read as a sentence of their own ('Shared Looker
    dashboards replaced weekly exports', 'Automated Spark tests catch ...': the opening is an adjective, never one of
    _VERB_ONLY_PASTS); when another verb phrase follows in the opening's own form: a past one after a past opening
    ('..., wrote 300 pytest cases and caught ...'), a third-person one after a third-person opening ('Leads ..., owns
    ... and ships ...'); when it is true only in the past ('Promoted to ...', 'Selected as ...', 'Won the 2025
    hackathon', see ONE_TIME; a duty is not: 'Reported to ...', 'Served as ...', see _ACTIVE_BEFORE); and when a verb
    would become a weak one ('Ran ...', 'Used ...': rewritten instead, see WEAK_BASES). A third-person opening is put
    in the base form even when a past verb follows ('Leads the data team and automated ...' -> 'Lead the data team and
    automated ...'): that verb was in the other tense already."""
    first = _FIRST_WORD.match(text)
    if not first or _present(first.group(1)) is None:
        return text
    words = [(first.start(1), first.end(1))]
    at = first.end(1)
    for _ in range(MAX_JOINED):
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper():
            break  # a capital is a name ('Plan and Build Co.')
        word = joined.group(2).rsplit("-", 1)[-1]
        if present_base(word) is None and base_of(word) is None:
            break  # an unlisted word ends the verbs
        words.append((joined.start(2), joined.end(2)))
        at = joined.end(2)
    bases = [present_base(text[start:end].rsplit("-", 1)[-1]) or base_of(text[start:end].rsplit("-", 1)[-1])
             for start, end in words]
    if any(base in WEAK_BASES or base in ONE_TIME for base in bases):
        return text
    forms = {_form(text[start:end].lower()) for start, end in words}
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1) if nxt else ""
    if (next_word.lower() in _PASSIVE_NEXT and _form(text[words[-1][0]:words[-1][1]].lower()) == "past"
            and _ACTIVE_BEFORE.get(bases[-1]) != next_word.lower()):
        return text  # 'Promoted to ...', 'Selected as ...': a passive, never a command ('Reported to ...' is a duty)
    if next_word.lower() not in _VERB_NEXT and not next_word[:1].isdigit():  # a name next too ('Automated Spark tests')
        if next_word.lower() in NOUN_AFTER.get(bases[0] or "", ()):
            return text
        stop = _CLAUSE_STOP.search(text, at)
        clause = text[at:stop.start() if stop else len(text)][:200]
        if (_FINITE.search(clause) or _PAST_FORM.search(clause.replace("-", " _"))
                or (first.group(1).lower() not in _VERB_ONLY_PASTS and _subject_verb(text, at))):
            return text  # 'Shared dashboards replaced ...': the opening describes the subject of another verb
    if _second_verb(text, at, forms & {"past", "third"}):
        return text
    for start, end in sorted(words, reverse=True):
        new = _present(text[start:end])
        if new:
            text = text[:start] + new + text[end:]
    return text


def other_tense(text: str, current: bool) -> bool:
    """Whether the bullet still opens with a listed verb in the other tense because the app could not change it
    safely: past_opening left a present one whole ('Lead a team of 4 engineers to design and implement ...', 'Track
    cloud costs in Datadog and flag waste weekly'), at any job since prompt v46; or, in the current job of a run made
    before it (`current`: written in the present tense), present_opening left a past opening whole ('Rebuilt the sync
    service in Go and added retries ...'). The rewrite pass is asked to put it right and the admin is told
    (validate.tense_slips). Never a bullet those put right, nor one left whole on purpose: an adjective opening with
    its own subject's verb ('Automated Spark tests catch ...', 'Shared Looker dashboards replaced ...'), a passive or
    one-time opening ('Promoted to ...', 'Selected as ...', 'Won the 2025 hackathon'), a noun or a name opening ('Lead
    data engineer on ...', 'Process improvement initiatives ...', 'Partner integrations replaced ...'), a verb that fits
    both tenses ('Cut', 'Set'; see still_present for a run made since prompt v46) or a weak one (WEAK_BASES: such a
    bullet is rewritten anyway)."""
    if current:
        return present_opening(text) == text and _left_in_the_past(text)
    return past_opening(text) == text and _left_in_the_present(text)


def _own_clause_end(text: str, at: int) -> int:
    """Where the opening's own clause ends: before 'to' and a verb ('to detect and report ...') or a word that starts a
    clause of its own (_CLAUSE_OPENERS: 'that catch and report ...', 'so 6 teams ship ...'); else at the text's end."""
    tokens = _TOKEN.finditer(text, at)  # one word ahead at a time, so a long bullet costs no extra memory
    token = next(tokens, None)
    while token is not None:
        after = next(tokens, None)
        word = token.group(0).lower()
        if word in _CLAUSE_OPENERS or (word == "to" and after is not None and after.group(0).islower()
                                     and after.group(0) not in _NOT_SUBJECT):
            return token.start()
        token = after
    return len(text)


def present_after_same(text: str) -> bool:
    """Whether a bullet that opens with a verb that fits both tenses ('Set up', 'Cut', 'Shut down') goes on with a
    verb phrase of its own in the present tense, which past_opening never changes: 'Set up Grafana dashboards and add
    PagerDuty alerts ...', 'Cut cloud spend by 23% and keep p95 latency under 312ms', 'Set up and maintain the
    cluster, add 3 alerts ...'. validate.tense_slips names it in a run made since prompt v46, for the rewrite pass
    and the admin. Only a sure verb counts: an object, a number or a name after it ('add the', 'migrate 38', 'add
    PagerDuty'; for a word that is as often a noun, see NOUN_VERBS, an object or a number), in the opening's own clause
    (_own_clause_end: never 'Set up Airflow sensors to detect and report late loads' or 'Set up dbt tests that catch
    and report ...'). Never a noun opening ('Read and write latency fell ...'), nor a noun after 'and' ('Set up the
    build and deploy pipeline', 'Set up Terraform modules and deploy scripts')."""
    first = _FIRST_WORD.match(text)
    if not first or not _both_tenses(first.group(1)):
        return False
    at = _after_particle(text, first.end(1))
    for _ in range(MAX_JOINED):  # the verbs joined to it, as past_opening reads them
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper() or base_of(joined.group(2).rsplit("-", 1)[-1]) is None:
            break
        at = joined.end(2)
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1).lower() if nxt else ""
    if next_word not in _VERB_NEXT and not next_word[:1].isdigit():
        clause = _CLAUSE_END.search(text, at)
        if _subject_verb(text, at) or _FINITE.search(text[at:clause.start() if clause else len(text)][:200]):
            return False  # a noun with its own verb: 'Read and write latency fell ...'
    for match in _PHRASE_START.finditer(text, at, _own_clause_end(text, at)):
        if _form(match.group(1)) != "base":
            continue
        after = _NEXT_WORD.match(text, match.end(1))
        after = after.group(1) if after else ""
        if (after.lower() in _OBJECT_START or any(ch.isdigit() for ch in after)
                or (after[:1].isupper() and base_of(match.group(1)) not in NOUN_VERBS)):
            return True  # '..., add the alerts', '... and migrate 38 services', '... and add PagerDuty alerts'
    return False


def _left_in_the_past(text: str) -> bool:
    """other_tense in the current job of a run made before prompt v46: present_opening's own steps, for why it left
    the bullet whole. Unsure: another verb phrase in the past follows ('..., wrote 300 pytest cases and caught ...'),
    or an opening that is always the verb (_VERB_ONLY_PASTS: 'Built automated release checks ...', 'Built pipelines in
    Airflow ...') is followed by what could be a subject with its verb or a noun. On purpose: anything else."""
    first = _FIRST_WORD.match(text)
    if not first or _present(first.group(1)) is None:
        return False  # no listed past or third-person verb ('Cut' and 'Set' fit both tenses)
    if us_word(first.group(1).rsplit("-", 1)[-1]) not in PAST_TO_BASE:
        return False  # 'Leads ...': the present tense already
    words, at = [(first.start(1), first.end(1))], first.end(1)
    for _ in range(MAX_JOINED):  # the verbs joined to it, as present_opening reads them
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper():
            break
        word = joined.group(2).rsplit("-", 1)[-1]
        if present_base(word) is None and base_of(word) is None:
            break
        words.append((joined.start(2), joined.end(2)))
        at = joined.end(2)
    bases = [present_base(text[start:end].rsplit("-", 1)[-1]) or base_of(text[start:end].rsplit("-", 1)[-1])
             for start, end in words]
    if any(base in WEAK_BASES or base in ONE_TIME for base in bases):
        return False  # weak: rewritten anyway; true only once: never a command
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1) if nxt else ""
    if (next_word.lower() in _PASSIVE_NEXT and _form(text[words[-1][0]:words[-1][1]].lower()) == "past"
            and _ACTIVE_BEFORE.get(bases[-1]) != next_word.lower()):
        return False  # a passive, or a change made once: 'Promoted to ...', 'Migrated to ...'
    verb = first.group(1).lower() in _VERB_ONLY_PASTS
    if next_word.lower() not in _VERB_NEXT and not next_word[:1].isdigit():
        stop = _CLAUSE_STOP.search(text, at)
        clause = text[at:stop.start() if stop else len(text)][:200]
        if (next_word.lower() in NOUN_AFTER.get(bases[0] or "", ()) or _FINITE.search(clause)
                or _PAST_FORM.search(clause.replace("-", " _")) or (not verb and _subject_verb(text, at))):
            return verb  # an adjective or a noun opening ('Shared dashboards replaced ...'), unless always a verb
    return _second_verb(text, at, {_form(text[start:end].lower()) for start, end in words} & {"past", "third"})


def _left_in_the_present(text: str) -> bool:
    """other_tense in any job since prompt v46 (before it, in an older job): past_opening's own steps, for why it left
    the bullet whole. Unsure: another verb phrase in the present follows ('Design the claims API, write the OpenAPI
    spec and ...', 'Lead a team of 4 engineers to design and implement ...'), also after a word that is as often a
    noun when it shows no object ('Track cloud costs in Datadog and flag waste weekly'). On purpose: anything else, and
    such a word with no other verb after it ('Self-service analytics for 40 clinics', 'Track cloud costs across 40
    accounts': a noun or a verb, it cannot tell) or before a job title ('Lead data engineer on ...')."""
    first = _FIRST_WORD.match(text)
    if not first or _converted(first.group(1)) is None:
        return False  # no listed present-tense verb ('Cut' and 'Set' fit both tenses)
    words, at = [(first.start(1), first.end(1))], first.end(1)
    for _ in range(MAX_JOINED):  # the verbs joined to it, as past_opening reads them
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper() or base_of(joined.group(2).rsplit("-", 1)[-1]) is None:
            break
        words.append((joined.start(2), joined.end(2)))
        at = joined.end(2)
    bases = {base_of(text[start:end].rsplit("-", 1)[-1]) for start, end in words}
    if bases & WEAK_BASES:
        return False  # 'Run ...', 'Use ...': rewritten anyway
    later = _second_verb(text, at, {_form(text[start:end].lower()) for start, end in words} & {"base", "third"})
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1).lower() if nxt else ""
    if next_word not in _VERB_NEXT and not next_word[:1].isdigit():
        if next_word in NOUN_AFTER.get(base_of(first.group(1).rsplit("-", 1)[-1]) or "", ()):
            return False  # a noun: 'Lead time fell ...', 'Process improvement initiatives ...'
        clause = _CLAUSE_END.search(text, at)
        words_after = text[at:clause.start() if clause else len(text)][:200]
        if _FINITE.search(words_after) or _own_verb(text, at):
            return False  # a noun with its own verb: 'Lead time dropped from ...', 'Partner integrations replaced ...'
        if bases <= NOUN_VERBS and not _object_follows(words_after):
            return later and not any(word.lower() in ROLE_NOUNS for word in _TOKEN.findall(words_after)[:3])
    return later


# _FINITE with whole words after the -ed word: 'automated tooling', 'fixed token budgets' and 'opened overnight' hold
# no 'to', 'in' or 'over'
_FINITE_WORD = re.compile(
    r"\b(?:is|are|was|were|has|have|had|now|still|" + "|".join(sorted(set(IRREGULAR.values()))) + r")\b"
    r"|\b[a-z]{2,}ed\s+(?:(?:from|to|into|onto|by|under|below|above|over|after|within|across|in|for)\b|\d|[$€£])"
)
# an irregular past that is also the participle: after the opening's object it starts a phrase about it ('dashboards
# built by 6 teams')
_ALSO_PARTICIPLE = frozenset({"built", "rebuilt", "brought", "bought", "caught", "dealt", "found", "held", "kept",
                              "laid", "led", "lent", "made", "remade", "met", "paid", "sought", "sold", "sent", "spent",
                              "sped", "spun", "stood", "taught", "told", "thought", "rethought", "understood", "upheld",
                              "won"})
# after a past form, a word that makes it a participle about the noun before it, never that noun's own verb
# ('dashboards used by 38 analysts', 'features customers requested most', 'services nobody used'): _PARTICIPLE_NEXT
# and these, as still_present reads them
_PARTICIPLE_NEXT_WIDE = _PARTICIPLE_NEXT | frozenset({"since", "most", "first", "often", "again", "ago"})
# a word that starts a clause or a second phrase: a verb after it is never the opening's subject's own
_CLAUSE_WORDS = frozenset({"that", "which", "who", "whom", "whose", "where", "when", "while", "so", "to", "and", "or",
                           "but", "because", "if", "until", "unless"})
# a job title after a word that is as often a noun, as one person ('Lead data engineer on ...', 'Lead SRE for the
# payments platform'): ROLE_NOUNS' singulars and these. 'Lead SREs through the move' and 'Build tools analysts asked
# for' are the verb
_TITLE_WORDS = frozenset({word for word in ROLE_NOUNS if not word.endswith("s")}) | frozenset({
    "sre", "dba", "pm", "tpm", "sdet", "nurse", "recruiter", "coordinator"})
# the weak verbs rules.weak_openers names ('Run ...', 'Use ...'): the rewrite pass replaces them anyway. 'Work with ...'
# is not one of them, so it is named when left in the present
_WEAK_ASKED = frozenset({"run", "use", "support", "help", "handle"})


def _subject_finite(words_after: str) -> bool:
    """Whether the words after the opening hold a subject's own verb by _FINITE's signs, read as whole words ('Lead
    time dropped from 9 to 4 days', 'Review time halved after ...'), never a participle right after the opening's
    plural object ('Build dashboards used by 38 analysts', 'Consolidate dashboards built by 6 teams'), nor a verb of
    a clause about it, after its own plural subject ('Automate tests developers ran by hand')."""
    for match in _FINITE_WORD.finditer(words_after):
        word, before = match.group(0).split()[0], _TOKEN.findall(words_after[:match.start()])
        if 0 < len(before) <= 3 and _plural(before[-1]) and (word.endswith("ed") or word in _ALSO_PARTICIPLE):
            continue  # a participle: 'dashboards built by 6 teams'
        if 2 <= len(before) <= 4 and _plural(before[-1]) and _plural(before[-2]):
            continue  # the object, then a clause about it: 'tests developers ran by hand'
        return True
    return False


def _participle(after: list[str]) -> bool:
    """Whether the words after a past form make it a participle ('... used by', '... hired last year', '... deployed
    years ago', '... scheduled nightly on ...', '... nobody used' at the end of its clause)."""
    first, second = (after + ["", ""])[:2]
    return (not first or first in _PARTICIPLE_NEXT_WIDE or (first.endswith("ly") and first not in _EVERY)
            or _time_next(after) or (first in _EVERY and (not second or second in _PARTICIPLE_NEXT_WIDE)))


def _own_past_verb(words_after: str) -> bool:
    """Whether the words after an opening are a subject with its own verb in the past, so the opening is a noun or a
    name: 'Go microservices replaced the PHP monolith ...', 'Partner integrations replaced weekly CSV uploads ...',
    'Market research across 3 regions shaped the 2026 pricing ...'. Never a participle about the opening's object
    (_participle: 'Fix flaky tests introduced last quarter in ...'), an adjective after an article or an adverb ('in a
    shared cluster', 'fully automated checks'), nor a verb after a word that starts another phrase ('Build pipelines
    that cut ...', '... and cut ...')."""
    tokens = [token.lower() for token in _TOKEN.findall(words_after)[:8]]
    for index, word in enumerate(tokens):
        if word in _CLAUSE_WORDS:
            return False
        before = tokens[index - 1] if index else ""
        if (not index or not _PAST_FORM.fullmatch(word) or before in _NOT_SUBJECT or before.endswith("ly")
                or before[:1].isdigit()):
            continue
        if not _participle(tokens[index + 1:index + 4]):
            return True
    return False


def _title(words_after: str) -> bool:
    """Whether a job title for one person comes within the first three words, with no plural or small word before it
    ('Lead data engineer on ...', 'Lead AI Developer with ...', 'Lead SRE for ...'; not 'Lead SREs through ...' nor
    'Build tools analysts asked for ...')."""
    for word in _TOKEN.findall(words_after)[:3]:
        if word.lower() in _TITLE_WORDS:
            return True
        if _plural(word) or word.lower() in _NOT_SUBJECT:
            return False
    return False


def still_present(text: str) -> bool:
    """Whether a bullet of a run made since prompt v46 (every job in the past tense) still opens with a listed verb in
    the present tense where other_tense names nothing, so validate.tense_slips names it for the rewrite pass and the
    admin: tense_bullets kept it for a posting term, or it was typed so in an edit ('Design the merchant onboarding API
    ...'); past_opening could not tell the verb from a noun ('Build data pipelines in Airflow ...', 'Lead incident
    response for ...', 'Consolidate dashboards built by 6 teams ...'); or a verb that fits both tenses has a present
    one after it: joined to it, which past_opening would change, so it was typed so or kept for a posting term ('Set
    up and maintain the cluster ...'), or a verb phrase of its own ('Set up Grafana dashboards and add PagerDuty
    alerts ...', see present_after_same). Never a noun opening ('Lead time fell ...', 'Lead data
    engineer on ...', 'Lead SRE for ...', 'Self-service analytics for ...', 'Go microservices replaced the PHP monolith
    ...'), a weak verb rules.weak_openers names ('Run ...': rewritten anyway), nor a plural noun ('Reports for 40
    clinics', 'Models trained on ...'). Only these checks read it: what tense_bullets changes, and a saved run's notes,
    stay as they were."""
    first = _FIRST_WORD.match(text)
    if not first:
        return False
    head, _, word = first.group(1).lower().rpartition("-")
    base = base_of(word)
    if base in SAME and us_word(word) == base:  # 'Set up and maintain ...', 'Set up dashboards and add the alerts ...'
        return past_opening(text) != text or present_after_same(text)
    if _converted(first.group(1)) is None or base in _WEAK_ASKED:
        return False  # no listed present-tense verb; 'Run ...', 'Use ...': rewritten anyway
    if head and head not in _VERB_PREFIXES and base in NOUN_VERBS:
        return False  # 'Self-service analytics for 40 clinics': a noun
    at = first.end(1)
    for _ in range(MAX_JOINED):  # the verbs joined to it, as past_opening reads them
        joined = _JOINED.match(text, at)
        if not joined or joined.group(2)[:1].isupper() or base_of(joined.group(2).rsplit("-", 1)[-1]) is None:
            break
        at = joined.end(2)
    nxt = _NEXT_WORD.match(text, at)
    next_word = nxt.group(1).lower() if nxt else ""
    if next_word in _VERB_NEXT or next_word[:1].isdigit():
        return True  # its object follows: the verb ('Lead the claims API move ...', 'Build 3 agents ...')
    if not next_word or (us_word(word) != base and base in NOUN_VERBS
                         and (next_word in _NOT_SUBJECT or _PAST_FORM.fullmatch(next_word))):
        return False  # 'Lead, AI Developer Tools'; 'Reports for 40 clinics', 'Models trained on ...': a plural noun
    clause = _CLAUSE_END.search(text, at)
    words_after = text[at:clause.start() if clause else len(text)][:200]
    if next_word in NOUN_AFTER.get(base or "", ()) or (base in NOUN_VERBS and _title(words_after)):
        return False  # 'Lead time fell ...', 'Lead data engineer on ...', 'Lead SRE for ...'
    return not (_subject_finite(words_after) or _own_past_verb(words_after))
