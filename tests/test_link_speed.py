"""A long or crafted certification line, and a crafted PDF page, are read at once: reading a link never looks at more
than a few link-like fields of a line, nor at more than a short stretch before a link for its label (take_link), and
a PDF's link word looks only at the letters next to it (resume_parser.linked_page). Invented data only."""
from __future__ import annotations

import time

from app.parsing.heuristic import _joined_links, read_certification_list, take_link
from app.parsing.resume_parser import linked_page

BADGE = "https://www.credly.com/badges/00000000-0000-4000-8000-000000000001"
SECONDS = 2.0  # each case took 4 to 25 seconds before; it now takes a few hundredths


def _timed(read, *args):
    start = time.perf_counter()
    result = read(*args)
    return time.perf_counter() - start, result


def test_a_long_gap_before_a_link_is_read_at_once():
    """No label before the link: its search once went through the whole gap from each of its spaces."""
    line = "Certified ScrumMaster (CSM)" + " " * 19_000 + BADGE
    took, (link, rest) = _timed(take_link, line)
    assert (link, rest.strip()) == (BADGE, "Certified ScrumMaster (CSM)")
    assert took < SECONDS


def test_a_label_before_a_link_is_still_found_after_a_long_gap():
    line = "Certified ScrumMaster (CSM) | Scrum Alliance | 2024" + " " * 19_000 + "Verify:   " + BADGE
    took, (link, rest) = _timed(take_link, line)
    assert link == BADGE
    assert "Verify" not in rest and rest.startswith("Certified ScrumMaster (CSM) | Scrum Alliance | 2024")
    assert took < SECONDS


def test_a_line_of_many_web_like_words_is_read_at_once():
    """Each 'socket.io/redis' starts like a link but is a word of a name: every one of them was once looked at."""
    text = " ".join(["socket.io/redis"] * 1_240) + " Fundamentals"  # as long as the box holds (20,000 characters)
    took, (link, _rest) = _timed(take_link, text)
    assert link == "" and took < SECONDS
    refused: list[str] = []
    took, _read = _timed(read_certification_list, text, refused)
    assert refused == [] and took < SECONDS


def test_a_link_cut_over_many_lines_is_joined_only_as_long_as_a_link_can_be():
    """Each line once joined a link that kept growing, read again for each next line: 19,000 characters in 3
    seconds, for a link no one can save (300 characters at most)."""
    lines = ["Name | Contoso | 2024 | https://www.credly.com/badges/"] + ["abcdefgh1/"] * 1_900
    took, joined = _timed(_joined_links, lines)
    assert len(take_link(joined[0])[0]) <= 300 and took < SECONDS
    took, _read = _timed(read_certification_list, "\n".join(lines), [])
    assert took < SECONDS


def test_a_link_cut_once_is_still_joined():
    lines = ["Certified ScrumMaster (CSM) | Scrum Alliance | 2024 | https://www.credly.com/badges/",
             "00000000-0000-4000-8000-000000000001"]
    assert _joined_links(lines) == ["".join(lines)]
    assert [cert.url for cert in read_certification_list("\n".join(lines))] == [BADGE]


def test_the_link_after_a_few_web_like_words_is_still_found():
    line = "Socket.io/Redis and Node.js/Express Fundamentals | Contoso Academy | 2023 | " + BADGE
    assert take_link(line)[0] == BADGE
    assert read_certification_list(line)[0].url == BADGE


class _Page:
    """What linked_page reads of a pdfplumber page: its letters, its links and filter()."""

    def __init__(self, chars: list[dict], hyperlinks: list[dict]) -> None:
        self.chars, self.hyperlinks = chars, hyperlinks

    def filter(self, keep) -> _Page:
        return _Page([char for char in self.chars if keep(char)], self.hyperlinks)


def _letter(text: str, x0: float) -> dict:
    return {"text": text, "x0": x0, "x1": x0 + 5.0, "top": 100.0, "bottom": 110.0, "size": 10.0}


def test_a_dense_page_with_many_link_words_is_read_at_once():
    """200 'LinkedIn' words, each a link, on a line that also holds 80,000 letters drawn over one another (a crafted
    file): each word once read every letter of its line, and sorted them, to see what is beside it."""
    chars = [_letter("x", 10_000 + (index % 4_000) * 0.01) for index in range(80_000)]
    links = []
    for index in range(200):
        x = 20.0 + index * 45.0
        chars += [_letter(letter, x + offset * 5.0) for offset, letter in enumerate("LinkedIn")]
        links.append({"uri": f"https://www.linkedin.com/in/taylorquinn{index}", "x0": x, "x1": x + 40.0,
                      "top": 100.0, "bottom": 110.0})
    took, page = _timed(linked_page, _Page(chars, links))
    addresses = [char["text"] for char in page.chars if char["text"].startswith("https://")]
    assert addresses == [f"https://www.linkedin.com/in/taylorquinn{index}" for index in range(200)]
    assert took < SECONDS * 1.5
