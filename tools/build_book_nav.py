#!/usr/bin/env python
"""Write the navigation lines of the pages in methods/ and the contents page methods/README.md.

    python tools/build_book_nav.py

Every page has two lines `<!-- nav -->`. The line after each of them is the navigation (contents, previous page, next
page) and is written again by every run. The contents page lists the pages by Results section, with the panels that are drawn on the page
and the number of steps of each page. The order of the pages is the order of their file names.
"""
import re
from pathlib import Path

BOOK = Path(__file__).resolve().parents[1] / "methods"
MARK = "<!-- nav -->"
ORDER = ["2_", "3_", "4a_", "4b_", "5_", "6_"]


def field(text, key):
    m = re.search(rf"^\*\*{re.escape(key)}:\*\*\s*(.+?)\s*$", text, re.M)
    return m.group(1).strip() if m else ""


def main():
    pages = [p for p in BOOK.glob("*.md") if p.name != "README.md" and not p.name.startswith("_")]
    pages.sort(key=lambda p: (ORDER.index(re.match(r"^\d+[ab]?_", p.name).group(0)), p.name))
    info = []
    for p in pages:
        t = p.read_text()
        info.append(dict(p=p, title=re.search(r"^# (.+)$", t, re.M).group(1).strip(), section=field(t, "Results section"),
                         figures=", ".join(re.sub(r"^Figures? ", "", x) for x in re.findall(r"!\[([^\]]+)\]\(", t)), steps=len(re.findall(r"^## Step \d+\.", t, re.M)),
                         prefix=re.match(r"^\d+[ab]?_", p.name).group(0)))
    for d in info:                                   # a data page takes the section title of the pages after it
        if not d["section"]:
            d["section"] = next(x["section"] for x in info if x["prefix"] == d["prefix"] and x["section"])
    for i, d in enumerate(info):
        nav = ["[Contents](README.md)"]
        if i:
            nav.append(f"Previous: [{info[i-1]['title']}]({info[i-1]['p'].name})")
        if i + 1 < len(info):
            nav.append(f"Next: [{info[i+1]['title']}]({info[i+1]['p'].name})")
        nav = " | ".join(nav)
        text = re.sub(r"^(\*\*(Results section|Paragraph of the main text):\*\*.*?)[ \t]*$", r"\1  ", d["p"].read_text(), flags=re.M)
        lines, out, skip = text.split("\n"), [], False
        for k, ln in enumerate(lines):
            if skip:
                skip = False
                continue
            out.append(ln)
            if ln.strip() == MARK:
                out.append(nav)
                skip = k + 1 < len(lines) and lines[k + 1].startswith("[Contents](README.md)")
        assert out.count(MARK) == 2, f"{d['p'].name}: {out.count(MARK)} nav markers"
        d["p"].write_text("\n".join(out))
    head = (BOOK.parent / "tools" / "book_contents_head.md").read_text().rstrip() + "\n"
    body, last = [], None
    for d in info:
        if d["section"] != last:
            last = d["section"]
            body += ["", f"## {last}", "", "| page | panels drawn on the page | steps |", "|---|---|---|"]
        fig = re.sub(r"\s+", " ", d["figures"]) or "-"
        body.append(f"| [{d['title']}]({d['p'].name}) | {fig} | {d['steps'] or '-'} |")
    (BOOK / "README.md").write_text(head + "\n".join(body) + "\n")
    print(f"{len(info)} pages, {sum(d['steps'] for d in info)} steps")


if __name__ == "__main__":
    main()
