#!/usr/bin/env python
"""Check the walk-through pages of methods/.

    python tools/check_book.py            all pages, plus the rules over the whole book
    python tools/check_book.py 5_ 6_      only the pages whose file name starts with one of the prefixes

Per page: the layout lines are present, the steps are numbered 1, 2, 3 ..., every relative link and image resolves, and no
word of the list below appears. Whole book: every script of pipeline/ and code/ is linked from a page, and every image of
methods/img/ is shown exactly once.
"""
import re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BOOK = REPO / "methods"
BANNED = [r"rerun", r"not_rerun", r"verif", r"byte-identical", r"max(imum)? abs", r"\bshipped\b", r"corrected_panels", r"reference_panels",
          r"\bcorrected (on|after|table|panel|value)", r"published value", r"superseded", r"KNOWN_ISSUES", r"\binternal/", r"check_all", r"check_pipeline",
          r"STEPS\.tsv", r"EVAL\.md", r"figures/Figure", r"pipeline/\w+/README", r"PANELS_NOT", r"as for the paper", r"earlier run", r"20\d\d-\d\d-\d\d",
          r"—", r"\b(can|don|doesn|isn|won|didn|aren|wasn)'t\b"]
CODE = {".py", ".sh", ".R"}


def main():
    pref = [a for a in sys.argv[1:] if not a.startswith("-")]
    pages = sorted(p for p in BOOK.glob("*.md") if p.name != "README.md" and not p.name.startswith("_"))
    problems, linked, shown = [], set(), {}
    for p in pages:
        text = p.read_text()
        mine = not pref or any(p.name.startswith(x) for x in pref)
        bad = lambda m: problems.append(f"{p.name}: {m}") if mine else None
        if not re.search(r"^# \S", text, re.M):
            bad("no title line")
        for k in ("**Results section:**", "**Paragraph of the main text:**", "**Figures:**"):
            if k not in text and "_00_" not in p.name:
                bad(f"layout line missing: {k}")
        nums = [int(x) for x in re.findall(r"^## Step (\d+)\.", text, re.M)]
        if nums != list(range(1, len(nums) + 1)):
            bad(f"steps are not numbered 1..n: {nums}")
        if not nums and "_00_" not in p.name:
            bad("no step")
        if re.search(r"^#{2,4} Steps? [A-Z]?\d", text, re.M) and re.search(r"^### Step", text, re.M):
            bad("draft-style step headings (### Step ...)")
        for alt, target in re.findall(r"(!?)\[[^\]]*\]\(([^)\s]+)\)", text):
            if re.match(r"^(https?:|#|mailto:)", target):
                continue
            f = (p.parent / target.split("#")[0]).resolve()
            if not f.exists():
                bad(f"broken link {target}")
                continue
            rel = f.relative_to(REPO).as_posix() if REPO in f.parents else None
            if alt and rel:
                shown.setdefault(rel, []).append(p.name)
            elif rel and f.suffix in CODE:
                linked.add(rel)
        body = re.sub(r"verify_\w+\.py", "", text)       # script names that contain a banned stem are allowed
        for pat in BANNED:
            m = re.search(pat, body, re.I if pat not in ("—",) else 0)
            if m:
                line = body[:m.start()].count("\n") + 1
                bad(f"banned text '{m.group(0)}' (line {line})")
    if not pref:
        for d in ("pipeline", "code"):
            for f in sorted((REPO / d).rglob("*")):
                rel = f.relative_to(REPO).as_posix()
                if f.is_file() and f.suffix in CODE and "__pycache__" not in rel and rel not in linked:
                    problems.append(f"script linked from no page: {rel}")
        for f in sorted((BOOK / "img").rglob("*.png")):
            rel = f.relative_to(REPO).as_posix()
            n = len(shown.get(rel, []))
            if n != 1:
                problems.append(f"image shown {n} times: {rel} {shown.get(rel, '')}")
    else:
        for rel, where in shown.items():
            if len(where) > 1:
                problems.append(f"image shown {len(where)} times: {rel} {where}")
    for x in problems:
        print("PROBLEM:", x)
    print(f"{len(pages)} pages, {len(linked)} scripts linked, {len(shown)} images shown, problems: {len(problems)}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
