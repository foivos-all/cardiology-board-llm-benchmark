"""Parse the ACCSAP and CATHSAP question banks, with their figures.

Reads the module PDFs and answer workbooks from data/ACCSAP and data/CATHSAP,
joins each question to its key on module and question number, and writes:

- mcq.json / mcq.csv: one record per question, usable or not, with the reason
  when it is excluded;
- data/images/: one PNG per figure, named <id>_fig<n>.png for figures in the
  question and <id>_opt<letter>.png for answer options that are images.

Figures are assigned to a question by position: an image belongs to the
question whose "Question #" marker is the last one above it in the document,
so two questions sharing a page cannot swap figures. An image is an answer
option when a bare option label ("A.") sits level with it on the page;
otherwise it is a figure of the question, captioned by the "(Figure 1)" line
below it.

A question is excluded when it is a video question, when its key is not a
single letter A-E, or when its answer options are images too small to read
(the print export embeds some option ECGs as 200x150 thumbnails).
"""

import argparse
import bisect
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf

BANKS = {
    "cathsap": {
        "dir": "CATHSAP",
        "xlsx": "CATHSAP Answers.xlsx",
        "pdfs": {
            "1. Case Selection & Managment": "1. Case Selection & Managment.pdf",
            "2. Procedural Techniques I": "2. Procedural Techniques I.pdf",
            "3. Procedural Techniques II": "3. Procedural Techniques II.pdf",
            "4. Complications": "4. Complications of Coronary Interventions.pdf",
            "5. Catheter-Based Management": "5. Catheter-Based Management of Noncoronary Disease Practice.pdf",
            "6. Basic science": "6. Basic Science.pdf",
            "7. Anatomy": "7. Anatomy, Anatomic Variants, Anatomic Pathology Practice Questions.pdf",
            "8. Pharmacology": "8. Pharmacology.pdf",
            "9. Cardiac Imaging & Assessment": "9. Cardiac Imaging & Assessment.pdf",
            "10. Miscellaneous Topics": "10. Miscellaneous Topics.pdf",
        },
    },
    "accsap": {
        "dir": "ACCSAP",
        "xlsx": "ACCSAP answers.xlsx",
        "pdfs": {
            "1. Arrhythmias": "1. Arrhythmias.pdf",
            "2. Coronary Artery Disease": "2. Coronary artery disease .pdf",
            "3. Heart Failure & Cardiomyo...": "3. Heart Failure and Cardiomyopathy.pdf",
            "4. Valvular disease": "4. Valvular disease.pdf",
            "5. Pericaridal Disease": "5. Pericardial Disease.pdf",
            "6. Congenital Heart Disease": "6. Congenital Heart Disease.pdf",
            "7. Vascular Diseases": "7. Vascular Diseases.pdf",
            "8. Systemic Hypertension and Hy": "8. Systemic Hypertension and Hypotension.pdf",
            "9. Pulmonary Circulation Disord": "9. Pulmonary Circulation Disorders.pdf",
            "10. Systemic Disorders Affectin": "10. Systemic Disorders Affecting the Circulatory System.pdf",
            "11. Miscellaneous Topics in Car": "11. Miscellaneous Topics in Cardiovascular Medicine.pdf",
        },
    },
}

FOOTER = re.compile(
    r"^(Print|\d{1,2}/\d{1,2}/\d{2,4},.*|learn\.acc\.org.*|https://learn\.acc\.org.*|\d+/\d+)\s*$"
)
QMARK = re.compile(r"^Question #(\d+)\s*$")
REFMARK = re.compile(r"^ref\. (\d+)\s*$")
OPTMARK = re.compile(r"^([A-E])\.\s*(.*)$")
BARE_LABEL = re.compile(r"^([A-E])\.$")
CAPTION = re.compile(r"^\(?(Figure\s+[0-9A-Z])\)?$", re.I)

MIN_IMAGE_SIDE = 60        # points on the page; smaller drawings are decoration
MIN_OPTION_PIXELS = 400    # longest side, in pixels, for an option image to be readable
LABEL_SLACK = 12           # points; how far a label may sit outside an image's span


def load_answers(xlsx):
    answers = {}
    for sheet, df in pd.read_excel(xlsx, sheet_name=None, header=None).items():
        for _, row in df.iterrows():
            qnum, letter, video = row[0], row[1], row[2] if len(row) > 2 else ""
            answers.setdefault(sheet, {})[int(qnum)] = {
                "answer": str(letter).strip().upper(),
                "video": str(video).strip().upper() == "V",
            }
    return answers


def block_text(block):
    return " ".join(s["text"] for ln in block["lines"] for s in ln["spans"]).strip()


def parse_text(lines):
    """Stem, reference number and options from one question's lines.

    The options are the last run of A-E markers. An earlier run is a table in
    the stem (one question lays its answer choices out as table rows and then
    lists "A. A.", "B. B." as the options), so it is folded back into the stem.
    A marker repeated right after itself with no text ("A." then "A.") is the
    option's text, not a new option.
    """
    ref, body, opts, cur = "", [], {}, None
    seen_marker = False
    for ln in lines:
        s = ln.strip()
        if not s or FOOTER.match(s):
            continue
        if QMARK.match(s):
            if seen_marker:
                break
            seen_marker = True
            continue
        m = REFMARK.match(s)
        if m and not ref:
            ref = m.group(1)
            continue
        m = OPTMARK.match(s)
        if m:
            letter, rest = m.group(1), m.group(2).strip()
            if cur == letter and not opts[cur] and not rest:
                opts[cur] = letter          # label-only option, e.g. "A. A."
                continue
            if letter in opts:              # options restart: the first run was a table
                body.extend(f"{k}. {v}" for k, v in opts.items())
                opts, cur = {}, None
            cur = letter
            opts[cur] = rest
            continue
        if cur:
            opts[cur] = f"{opts[cur]} {s}".strip()
        else:
            body.append(s)
    return " ".join(body).strip(), ref, opts


def save_png(doc, xref, path):
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n - pix.alpha >= 4:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    pix.save(path)
    return pix.width, pix.height


def extract_module(pdf_path, id_prefix, img_dir):
    """Questions in one module PDF, with their figures and option images."""
    doc = pymupdf.open(pdf_path)

    # question markers, in document order, with their position
    markers = []
    for pi, page in enumerate(doc):
        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue
            for ln in b["lines"]:
                m = QMARK.match("".join(s["text"] for s in ln["spans"]).strip())
                if m:
                    markers.append((pi, ln["bbox"][1], int(m.group(1))))
    markers.sort()
    keys = [(p, y) for p, y, _ in markers]

    def owner(page_index, y):
        i = bisect.bisect_right(keys, (page_index, y)) - 1
        return i if i >= 0 else None

    questions = []
    for i, (pi, _, qnum) in enumerate(markers):
        pe = markers[i + 1][0] if i + 1 < len(markers) else len(doc) - 1
        lines = []
        for p in range(pi, pe + 1):
            lines.extend(doc[p].get_text().splitlines())
        # text before this question's marker on its first page belongs to the previous one
        first = next(k for k, ln in enumerate(lines)
                     if (m := QMARK.match(ln.strip())) and int(m.group(1)) == qnum)
        stem, ref, opts = parse_text(lines[first:])
        questions.append({
            "qnum": qnum, "ref": ref, "stem": stem, "options": opts,
            "figures": [], "option_images": {},
        })

    for pi, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        labels = [(BARE_LABEL.match(block_text(b)).group(1), (b["bbox"][1] + b["bbox"][3]) / 2)
                  for b in blocks if b["type"] == 0 and BARE_LABEL.match(block_text(b))]
        captions = [(CAPTION.match(block_text(b)).group(1).title(), b["bbox"][1])
                    for b in blocks if b["type"] == 0 and CAPTION.match(block_text(b))]
        placed = []
        for im in page.get_images(full=True):
            xref = im[0]
            for r in page.get_image_rects(xref):
                if r.width > MIN_IMAGE_SIDE and r.height > MIN_IMAGE_SIDE:
                    placed.append((r.y0, r.y1, xref))
        for y0, y1, xref in sorted(placed):
            qi = owner(pi, y0)
            if qi is None:
                continue
            q = questions[qi]
            qid = f"{id_prefix}-q{q['qnum']:03d}"
            letter = next((L for L, cy in labels if y0 - LABEL_SLACK <= cy <= y1 + LABEL_SLACK), None)
            if letter and letter not in q["option_images"]:
                fn = f"{qid}_opt{letter}.png"
                w, h = save_png(doc, xref, img_dir / fn)
                q["option_images"][letter] = {"file": fn, "width": w, "height": h}
            else:
                cap = next((c for c, cy in sorted(captions, key=lambda c: c[1]) if y1 - 5 <= cy <= y1 + 60), "")
                fn = f"{qid}_fig{len(q['figures']) + 1}.png"
                w, h = save_png(doc, xref, img_dir / fn)
                q["figures"].append({"file": fn, "caption": cap, "width": w, "height": h})
    return questions


def exclusion(q, key):
    if key["video"]:
        return "video"
    if key["answer"] not in list("ABCDE"):
        return "no valid key"
    small = [L for L, o in q["option_images"].items() if max(o["width"], o["height"]) < MIN_OPTION_PIXELS]
    if small:
        return "option images too small to read"
    missing = [L for L in "ABCD" if L not in q["options"]]
    if missing:
        return "options not parsed"
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default="data", type=Path)
    args = ap.parse_args()
    img_dir = args.data_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.png"):
        old.unlink()

    out, report = [], []
    for bank, spec in BANKS.items():
        bank_dir = args.data_dir / spec["dir"]
        answers = load_answers(bank_dir / spec["xlsx"])
        for module, pdf in spec["pdfs"].items():
            mnum = int(module.split(".")[0])
            prefix = f"{bank}-m{mnum:02d}"
            qs = extract_module(bank_dir / pdf, prefix, img_dir)
            ans = answers.get(module, {})
            mismatch = sorted({q["qnum"] for q in qs} ^ set(ans))
            for q in qs:
                key = ans.get(q["qnum"], {"answer": "?", "video": False})
                reason = exclusion(q, key)
                out.append({
                    "id": f"{prefix}-q{q['qnum']:03d}",
                    "bank": bank,
                    "module": module,
                    "qnum": q["qnum"],
                    "ref": q["ref"],
                    "question": q["stem"],
                    "options": q["options"],
                    "option_images": q["option_images"],
                    "figures": q["figures"],
                    "answer": key["answer"],
                    "video": key["video"],
                    "has_image": bool(q["figures"] or q["option_images"]),
                    "usable": not reason,
                    "exclude_reason": reason,
                })
            mod = [r for r in out if r["id"].startswith(prefix + "-")]
            report.append(
                f"{bank:8s} {module:35s} pdf={len(qs):4d} xlsx={len(ans):4d} "
                f"usable={sum(r['usable'] for r in mod):4d} "
                f"with_images={sum(r['usable'] and r['has_image'] for r in mod):3d} "
                f"video={sum(r['video'] for r in mod):3d} "
                f"mismatch={mismatch if mismatch else '-'}"
            )

    print("\n".join(report))
    usable = [r for r in out if r["usable"]]
    n_img = sum(r["has_image"] for r in usable)
    print(f"\ntotal={len(out)} usable={len(usable)} (text-only {len(usable) - n_img}, with images {n_img})")
    reasons = {}
    for r in out:
        if r["exclude_reason"]:
            reasons.setdefault(r["exclude_reason"], []).append(r["id"])
    for reason, ids in sorted(reasons.items()):
        tail = f": {', '.join(ids)}" if len(ids) <= 10 else ""
        print(f"excluded, {reason}: {len(ids)}{tail}")
    print(f"images written: {sum(1 for _ in img_dir.glob('*.png'))} to {img_dir}")

    with open("mcq.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    flat = [{**r, **{k: json.dumps(r[k], ensure_ascii=False) for k in ("options", "option_images", "figures")}}
            for r in out]
    pd.DataFrame(flat).to_csv("mcq.csv", index=False, encoding="utf-8")
    print("wrote mcq.csv, mcq.json")


if __name__ == "__main__":
    sys.exit(main())
