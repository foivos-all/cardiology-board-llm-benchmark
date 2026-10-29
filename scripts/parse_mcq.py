import json
import re
import sys
from pathlib import Path

import pandas as pd
import pymupdf

BANKS = {
    "cathsap": {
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


def load_answers(xlsx):
    answers = {}
    xl = pd.ExcelFile(xlsx)
    for sheet in xl.sheet_names:
        df = xl.parse(sheet, header=None)
        for _, row in df.iterrows():
            qnum, letter, video = row[0], row[1], row[2] if len(row) > 2 else ""
            answers[sheet] = answers.get(sheet, {})
            answers[sheet][int(qnum)] = {
                "answer": str(letter).strip().upper(),
                "video": str(video).strip().upper() == "V",
            }
    return answers


def page_footers_fixed(lines):
    return [ln for ln in lines if not FOOTER.match(ln.strip())]


def extract_questions(pdf_path):
    doc = pymupdf.open(pdf_path)
    pages = [p.get_text() for p in doc]
    page_images = [len(p.get_images(full=True)) for p in doc]

    starts = []
    for pi, text in enumerate(pages):
        for ln in text.splitlines():
            m = QMARK.match(ln.strip())
            if m:
                starts.append((pi, int(m.group(1))))
                break

    questions = []
    for i, (pi, qnum) in enumerate(starts):
        pe = starts[i + 1][0] if i + 1 < len(starts) else len(pages) - 1
        chunk = pages[pi : pe + 1]
        lines = []
        for text in chunk:
            lines.extend(page_footers_fixed(text.splitlines()))

        ref = ""
        body = []
        opts = {}
        cur_opt = None
        seen_marker = False
        for ln in lines:
            s = ln.strip()
            if not s:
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
                cur_opt = m.group(1)
                opts[cur_opt] = m.group(2).strip()
                continue
            if cur_opt:
                opts[cur_opt] += " " + s
            else:
                body.append(s)

        stem = " ".join(body).strip()
        has_figure = bool(re.search(r"\(Figure \d+\)|Figure \d+\.|is shown|are shown|shown in", stem))
        img_end = pe if pe > pi else pi + 1
        has_image = sum(page_images[pi:img_end]) > 0
        questions.append(
            {
                "qnum": qnum,
                "ref": ref,
                "stem": stem,
                "options": opts,
                "has_figure_text": has_figure,
                "has_image": has_image,
            }
        )
    return questions


def main():
    out = []
    report = []
    for bank, spec in BANKS.items():
        answers = load_answers(spec["xlsx"])
        for module, pdf in spec["pdfs"].items():
            qs = extract_questions(pdf)
            ans = answers.get(module, {})
            nums_pdf = [q["qnum"] for q in qs]
            nums_xlsx = sorted(ans)
            mismatch = []
            if nums_pdf != nums_xlsx:
                mismatch = sorted(set(nums_pdf) ^ set(nums_xlsx))
            mnum = module.split(".")[0].strip()
            for q in qs:
                a = ans.get(q["qnum"], {"answer": "?", "video": False})
                usable = a["answer"] in "ABCDE" and not a["video"] and not q["has_image"]
                out.append(
                    {
                        "id": f"{bank}-m{int(mnum):02d}-q{q['qnum']:03d}",
                        "bank": bank,
                        "module": module,
                        "qnum": q["qnum"],
                        "ref": q["ref"],
                        "question": q["stem"],
                        "options": q["options"],
                        "answer": a["answer"],
                        "video": a["video"],
                        "has_image": q["has_image"],
                        "usable": usable,
                    }
                )
            report.append(
                f"{bank:8s} {module:35s} pdf={len(qs):4d} xlsx={len(ans):4d} "
                f"images={sum(1 for q in qs if q['has_image']):3d} "
                f"video={sum(1 for v in ans.values() if v['video']):3d} "
                f"mismatch={mismatch if mismatch else '-'}"
            )
        del answers

    print("\n".join(report))
    usable = sum(1 for r in out if r["usable"])
    print(f"\ntotal={len(out)} usable={usable} excluded={len(out)-usable}")

    with open("mcq.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    flat = [{**r, "options": json.dumps(r["options"], ensure_ascii=False)} for r in out]
    pd.DataFrame(flat).to_csv("mcq.csv", index=False, encoding="utf-8")
    print("wrote mcq.csv, mcq.json")


if __name__ == "__main__":
    sys.exit(main())
