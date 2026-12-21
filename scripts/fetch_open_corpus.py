"""Build an openly licensed cardiology corpus from Europe PMC.

Only CC BY articles are kept: the search filters on LICENSE:"cc by" and each XML is
checked again before it is written. No ESC/ACC guideline text is fetched.

Each topic maps to the module(s) it is meant to ground. Output is plain text, one file
per article, plus a manifest recording title, journal, year, DOI, licence and topic.
"""

import argparse
import csv
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, parse, request

SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
FULLTEXT = "https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
# PubMed Central at NCBI holds the same JATS full text. Used by default since
# 2026-12-20, when Europe PMC's full-text service was failing (503s, 20-70 s per
# article). Searching still goes through Europe PMC.
NCBI_FULLTEXT = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={num}&retmode=xml&tool=research-corpus-builder"
# Guideline text from the society that publishes ACCSAP/CATHSAP (ACC) is kept out,
# so the retrieval arm is not handed the source the questions were written from.
# Found in the corpus built 2026-12-20; excluded by the user's decision.
EXCLUDE = {
    "PMC5477786": "2016 AHA/ACC guideline (lower extremity PAD)",
    "PMC5479414": "2016 AHA/ACC guideline (lower extremity PAD), executive summary",
}

FULLTEXT_SOURCE = {"ncbi": "PubMed Central (NCBI E-utilities efetch)", "europepmc": "Europe PMC fullTextXML"}
UA = "llm-council-rag/1.0 (research corpus builder)"

TOPICS = {
    "acs": '(TITLE:"acute coronary syndrome" OR TITLE:"acute coronary syndromes")',
    "stemi": '(TITLE:"ST-elevation myocardial infarction" OR TITLE:"ST elevation myocardial infarction" OR TITLE:"STEMI")',
    "chronic_coronary": '(TITLE:"chronic coronary syndrome" OR TITLE:"stable coronary artery disease" OR TITLE:"stable angina")',
    "pci": '(TITLE:"percutaneous coronary intervention" OR TITLE:"coronary intervention")',
    "cto": '(TITLE:"chronic total occlusion")',
    "bifurcation": '(TITLE:"bifurcation" AND TITLE:"coronary")',
    "pci_complications": '(TITLE:"coronary perforation" OR TITLE:"stent thrombosis" OR TITLE:"contrast-induced nephropathy" OR TITLE:"contrast-induced acute kidney injury")',
    "heart_failure": '(TITLE:"heart failure")',
    "cardiomyopathy": '(TITLE:"cardiomyopathy" OR TITLE:"cardiomyopathies")',
    "valvular": '(TITLE:"valvular heart disease" OR TITLE:"valvular disease")',
    "aortic_stenosis": '(TITLE:"aortic stenosis")',
    "mitral": '(TITLE:"mitral regurgitation" OR TITLE:"mitral valve")',
    "pericardial": '(TITLE:"pericarditis" OR TITLE:"pericardial")',
    "arrhythmia": '(TITLE:"arrhythmia" OR TITLE:"arrhythmias")',
    "atrial_fibrillation": '(TITLE:"atrial fibrillation")',
    "ventricular_arrhythmia": '(TITLE:"ventricular tachycardia" OR TITLE:"ventricular fibrillation" OR TITLE:"sudden cardiac death")',
    "congenital": '(TITLE:"congenital heart disease" OR TITLE:"adult congenital heart")',
    "vascular": '(TITLE:"peripheral artery disease" OR TITLE:"aortic aneurysm" OR TITLE:"aortic dissection")',
    "hypertension": '(TITLE:"hypertension")',
    "pulmonary_hypertension": '(TITLE:"pulmonary hypertension")',
    "imaging": '(TITLE:"echocardiography" OR TITLE:"cardiac magnetic resonance" OR TITLE:"coronary computed tomography")',
    "pharmacology": '(TITLE:"statin" OR TITLE:"anticoagulation" OR TITLE:"antiplatelet" OR TITLE:"cardiovascular drugs")',
    "anatomy": '(TITLE:"coronary anatomy" OR TITLE:"coronary anomaly" OR TITLE:"coronary anomalies" OR TITLE:"coronary artery anatomy")',
    "systemic": '(TITLE:"cardiac amyloidosis" OR TITLE:"cardiac sarcoidosis" OR TITLE:"cardio-oncology")',
    "cardiogenic_shock": '(TITLE:"cardiogenic shock")',
    "basic_science": '(TITLE:"cardiac remodeling" OR (TITLE:"myocardial infarction" AND TITLE:"pathophysiology"))',
}

INTENT = ("guideline", "management", "diagnosis", "treatment", "review", "update", "consensus", "recommendation", "approach")


def rank(result):
    title = (result.get("title") or "").lower()
    bonus = sum(1 for kw in INTENT if kw in title)
    try:
        cited = int(result.get("citedByCount") or 0)
    except (TypeError, ValueError):
        cited = 0
    return bonus * 250 + min(cited, 1500)



def get(url, tries=4, timeout=60):
    req = request.Request(url, headers={"User-Agent": UA})
    last = None
    for attempt in range(tries):
        try:
            with request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"{last} for {url}") from e
        except Exception as e:
            last = str(e)
            if attempt < tries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise RuntimeError(f"{last} for {url}") from e
    raise RuntimeError(last)


def fulltext(pmcid, source):
    """JATS XML for one article. NCBI wraps it in <pmc-articleset>; the parsers
    below search the whole tree, so both forms work."""
    if source == "ncbi":
        return get(NCBI_FULLTEXT.format(num=pmcid.upper().removeprefix("PMC")))
    return get(FULLTEXT.format(pmcid=pmcid))


def search(query, per_topic, year_from):
    q = (
        f"({query}) AND OPEN_ACCESS:Y AND LICENSE:\"cc by\" "
        f"AND (PUB_TYPE:\"review\" OR PUB_TYPE:\"guideline\") AND PUB_YEAR:[{year_from} TO 2026]"
    )
    params = {
        "query": q,
        "format": "json",
        "pageSize": str(min(per_topic * 3, 100)),
        "resultType": "lite",
        "sort": "CITED desc",
    }
    data = json.loads(get(f"{SEARCH}?{parse.urlencode(params)}"))
    results = data.get("resultList", {}).get("result", [])
    results.sort(key=rank, reverse=True)
    return results[:per_topic]


def text_of(el):
    if el is None:
        return ""
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def xml_to_text(raw):
    root = ET.fromstring(raw)
    parts = []
    title = text_of(root.find(".//article-title"))
    if title:
        parts.append(title)
    abstract = root.find(".//abstract")
    if abstract is not None:
        abs_text = text_of(abstract)
        if abs_text:
            parts.append(abs_text)
    body = root.find(".//body")
    if body is not None:
        for el in body.iter():
            if el.tag in ("p", "title"):
                t = text_of(el)
                if t:
                    parts.append(t)
    return "\n\n".join(parts)


def license_href(raw):
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return ""
    for el in root.iter():
        if el.tag == "license":
            href = el.get("{http://www.w3.org/1999/xlink}href") or ""
            if href:
                return href
            text = text_of(el)
            if text:
                return text
    return ""


_RESTRICTIVE = ("noncommercial", "non-commercial", "nc/", "-nc", "noderiv", "no derivative", "nd/", "-nd", "sharealike", "share-alike", "sa/")


def is_cc_by(href):
    """True only for plain CC BY, whether given as a URL or as prose.

    JATS files express the same licence in several ways: a creativecommons.org URL,
    the string "cc by", or prose like "Creative Commons Attribution License". All
    three are accepted; any NC/ND/SA variant is rejected.
    """
    h = (href or "").lower()
    if not h:
        return False
    if "/by/" in h or h.rstrip("/").endswith("/by"):
        return not any(bad in h for bad in _RESTRICTIVE)
    if "creative commons attribution" in h or "cc by" in h or "cc-by" in h:
        return not any(bad in h for bad in _RESTRICTIVE)
    return False


def xml_meta(raw):
    """Pull bibliographic metadata straight out of the JATS front matter."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return {}
    front = root.find(".//front")
    if front is None:
        return {}
    meta = {}
    title = front.find(".//article-title")
    if title is not None and text_of(title):
        meta["title"] = text_of(title)
    journal = front.find(".//journal-title")
    if journal is not None and text_of(journal):
        meta["journal"] = text_of(journal)
    for el in front.iter("article-id"):
        kind = (el.get("pub-id-type") or "").lower()
        value = text_of(el)
        if value and kind in ("doi", "pmcid", "pmid"):
            meta[kind] = value
    year = front.find(".//pub-date/year")
    if year is not None and text_of(year):
        meta["year"] = text_of(year)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="corpus/open")
    ap.add_argument("--per-topic", type=int, default=6)
    ap.add_argument("--year-from", type=int, default=2013)
    ap.add_argument("--topics", default=None, help="comma-separated subset of topic slugs")
    ap.add_argument("--max-total", type=int, default=200)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fulltext-source", choices=list(FULLTEXT_SOURCE), default="ncbi",
                    help="where to download full text from (search always uses Europe PMC)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = [t.strip() for t in args.topics.split(",")] if args.topics else list(TOPICS)
    unknown = [t for t in wanted if t not in TOPICS]
    if unknown:
        raise SystemExit(f"unknown topics: {unknown}")

    manifest_path = out / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    articles = {a["pmcid"]: a for a in manifest.get("articles", [])}
    for pmcid, why in EXCLUDE.items():
        if pmcid in articles:
            Path(articles.pop(pmcid)["path"]).unlink(missing_ok=True)
            print(f"removed {pmcid}: {why}")
    seen = set(articles) | set(EXCLUDE)

    def save():
        for a in articles.values():
            a["topics"] = sorted(set(a.get("topics", [])))
        payload = {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "Europe PMC, CC BY only",
            "search": "Europe PMC REST search",
            "fulltext_source": FULLTEXT_SOURCE[args.fulltext_source],
            "excluded": EXCLUDE,
            "per_topic": args.per_topic,
            "year_from": args.year_from,
            "articles": sorted(articles.values(), key=lambda a: a["pmcid"]),
        }
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        with open(out / "_sources.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["pmcid", "pmid", "doi", "year", "journal", "cited_by", "license", "topics", "chars", "path", "title"])
            w.writeheader()
            for a in payload["articles"]:
                row = {k: a.get(k) for k in w.fieldnames}
                row["topics"] = ";".join(a["topics"])
                w.writerow(row)

    # A previous run may have written files and died before the manifest. Re-verify
    # each one against the full-text source so the manifest stays the licence record.
    orphans = [p for p in sorted(out.rglob("*.txt")) if p.stem not in seen]
    if orphans and not args.dry_run:
        print(f"recovering {len(orphans)} files already on disk")
        rejected = []
        for path in orphans:
            pmcid = path.stem
            try:
                raw = fulltext(pmcid, args.fulltext_source)
            except Exception as e:
                print(f"  {pmcid}: recover failed: {e}")
                continue
            href = license_href(raw)
            if not is_cc_by(href):
                rejected.append((path, href))
                print(f"  {pmcid}: NOT CC BY ({href or 'unknown'}) -> excluded from manifest")
                continue
            meta = xml_meta(raw)
            articles[pmcid] = {
                "pmcid": pmcid,
                "pmid": meta.get("pmid"),
                "doi": meta.get("doi"),
                "title": meta.get("title") or path.stem,
                "journal": meta.get("journal"),
                "year": meta.get("year"),
                "cited_by": None,
                "license": href,
                "topics": [path.parent.name],
                "chars": len(path.read_text(encoding="utf-8")),
                "path": str(path.as_posix()),
                "recovered": True,
            }
            seen.add(pmcid)
        save()
        print(f"manifest after recovery: {len(articles)} articles, {len(rejected)} rejected")
        if rejected:
            print("rejected files are on disk but excluded from the manifest; the indexer skips them")

    for slug in wanted:
        try:
            results = search(TOPICS[slug], args.per_topic, args.year_from)
        except Exception as e:
            print(f"{slug}: search failed: {e}")
            continue
        print(f"{slug}: {len(results)} candidates")
        for r in results:
            pmcid = r.get("pmcid")
            if not pmcid or pmcid in seen or len(articles) >= args.max_total:
                continue
            if args.dry_run:
                print(f"  {pmcid} {r.get('pubYear')} {r.get('title', '')[:90]}")
                continue
            try:
                raw = fulltext(pmcid, args.fulltext_source)
            except Exception as e:
                print(f"  {pmcid}: full text failed: {e}")
                continue
            href = license_href(raw)
            if not is_cc_by(href):
                print(f"  {pmcid}: skipped, licence {href or 'unknown'}")
                continue
            text = xml_to_text(raw)
            if len(text) < 1000:
                print(f"  {pmcid}: skipped, only {len(text)} chars")
                continue
            topic_dir = out / slug
            topic_dir.mkdir(parents=True, exist_ok=True)
            path = topic_dir / f"{pmcid}.txt"
            path.write_text(text, encoding="utf-8")
            seen.add(pmcid)
            meta = xml_meta(raw)
            articles[pmcid] = {
                "pmcid": pmcid,
                "pmid": meta.get("pmid") or r.get("pmid"),
                "doi": meta.get("doi") or r.get("doi"),
                "title": meta.get("title") or r.get("title"),
                "journal": meta.get("journal") or r.get("journalTitle"),
                "year": meta.get("year") or r.get("pubYear"),
                "cited_by": r.get("citedByCount"),
                "license": href,
                "topics": [slug],
                "chars": len(text),
                "path": str(path.as_posix()),
            }
            print(f"  {pmcid} {r.get('pubYear')} {len(text):>7,d} chars  {r.get('title', '')[:70]}")
            save()
            time.sleep(0.35)

    if args.dry_run:
        return

    save()

    total = sum(a["chars"] for a in articles.values())
    print(f"\n{len(articles)} articles, {total:,} chars -> {out}/")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
