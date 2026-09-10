import argparse
import csv
from collections import defaultdict
from statistics import median, quantiles


def load_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(scores):
    scores = sorted(float(s) for s in scores)
    q = quantiles(scores, n=4) if len(scores) >= 4 else [scores[0], scores[-1], scores[-1]]
    return len(scores), sum(float(s) >= 0.5 for s in scores) / len(scores), median(scores), q[0], q[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graded", default="outputs/graded.csv")
    args = ap.parse_args()

    rows = load_rows(args.graded)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["responder"], r["reviewer"])].append(r)

    print("responder,reviewer,n,accuracy,median,q1,q3")
    for (resp, rev), items in groups.items():
        n, acc, med, q1, q3 = summarize([x["score"] for x in items])
        print(f"{resp},{rev},{n},{acc:.3f},{med:.3f},{q1:.3f},{q3:.3f}")


if __name__ == "__main__":
    main()
