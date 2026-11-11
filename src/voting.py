"""Majority voting over the panel, with a tie rule that can be reproduced.

A plain most-common-letter count leaves ties whenever the eight models split
4–4 or 3–3, and the naive `Counter.most_common()[0]` resolves those by
insertion order. That made the same data score 95.2%, 95.4% or 95.7% depending
on the order the models were read in. Ties are therefore broken by taking the
alphabetically first tied option, which is arbitrary but fixed and independent
of how the result files happen to be ordered.
"""

from collections import Counter

VALID = "ABCDE"


def counts(letters):
    """Letter -> vote count, ignoring anything unparseable."""
    return Counter(x for x in letters if x in VALID)


def majority_letter(letters):
    """Most common letter; ties resolved alphabetically. '?' if nothing parses."""
    cnt = counts(letters)
    if not cnt:
        return "?"
    top = max(cnt.values())
    return sorted(k for k, v in cnt.items() if v == top)[0]


def is_tied(letters):
    """True when two or more letters share the highest count."""
    cnt = counts(letters)
    if len(cnt) < 2:
        return False
    ranked = cnt.most_common(2)
    return ranked[0][1] == ranked[1][1]


def is_unanimous(letters):
    """True when every parseable reply gives the same letter."""
    return len(counts(letters)) == 1
