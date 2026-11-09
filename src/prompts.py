def responder_messages(question, context=""):
    user = question
    if context:
        user = f"Question:\n{question}\n\nReference context:\n{context}\n\nAnswer the question grounded in the reference context above."
    return [
        {"role": "system", "content": "You are a cardiology assistant. Answer the clinical question directly and concisely."},
        {"role": "user", "content": user},
    ]


def mcq_messages(question, options, context=""):
    opts = "\n".join(f"{k}.{v}" for k, v in sorted(options.items()))
    user = f"Question:\n{question}\n\nOptions:\n{opts}\n\nReply with only the letter of the correct option."
    if context:
        user = f"Question:\n{question}\n\nOptions:\n{opts}\n\nReference context:\n{context}\n\nReply with only the letter of the correct option, grounded in the reference context above."
    return [
        {"role": "system", "content": "You are a cardiology board exam assistant. Answer multiple-choice questions with a single letter."},
        {"role": "user", "content": user},
    ]


def reviewer_messages(question, draft, context=""):
    user = f"Question:\n{question}\n\nDraft answer:\n{draft}\n\nFirst critique the draft, then provide your revised answer."
    if context:
        user = f"Question:\n{question}\n\nReference context:\n{context}\n\nDraft answer:\n{draft}\n\nFirst critique the draft against the reference context, then provide your revised answer grounded in it."
    return [
        {"role": "system", "content": "You are a cardiology reviewer. Critique the draft answer, then give a revised final answer. Return both parts."},
        {"role": "user", "content": user},
    ]


def judge_messages(question, reference, final):
    return [
        {"role": "system", "content": "You are a strict medical answer judge. Return ONLY raw JSON with keys: score, rationale. Score is 0.0 to 1.0. No code fences, no extra text."},
        {"role": "user", "content": f"Question:\n{question}\n\nExpected answer:\n{reference}\n\nActual answer:\n{final}\n\nSimilarity - determine if the actual output has a similar core recommendation to the expected output. Ignore structural differences and details of other options. Return JSON like {{\"score\": 0.9, \"rationale\": \"...\"}}"},
    ]


def reviewer_mcq_messages(question, options, draft, context=""):
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    ctx = f"Reference context:\n{context}\n\n" if context else ""
    user = (
        f"Question:\n{question}\n\nOptions:\n{opts}\n\n"
        f"{ctx}"
        f"Proposed answer:\n{draft}\n\n"
        "Critique the proposed answer. If it is correct, say so briefly; if not, explain the error. "
        + ("Check it against the reference context above. " if context else "")
        + "Then give your own final answer in exactly this format on the last two lines:\n"
        "Answer: <letter>\nRationale: <one sentence>"
    )
    return [
        {"role": "system", "content": "You are a cardiology board exam reviewer. Be concise."},
        {"role": "user", "content": user},
    ]


def judge_mcq_messages(question, options, reviews):
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    body = "\n\n".join(
        f"Review {i + 1}: Answer {r['letter']}\nRationale: {r['rationale'] or 'none given'}"
        for i, r in enumerate(reviews)
    )
    user = (
        f"Question:\n{question}\n\nOptions:\n{opts}\n\n"
        f"{len(reviews)} independent reviews follow.\n\n{body}\n\n"
        "Decide which option is correct. Reply in exactly this format:\n"
        "Answer: <letter>\nRationale: <one sentence>"
    )
    return [
        {"role": "system", "content": "You are a cardiology board exam adjudicator. Weigh the reviews and answer the question yourself."},
        {"role": "user", "content": user},
    ]
