def responder_messages(question, context=""):
    user = question
    if context:
        user = f"Question:\n{question}\n\nGuideline context:\n{context}\n\nAnswer the question grounded in the guideline context above."
    return [
        {"role": "system", "content": "You are a cardiology assistant. Answer the clinical question directly and concisely."},
        {"role": "user", "content": user},
    ]


def mcq_messages(question, options, context=""):
    opts = "\n".join(f"{k}.{v}" for k, v in sorted(options.items()))
    user = f"Question:\n{question}\n\nOptions:\n{opts}\n\nReply with only the letter of the correct option."
    if context:
        user = f"Question:\n{question}\n\nOptions:\n{opts}\n\nGuideline context:\n{context}\n\nReply with only the letter of the correct option, grounded in the guideline context above."
    return [
        {"role": "system", "content": "You are a cardiology board exam assistant. Answer multiple-choice questions with a single letter."},
        {"role": "user", "content": user},
    ]


def reviewer_messages(question, draft, context=""):
    user = f"Question:\n{question}\n\nDraft answer:\n{draft}\n\nFirst critique the draft, then provide your revised answer."
    if context:
        user = f"Question:\n{question}\n\nGuideline context:\n{context}\n\nDraft answer:\n{draft}\n\nFirst critique the draft against the guideline context, then provide your revised answer grounded in it."
    return [
        {"role": "system", "content": "You are a cardiology reviewer. Critique the draft answer, then give a revised final answer. Return both parts."},
        {"role": "user", "content": user},
    ]


def judge_messages(question, reference, final):
    return [
        {"role": "system", "content": "You are a strict medical answer judge. Return ONLY raw JSON with keys: score, rationale. Score is 0.0 to 1.0. No code fences, no extra text."},
        {"role": "user", "content": f"Question:\n{question}\n\nExpected answer:\n{reference}\n\nActual answer:\n{final}\n\nSimilarity - determine if the actual output has a similar core recommendation to the expected output. Ignore structural differences and details of other options. Return JSON like {{\"score\": 0.9, \"rationale\": \"...\"}}"},
    ]
