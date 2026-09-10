def responder_messages(question):
    return [
        {"role": "system", "content": "You are a cardiology assistant. Answer the clinical question directly and concisely."},
        {"role": "user", "content": question},
    ]


def reviewer_messages(question, draft):
    return [
        {"role": "system", "content": "You are a cardiology reviewer. Critique the draft answer, then give a revised final answer. Return both parts."},
        {"role": "user", "content": f"Question:\n{question}\n\nDraft answer:\n{draft}\n\nFirst critique the draft, then provide your revised answer."},
    ]


def judge_messages(question, reference, final):
    return [
        {"role": "system", "content": "You are a strict medical answer judge. Return JSON with keys: score, rationale. Score is 0.0 to 1.0."},
        {"role": "user", "content": f"Question:\n{question}\n\nExpected answer:\n{reference}\n\nActual answer:\n{final}\n\nSimilarity - determine if the actual output has a similar core recommendation to the expected output. Ignore structural differences and details of other options. Return JSON like {{\"score\": 0.9, \"rationale\": \"...\"}}"},
    ]
