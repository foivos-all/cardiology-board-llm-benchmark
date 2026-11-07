import json
import os
import time
from urllib import error, request

ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "typesafe/jev-1.14"


class JevError(RuntimeError):
    pass


def _post(payload, key, timeout=60):
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(
        ENDPOINT,
        data=body,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "llm-council-mcq",
        },
        method="POST",
    )
    with request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def decide(state, questions, model=DEFAULT_MODEL, timeout=60, tries=4):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise JevError("OPENROUTER_API_KEY is not set")
    payload = {"model": model, "state": state, "questions": questions}
    last = None
    for attempt in range(tries):
        try:
            return _post(payload, key, timeout)
        except error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            last = f"HTTP {e.code}: {detail}"
            if e.code in (402, 429, 500, 502, 503, 524, 529) and attempt < tries - 1:
                wait = min(2 ** (attempt + 1), 30)
                print(f"jev {e.code}, retrying in {wait}s ({tries - attempt - 1} left): {detail[:120]}")
                time.sleep(wait)
                continue
            raise JevError(last) from e
        except Exception as e:  # timeouts, connection resets
            last = str(e)
            if attempt < tries - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise JevError(last) from e
    raise JevError(last or "unknown error")


def ask_choice(question, options, model=DEFAULT_MODEL, instructions=None, timeout=60):
    criteria = {k: v for k, v in sorted(options.items())}
    instructions = instructions or (
        "Which single option is the correct answer to this cardiology board question?"
    )
    resp = decide(
        question,
        {"answer": {"type": "choice", "instructions": instructions, "criteria": criteria}},
        model=model,
        timeout=timeout,
    )
    ans = resp.get("answers", {}).get("answer", {})
    usage = resp.get("usage", {}) or {}
    return {
        "choice": (ans.get("choice") or "").strip(),
        "confidence": ans.get("confidence"),
        "probabilities": ans.get("probabilities") or {},
        "refused": ans.get("type") == "refusal",
        "cost": usage.get("cost"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "model": resp.get("model", model),
        "provider": resp.get("provider"),
    }


def ask_noul(state, instructions, criteria=None, model=DEFAULT_MODEL, timeout=60):
    question = {"type": "noul", "instructions": instructions}
    if criteria:
        question["criteria"] = criteria
    resp = decide(state, {"answer": question}, model=model, timeout=timeout)
    ans = resp.get("answers", {}).get("answer", {})
    usage = resp.get("usage", {}) or {}
    return {
        "probability": ans.get("noul"),
        "refused": ans.get("type") == "refusal",
        "cost": usage.get("cost"),
        "model": resp.get("model", model),
    }
