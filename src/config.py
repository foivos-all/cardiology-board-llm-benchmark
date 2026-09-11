import yaml


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(entry, defaults):
    return {
        "model": entry["model"],
        "temperature": entry.get("temperature", defaults.get("temperature", 0.0)),
        "max_tokens": entry.get("max_tokens", defaults.get("max_tokens", 1024)),
    }


def get_responders(cfg):
    defaults = cfg.get("defaults", {})
    return [resolve(e, defaults) for e in cfg.get("responders", [])]


def get_reviewer_for(cfg, responder_model):
    defaults = cfg.get("defaults", {})
    reviewer_map = cfg.get("reviewer_map", {})
    reviewers = {e["model"]: resolve(e, defaults) for e in cfg.get("reviewers", [])}
    target = reviewer_map.get(responder_model)
    if target and target in reviewers:
        return reviewers[target]
    for name, entry in reviewers.items():
        if name != responder_model:
            return entry
    raise ValueError(f"No cross-model reviewer found for {responder_model}")


def get_judge(cfg):
    return resolve(cfg["judge"], cfg.get("defaults", {}))


def get_rag(cfg):
    rag = cfg.get("rag")
    if not rag or not rag.get("enabled", True):
        return None
    return rag
