import yaml


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def get_models(cfg, patterns=None):
    """Models from the config, optionally only those whose slug contains one of the patterns."""
    models = cfg["models"]
    if patterns:
        models = [m for m in models if any(p in m["slug"].lower() for p in patterns)]
    return models


def get_rag(cfg):
    return cfg.get("rag")
