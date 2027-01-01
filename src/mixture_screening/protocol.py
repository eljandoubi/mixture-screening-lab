"""The fixed settings of the study, read from protocol.yaml."""

from functools import cache
from importlib import resources

import yaml


@cache
def _load() -> str:
    return resources.files("mixture_screening").joinpath("protocol.yaml").read_text()


def load_protocol() -> dict:
    """Return a fresh copy of the settings."""
    return yaml.safe_load(_load())
