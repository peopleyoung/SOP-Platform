from __future__ import annotations

import json
from importlib.resources import files
from typing import Any


def load_catalog() -> dict[str, Any]:
    resource = files("sop_benchmark.resources").joinpath("datasets.json")
    return json.loads(resource.read_text(encoding="utf-8"))

