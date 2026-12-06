"""One helper for JSON over HTTP, so the package needs no HTTP library."""

from __future__ import annotations

import json
import urllib.request


def post_json(url: str, payload: dict, api_key: str | None = None,
              timeout: float = 120.0) -> dict:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)
