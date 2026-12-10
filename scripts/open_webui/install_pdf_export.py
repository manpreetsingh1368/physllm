"""Register the bundled PDF Export tool on the local Open WebUI server."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=3780)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    token = os.environ.get("OPEN_WEBUI_TOKEN")

    def request(path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        with urlopen(Request(base + path, data=data, headers=headers), timeout=20) as response:
            return json.load(response)

    if not token:
        token = request("/api/v1/auths/signin", {"email": "", "password": ""})["token"]

    content = Path(__file__).with_name("pdf_export.py").read_text()
    tool_id = "physllm_pdf_export"
    try:
        existing = request(f"/api/v1/tools/id/{tool_id}")
    except HTTPError as error:
        if error.code not in (401, 403, 404):
            raise
        existing = None
    if existing:
        if existing.get("content") != content:
            raise SystemExit(f"A different version of {tool_id} already exists. Review it in Workspace → Tools.")
    else:
        request("/api/v1/tools/create", {
            "id": tool_id,
            "name": "PDF Export",
            "content": content,
            "meta": {"description": "Create a downloadable plain-text or blank PDF."},
        })

    model_id = "openai/gpt-oss-120b"
    model_path = "/api/v1/models/model?" + urlencode({"id": model_id})
    try:
        profile = request(model_path)
    except HTTPError as error:
        if error.code != 404:
            raise
        profile = None

    if profile and profile.get("id") == model_id:
        payload = {
            key: profile[key]
            for key in ("id", "name", "base_model_id", "meta", "params", "is_active", "access_grants")
            if key in profile
        }
        meta = payload["meta"]
        tools = meta.get("toolIds") or []
        if tool_id not in tools:
            meta["toolIds"] = [*tools, tool_id]
            request("/api/v1/models/model/update", payload)
    else:
        models = request("/api/models")["data"]
        model = next((entry for entry in models if entry["id"] == model_id), None)
        if model is None:
            raise SystemExit(f"PDF Export is installed. Start {model_id} and rerun to attach it to the model.")
        request("/api/v1/models/create", {
            "id": model_id,
            "name": model.get("name") or model_id,
            "base_model_id": None,
            "meta": {"toolIds": [tool_id]},
            "params": {},
            "is_active": True,
        })
    print("PDF Export is available by default on GPT-OSS-120B.")


if __name__ == "__main__":
    try:
        main()
    except HTTPError as error:
        print(f"Open WebUI returned HTTP {error.code} for {error.url}", file=sys.stderr)
        sys.exit(1)
