"""A mock LM Studio for the teammates' agents (no GPU): ``MockLLMServer`` whose
worker replies explain exactly the components a request asks about, so their
name matcher, combiner, worker records and writer context are all exercised.

    python -m madoc_agents.team_mock --port 1234      # until Ctrl-C

* Worker requests (``response_format`` with their ``file_artifact`` schema):
  one entry per name in "Explain these components of the file: `A`, `B.c`.",
  with a behaviour that names the file, so writers' prompts can be checked.
* Anything else: the plain mock reply (a one-line docstring), or the reducer's.
* ``/api/v0/models`` lists the identifiers given, as loaded (their model check).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Any

from madoc.testing.mock_llm import MockLLMServer

_ASK = re.compile(r"Explain these components of the file: (.*)\.\s*$", re.S)
_PATH = re.compile(r'<file path="([^"]+)"')


class TeamMockServer(MockLLMServer):
    def __init__(self, *, loaded: dict[str, int] | None = None, **kw: Any) -> None:
        super().__init__(**kw)
        self.loaded = dict(loaded or {})  # identifier -> loaded context length
        server = self
        handler = self._httpd.RequestHandlerClass
        get = handler.do_GET

        def do_get(h: Any) -> None:
            if h.path.rstrip("/").endswith("/api/v0/models"):
                data = [{"id": m, "state": "loaded", "loaded_context_length": n, "arch": "mock",
                         "publisher": "mock", "compatibility_type": "mock", "quantization": "mock"}
                        for m, n in sorted(server.loaded.items())]
                h._send(200, {"object": "list", "data": data})
            else:
                get(h)

        handler.do_GET = do_get  # type: ignore[method-assign]

    def _reply(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, payload = super()._reply(path, body)
        rf = body.get("response_format") or {}
        if status != 200 or (rf.get("json_schema") or {}).get("name") != "file_artifact":
            return status, payload
        user = next((m["content"] for m in reversed(body.get("messages", [])) if m.get("role") == "user"), "")
        ask = _ASK.search(user)
        names = re.findall(r"`([^`]+)`", ask.group(1)) if ask else []
        path_m = _PATH.search(user)
        where = path_m.group(1) if path_m else "the file"
        reply = {"purpose": f"Mock purpose of {where}.", "components": [
            {"name": n, "behavior": f"Mock behaviour of {n} in {where}.", "parameters": [], "returns": "",
             "exceptions": [], "side_effects": [], "dependency_usage": [], "edge_cases": [], "evidence": [],
             "uncertainties": []} for n in names]}
        content = json.dumps(reply)
        payload["choices"][0]["message"]["content"] = content
        payload["usage"]["completion_tokens"] = len(content) // 4
        return status, payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--delay-s", type=float, default=0.0)
    ap.add_argument("--loaded", nargs="*", default=["gemma-4-e4b=131072", "gemma-4-e2b=131072",
                                                     "qwen3.5-4b=262144"],
                    help="identifier=context for /api/v0/models")
    ap.add_argument("--model", default="mock-model", help="the id /v1/models reports (as vllm --served-model-name)")
    args = ap.parse_args()
    loaded = {k: int(v) for k, v in (x.split("=", 1) for x in args.loaded)}
    with TeamMockServer(port=args.port, delay_s=args.delay_s, loaded=loaded, model=args.model) as srv:
        print(f"team mock LM Studio at {srv.base_url} (Ctrl-C to stop)", flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
