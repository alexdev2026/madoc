"""One worker request with the worker's own JSON schema (response_format), through the
gateway; exit 1 unless the reply is a valid FileArtifact.

    .venv-team/bin/python scripts/greatlakes/schema_check.py [--team-repo work/team] [--url ...]

Their `madoc check` does not send a JSON-schema request, so a failure there (job 215285:
mlx_vlm's Metal-only mask kernel killed the worker's engine on CUDA) would otherwise
show up only as failed worker tasks in the middle of a run.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

SOURCE = '''def add(a, b):
    """Return a + b."""
    return a + b


class Counter:
    def __init__(self):
        self.n = 0

    def bump(self, by=1):
        self.n += by
        return self.n
'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-repo", default="work/team")
    ap.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    ap.add_argument("--model", default="gemma-4-e4b")
    args = ap.parse_args()
    sys.path.insert(0, args.team_repo)
    from agents.schemas import FileArtifact
    from agents.worker import RESPONSE_FORMAT

    body = {"model": args.model, "reasoning_effort": "none", "temperature": 0, "seed": 0, "max_tokens": 1500,
            "response_format": RESPONSE_FORMAT,
            "messages": [{"role": "system", "content": "Explain the file: its purpose and each function, class "
                                                       "and method as a component."},
                         {"role": "user", "content": f"File calc.py:\n\n{SOURCE}"}]}
    request = urllib.request.Request(args.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as error:
        print(f"  FAIL {args.model}: HTTP {error.code}: {error.read().decode(errors='replace')[:300]}")
        return 1
    except (urllib.error.URLError, TimeoutError) as error:
        print(f"  FAIL {args.model}: no reply from {args.url}: {error}")
        return 1
    choice = reply["choices"][0]
    text = choice["message"]["content"] or ""
    try:
        artifact = FileArtifact.model_validate_json(text)
    except ValueError as error:
        print(f"  FAIL {args.model}: not a valid FileArtifact ({str(error)[:200]}): {text[:200]!r}")
        return 1
    print(f"  OK {args.model}: valid FileArtifact, {len(artifact.components)} components, "
          f"finish={choice['finish_reason']}, {time.time() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
