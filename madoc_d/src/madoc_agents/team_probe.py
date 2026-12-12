"""Check that the loaded models read long prompts whole, alone and in parallel.

    python -m madoc_agents.team_probe --team-repo work/team [--tokens 30000 90000] [--parallel 4]

For each role's model: send prompts of about N tokens (counted with their
tokenizer, as their AgentCaller does) and compare the server's reported
``prompt_tokens``. A server that silently truncates (Ollama did) or splits
its context across parallel slots (possible with llama.cpp) shows up as a
reported count far below the expected one, or as a context error for a prompt
that should fit. Then sends ``--parallel`` such prompts at once.

Exit status 0 only if every probe was read whole (within 10% plus the chat
template) or rejected as too long when it should not fit.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--team-repo", required=True)
    ap.add_argument("--database", default="work/team.db", help="a copy of their database (not theirs)")
    ap.add_argument("--roles", nargs="*", default=["worker", "writer", "reducer"])
    ap.add_argument("--tokens", nargs="*", type=int, default=[2000, 30000, 100000])
    ap.add_argument("--parallel", type=int, default=4, help="concurrent probes at the middle size")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(args.team_repo).resolve()))
    from llm.client import ContextLimitError, ModelError, ModelSettings
    from llm.models import Role, count_message_tokens

    from madoc_agents.team import runtime

    rt = runtime(database=args.database, calls_log=None)
    words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma "

    def probe(role: Role, target: int) -> tuple[bool, str]:
        profile = rt.profiles[role]
        text = words * max(1, target // len(words.split()))
        messages = [{"role": "user", "content": f"Count nothing. Reply OK.\n{text}"}]
        expected = count_message_tokens(profile, messages)
        fits = expected + 8 <= profile.context_length
        try:
            r = rt.caller.client.generate(messages, ModelSettings(model=profile.identifier, max_tokens=8))
        except ContextLimitError as e:
            return (not fits), f"{profile.identifier}: ~{expected} tokens rejected as too long ({e})"[:300]
        except ModelError as e:
            return False, f"{profile.identifier}: ~{expected} tokens -> error {e}"[:300]
        whole = abs(r.input_tokens - expected) <= 0.10 * expected + 64
        verdict = ("read whole" if whole else "TRUNCATED" if r.input_tokens < expected
                   else "MISCOUNTED: is the tokenizer the model's own?")
        return whole and fits, (f"{profile.identifier}: expected ~{expected}, server read {r.input_tokens} "
                                f"({verdict}; {r.seconds:.1f}s)")

    roles = [{"worker": Role.WORKER, "writer": Role.WRITER, "reducer": Role.REDUCER}[r] for r in args.roles]
    ok = True
    for role in roles:
        for n in args.tokens:
            good, line = probe(role, n)
            ok &= good
            print(("OK   " if good else "FAIL ") + line, flush=True)
        if args.parallel > 1:
            n = sorted(args.tokens)[len(args.tokens) // 2]
            with ThreadPoolExecutor(args.parallel) as pool:
                results = list(pool.map(lambda _: probe(role, n), range(args.parallel)))
            for good, line in results:
                ok &= good
                print(("OK   " if good else "FAIL ") + f"[{args.parallel} at once] " + line, flush=True)
    print("all probes read whole" if ok else "SOME PROBES FAILED: fix the model loading before running")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
