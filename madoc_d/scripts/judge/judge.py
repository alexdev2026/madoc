"""Run the LLM judge over the candidate docstrings, blinded, one request per docstring.

    python scripts/judge/judge.py prepare INPUTS RUN_DIR --model MODEL [--components IDS.txt]
                                          [--candidates LABEL ...] [--limit N] [--seed S]
                                          [--thinking off|adaptive] [--effort E]
    python scripts/judge/judge.py estimate RUN_DIR            # offline: projected tokens and cost
    python scripts/judge/judge.py run RUN_DIR --mode sync|batch [--max N] --yes
    python scripts/judge/judge.py cost RUN_DIR [--project N]  # measured tokens and cost so far

prepare writes, in RUN_DIR:
  config.json     model and request settings
  requests.jsonl  {"custom_id", "params"}: exactly what is sent (no system names anywhere)
  key.jsonl       custom_id -> component_id, candidate (the un-blinding key; never sent)
  Unusable candidates (no docstring) are in key.jsonl with "usable": false and are not sent:
  they score the minimum, 1, on every criterion (analysis does that).

run is resumable: replies.jsonl gets one raw record per reply (usage, stop reason, text, parsed
JSON or error); requests with a parsed reply are never sent again. In batch mode the batch IDs
are kept in batches.json, and running again collects them. Nothing is sent without --yes.

Needs the `anthropic` package only for `run` (imported there); everything else is standard library.
"""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt import RUBRIC, render_request, reply_schema  # noqa: E402

# USD per million tokens (Claude API, checked 5 Dec 2026): input, output, cache write (5 min), cache read.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
}
BATCH_DISCOUNT = 0.5
CHARS_PER_TOKEN = 3.0
ASSUMED_OUTPUT_TOKENS = 600  # for the offline estimate only; `cost` uses measured values


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rubric_fingerprint() -> str:
    """Runs are only comparable if they used the same rubric and reply format."""
    text = RUBRIC + json.dumps([reply_schema(True), reply_schema(False)], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def thinking_param(model: str, thinking: str) -> dict:
    if thinking == "adaptive":
        return {"type": "adaptive"}
    # Off: Claude Sonnet 5.5 rejects "disabled" and turns thinking off with "between_tools".
    return {"type": "between_tools"} if model.startswith("claude-sonnet-5-5") else {"type": "disabled"}


def build_params(item: dict, docstring: str, config: dict) -> dict:
    code, grade = render_request(item, docstring)
    output_config = {"format": {"type": "json_schema", "schema": reply_schema(item["uses_other_files"])}}
    if config.get("effort"):
        output_config["effort"] = config["effort"]
    return {
        "model": config["model"],
        "max_tokens": config["max_tokens"],
        "system": [{"type": "text", "text": RUBRIC, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": [
            # The code is the same for every candidate of a component: cache it.
            {"type": "text", "text": code, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": grade},
        ]}],
        "thinking": thinking_param(config["model"], config["thinking"]),
        "output_config": output_config,
    }


def prepare(args) -> int:
    run_dir = Path(args.run_dir)
    if (run_dir / "requests.jsonl").exists():
        print(f"{run_dir} is already prepared; use a new RUN_DIR.")
        return 1
    items = read_jsonl(Path(args.inputs))
    if args.components:
        wanted = [line.strip() for line in Path(args.components).open() if line.strip()]
        by_id = {item["component_id"]: item for item in items}
        items = [by_id[cid] for cid in wanted]
    rng = random.Random(args.seed)
    rng.shuffle(items)
    if args.limit:
        items = items[:args.limit]
    config = {"model": args.model, "thinking": args.thinking, "effort": args.effort,
              "max_tokens": 8000 if args.thinking == "adaptive" else 2000, "seed": args.seed,
              "inputs": str(args.inputs), "components": len(items), "candidates": args.candidates,
              "rubric": rubric_fingerprint()}

    requests, key, n = [], [], 0
    for item in items:  # components stay together so the shared code can be cached
        labels = sorted(label for label in item["candidates"] if not args.candidates or label in args.candidates)
        rng.shuffle(labels)
        for label in labels:
            n += 1
            custom_id = f"j{n:05d}"
            candidate = item["candidates"][label]
            usable = bool(candidate["docstring"])
            key.append({"custom_id": custom_id, "component_id": item["component_id"], "candidate": label,
                        "usable": usable, "error": candidate["error"],
                        "words": len(candidate["docstring"].split()) if usable else None,
                        "uses_other_files": item["uses_other_files"]})
            if usable:
                requests.append({"custom_id": custom_id, "params": build_params(item, candidate["docstring"], config)})

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    append_jsonl(run_dir / "requests.jsonl", requests)
    append_jsonl(run_dir / "key.jsonl", key)
    print(f"{len(items)} components, {len(key)} candidates, {len(requests)} requests "
          f"({len(key) - len(requests)} unusable, not sent) -> {run_dir}")
    return estimate(args)


def request_chars(params: dict) -> int:
    texts = [block["text"] for block in params["system"]]
    texts += [block["text"] for m in params["messages"] for block in m["content"]]
    return sum(len(t) for t in texts) + len(json.dumps(params["output_config"]))


def estimate(args) -> int:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    requests = read_jsonl(run_dir / "requests.jsonl")
    tokens_in = sum(request_chars(r["params"]) for r in requests) / CHARS_PER_TOKEN
    tokens_out = len(requests) * ASSUMED_OUTPUT_TOKENS
    p_in, p_out, _, _ = PRICES[config["model"]]
    full = (tokens_in * p_in + tokens_out * p_out) / 1e6
    print(f"estimate (no caching, {CHARS_PER_TOKEN} chars/token, {ASSUMED_OUTPUT_TOKENS} output tokens each): "
          f"{len(requests)} requests, {tokens_in / 1e6:.2f} M in, {tokens_out / 1e6:.2f} M out; "
          f"${full:.2f} standard, ${full * BATCH_DISCOUNT:.2f} batch")
    return 0


def record(custom_id: str, message: dict | None, mode: str, error: str | None = None, batch_id: str | None = None) -> dict:
    row = {"custom_id": custom_id, "mode": mode, "batch_id": batch_id, "time": time.time(),
           "model": None, "stop_reason": None, "usage": None, "text": None, "parsed": None, "error": error}
    if message is not None:
        row["model"] = message.get("model")
        row["stop_reason"] = message.get("stop_reason")
        row["usage"] = message.get("usage")
        row["request_id"] = message.get("_request_id")
        row["text"] = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
        if row["stop_reason"] != "end_turn":
            row["error"] = f"stop_reason {row['stop_reason']}"
        else:
            try:
                row["parsed"] = json.loads(row["text"])
            except json.JSONDecodeError as e:
                row["error"] = f"invalid JSON: {e}"
    return row


def done_ids(run_dir: Path) -> set[str]:
    return {r["custom_id"] for r in read_jsonl(run_dir / "replies.jsonl") if r["parsed"] is not None}


def make_client():
    import anthropic  # only needed to send
    return anthropic.Anthropic()


def to_dict(message) -> dict:
    data = message.to_dict() if hasattr(message, "to_dict") else dict(message)
    if getattr(message, "_request_id", None):
        data["_request_id"] = message._request_id
    return data


def run(args, client=None) -> int:
    run_dir = Path(args.run_dir)
    requests = read_jsonl(run_dir / "requests.jsonl")
    batches = json.loads((run_dir / "batches.json").read_text()) if (run_dir / "batches.json").exists() else []
    if not args.yes:
        print("Refusing to send without --yes (this spends money). Run `estimate` or `cost` first.")
        return 1
    client = client or make_client()

    if args.mode == "batch":
        collect_batches(run_dir, batches, client, wait=args.wait)
    done = done_ids(run_dir)
    in_flight = {cid for b in batches if not b.get("collected") for cid in b["custom_ids"]}
    pending = [r for r in requests if r["custom_id"] not in done and r["custom_id"] not in in_flight]
    if args.max:
        pending = pending[:args.max]
    print(f"{len(done)} done, {len(in_flight)} in an open batch, sending {len(pending)}")
    if not pending:
        return 0

    if args.mode == "sync":
        for r in pending:
            try:
                message = to_dict(client.messages.create(**r["params"]))
                row = record(r["custom_id"], message, "sync")
            except Exception as e:  # an API error is recorded; the request stays pending
                row = record(r["custom_id"], None, "sync", error=f"{type(e).__name__}: {e}")
            append_jsonl(run_dir / "replies.jsonl", [row])
            print(f"  {r['custom_id']}: {row['error'] or 'ok'} {row['usage'] and _usage_line(row['usage'])}")
        return 0

    batch = client.messages.batches.create(requests=pending)
    batches.append({"id": batch.id, "custom_ids": [r["custom_id"] for r in pending], "collected": False})
    (run_dir / "batches.json").write_text(json.dumps(batches, indent=1) + "\n")
    print(f"submitted batch {batch.id} ({len(pending)} requests); run again to collect")
    if args.wait:
        collect_batches(run_dir, batches, client, wait=True)
    return 0


def collect_batches(run_dir: Path, batches: list[dict], client, wait: bool) -> None:
    for b in batches:
        if b.get("collected"):
            continue
        while True:
            status = client.messages.batches.retrieve(b["id"])
            if status.processing_status == "ended" or not wait:
                break
            print(f"  batch {b['id']}: {status.processing_status}; waiting 60 s")
            time.sleep(60)
        if status.processing_status != "ended":
            print(f"  batch {b['id']}: {status.processing_status}")
            continue
        rows = []
        for result in client.messages.batches.results(b["id"]):
            kind = result.result.type
            if kind == "succeeded":
                rows.append(record(result.custom_id, to_dict(result.result.message), "batch", batch_id=b["id"]))
            else:
                detail = getattr(getattr(result.result, "error", None), "error", None)
                rows.append(record(result.custom_id, None, "batch", error=f"{kind}: {detail}", batch_id=b["id"]))
        append_jsonl(run_dir / "replies.jsonl", rows)
        b["collected"] = True
        (run_dir / "batches.json").write_text(json.dumps(batches, indent=1) + "\n")
        print(f"  batch {b['id']}: collected {len(rows)} results")


def _usage_line(u: dict) -> str:
    return (f"in {u.get('input_tokens')} (+cache write {u.get('cache_creation_input_tokens') or 0}, "
            f"read {u.get('cache_read_input_tokens') or 0}), out {u.get('output_tokens')}")


def cost(args) -> int:
    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    replies = [r for r in read_jsonl(run_dir / "replies.jsonl") if r["usage"]]
    if not replies:
        print("no replies yet")
        return 1
    p_in, p_out, p_write, p_read = PRICES[config["model"]]
    totals = {"input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "output_tokens": 0}
    dollars = 0.0
    for r in replies:
        u = r["usage"]
        for k in totals:
            totals[k] += u.get(k) or 0
        d = ((u.get("input_tokens") or 0) * p_in + (u.get("cache_creation_input_tokens") or 0) * p_write
             + (u.get("cache_read_input_tokens") or 0) * p_read + (u.get("output_tokens") or 0) * p_out) / 1e6
        dollars += d * (BATCH_DISCOUNT if r["mode"] == "batch" else 1)
    n = len(replies)
    all_in = totals["input_tokens"] + totals["cache_creation_input_tokens"] + totals["cache_read_input_tokens"]
    print(f"{n} replies ({sum(1 for r in replies if r['parsed'] is None)} not parsed), model {config['model']}")
    print(f"  per reply: {all_in / n:.0f} input tokens (of which cache read {totals['cache_read_input_tokens'] / n:.0f}, "
          f"cache write {totals['cache_creation_input_tokens'] / n:.0f}), {totals['output_tokens'] / n:.0f} output tokens")
    print(f"  spent so far: ${dollars:.4f}")
    est_chars = sum(request_chars(r["params"]) for r in read_jsonl(run_dir / "requests.jsonl")
                    if r["custom_id"] in {x["custom_id"] for x in replies}) / n
    print(f"  measured chars per input token: {est_chars / (all_in / n):.2f} (estimate assumed {CHARS_PER_TOKEN})")
    for n_proj in args.project or []:
        no_cache = (all_in / n * p_in + totals["output_tokens"] / n * p_out) / 1e6 * n_proj
        print(f"  projected for {n_proj} requests: ${no_cache:.2f} standard, ${no_cache * BATCH_DISCOUNT:.2f} batch "
              f"(no caching assumed; caching would only lower it)")
    return 0


def main(argv: list[str], client=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("inputs")
    p.add_argument("run_dir")
    p.add_argument("--model", required=True, choices=sorted(PRICES))
    p.add_argument("--components", help="file with one component_id per line (e.g. the 60-component subset)")
    p.add_argument("--candidates", nargs="+", help="grade only these candidates (e.g. \"MADoc-R\" added later)")
    p.add_argument("--limit", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--thinking", choices=["off", "adaptive"], default="off")
    p.add_argument("--effort", choices=["low", "medium", "high"])
    p = sub.add_parser("estimate")
    p.add_argument("run_dir")
    p = sub.add_parser("run")
    p.add_argument("run_dir")
    p.add_argument("--mode", choices=["sync", "batch"], required=True)
    p.add_argument("--max", type=int, help="send at most N requests")
    p.add_argument("--wait", action="store_true", help="batch: poll until it ends")
    p.add_argument("--yes", action="store_true", help="really send (costs money)")
    p = sub.add_parser("cost")
    p.add_argument("run_dir")
    p.add_argument("--project", type=int, nargs="*")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args, client)
    return {"prepare": prepare, "estimate": estimate, "cost": cost}[args.command](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
