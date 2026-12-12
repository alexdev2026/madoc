"""Same requests, two machines: replays the teammates' Baseline 1 requests for
some sample components on this server, and compares each reply with the one
their Mac (MLX) run saved in the database (run baseline_1_gemma-4-e2b_sample).

    . scripts/team/env.sh && .venv-team/bin/python scripts/team/compare_with_mac.py [REPO ...] [--limit N]
        [--only-mac-better] [--model IDENTIFIER] [--out FILE]

--only-mac-better: instead of whole repositories, the components that were
usable in their Mac run but failed in this node's Baseline 1 sample run.
--ids FILE: the components listed in FILE (one ID per line), e.g. the
only-mac-better list written on the node, to replay it on another machine.
--model: send to another loaded model (e.g. a Q8_0 copy of the writer loaded
as gemma-4-e2b-q8) instead of the writer's identifier.

Default: the code2flow and MemGPT components of the sample (20). Prints, per
component, the prompt tokens on each machine (a different chat template shows
as a steady difference), whether each reply is usable (their read_response),
and whether the two replies are identical. Writes all replies to
work/compare_with_mac.jsonl.
"""

import argparse
import json
import sqlite3
import sys

sys.path.insert(0, "work/team")
from llm.client import ModelSettings  # noqa: E402
from llm.models import Role  # noqa: E402
from writer.messages import create_messages  # noqa: E402
from writer.prompt import SYSTEM_PROMPT  # noqa: E402
from writer.response import read_response  # noqa: E402

from madoc_agents.team import runtime  # noqa: E402

MAC_RUN = "baseline_1_gemma-4-e2b_sample"

ap = argparse.ArgumentParser()
ap.add_argument("repos", nargs="*", default=["code2flow", "MemGPT"])
ap.add_argument("--limit", type=int, default=0, help="at most N components (0: all of the repos')")
ap.add_argument("--only-mac-better", action="store_true")
ap.add_argument("--ids", default=None, help="file with one component ID per line")
ap.add_argument("--write-ids", default=None, help="write the chosen component IDs to this file and stop")
ap.add_argument("--model", default=None)
ap.add_argument("--out", default="work/compare_with_mac.jsonl")
args = ap.parse_args()

sample = json.load(open("work/team/experiments/sample_components.json"))
ids = [cid for repo in args.repos for cid in sample[repo]]
if args.only_mac_better:
    import glob
    here_ok = set()
    for f in glob.glob("work/runs/sample/*/baseline_1.sqlite"):
        here_ok |= {r[0] for r in sqlite3.connect(f, timeout=30).execute("select component_id from docstrings")}
    all_ids = [cid for items in sample.values() for cid in items]
    ids = [cid for cid in all_ids if cid not in here_ok]
if args.ids:
    ids = [line.strip() for line in open(args.ids) if line.strip()]
if args.limit:
    ids = ids[: args.limit]
db = sqlite3.connect("work/team.db", timeout=30)
if args.write_ids:
    keep = [cid for cid in ids if (row := db.execute(
        "select docstring from generated_docstrings where run_id = ? and component_id = ?", (MAC_RUN, cid)).fetchone())
        and (row[0] is not None or not args.only_mac_better)]
    open(args.write_ids, "w").write("".join(cid + "\n" for cid in keep))
    print(f"wrote {len(keep)} component IDs to {args.write_ids}")
    sys.exit(0)
rt = runtime(database="work/team.db", calls_log=None)
model = args.model or rt.profiles[Role.WRITER].identifier

rows, out = [], open(args.out, "w")
print(f"{'component':58} {'tokens mac/here':>16}  mac      here     same")
for cid in ids:
    mac = db.execute("select response, docstring, error, input_tokens from generated_docstrings "
                     "where run_id = ? and component_id = ?", (MAC_RUN, cid)).fetchone()
    if mac is None or (args.only_mac_better and mac[1] is None):
        continue
    _, meta = rt.file(cid.rpartition("::")[0])
    comp = next(c for c in meta.components if c.component_id == cid)
    msgs = create_messages(SYSTEM_PROMPT, comp, rt.db().get_component_source(cid))
    r = rt.caller.client.generate(msgs, ModelSettings(model=model))
    doc, err = read_response(r.text, r.finish_reason)
    mac_ok, here_ok = mac[1] is not None, doc is not None
    same = (mac[0] or "").strip() == r.text.strip()
    rows.append((mac[3] or 0, r.input_tokens, mac_ok, here_ok, same))
    print(f"{cid.split('::', 1)[1][-58:]:58} {mac[3]:>7}/{r.input_tokens:<8}  "
          f"{'ok' if mac_ok else 'REJECT':8} {'ok' if here_ok else 'REJECT':8} {'yes' if same else 'no'}", flush=True)
    out.write(json.dumps({"component_id": cid, "mac_response": mac[0], "mac_error": mac[2],
                          "here_response": r.text, "here_error": err, "mac_tokens": mac[3],
                          "here_tokens": r.input_tokens}) + "\n")
n = len(rows)
print(f"\n{n} components. usable: mac {sum(r[2] for r in rows)}/{n}, here {sum(r[3] for r in rows)}/{n}; "
      f"identical replies {sum(r[4] for r in rows)}/{n}; "
      f"prompt tokens here minus mac: {sum(r[1] - r[0] for r in rows) / max(n, 1):+.1f} on average")
