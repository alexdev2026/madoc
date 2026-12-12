"""Why did Baseline 1 fail on the sample, and is MADoc-D near its timeouts?

    python3 scripts/team/diagnose_sample.py      (reads only; safe during a run)

1. Baseline 1 rejection reasons (journals), and a component-by-component
   comparison with their Mac run (both usable / only Mac / only here / neither).
2. For the components compare_with_mac.py replayed one at a time: is the
   reply in the full run (4 requests at once) the same as the one-at-a-time reply?
3. MADoc-D: attempt outcomes, errors, and the longest single model calls
   (their client gives up after 600 s).
"""
import collections
import glob
import json
import sqlite3


def ro(path):
    # A normal connection (read-only mode cannot open a finished WAL journal);
    # this script only reads, which is safe while a run is writing.
    return sqlite3.connect(path, timeout=30)


def journals(system):
    for f in sorted(glob.glob(f"work/runs/sample/*/{system}.sqlite")):
        yield f.split("/")[-2], ro(f)


print("== 1. Baseline 1: rejection reasons")
errors, here_ok = collections.Counter(), set()
for repo, c in journals("baseline_1"):
    for (e,) in c.execute("select error from attempts where error is not null"):
        errors[e.split(": ", 1)[-1][:90]] += 1
    here_ok |= {r[0] for r in c.execute("select component_id from docstrings")}
for e, n in errors.most_common(8):
    print(f"  {n:4} x {e}")
mac = {cid: doc is not None for cid, doc in ro("work/team.db").execute(
    "select component_id, docstring from generated_docstrings where run_id = 'baseline_1_gemma-4-e2b_sample'")}
cross = collections.Counter((m, cid in here_ok) for cid, m in mac.items())
print(f"  both usable {cross[(True, True)]}, only Mac {cross[(True, False)]}, "
      f"only here {cross[(False, True)]}, neither {cross[(False, False)]}")

print("== 2. Same component: full run (parallel) vs one at a time")
calls = {}
for f in glob.glob("work/runs/sample/*/calls/baseline_1.jsonl"):
    for line in open(f):
        c = json.loads(line)
        if c.get("response") is not None:
            calls[c["orchestrator_task"].removeprefix("writer:")] = c["response"]
try:
    rows = [json.loads(line) for line in open("work/compare_with_mac.jsonl")]
except FileNotFoundError:
    rows = []
same = sum(1 for r in rows if calls.get(r["component_id"], "").strip() == (r["here_response"] or "").strip())
print(f"  {same} of {len(rows)} replies identical; one-at-a-time usable "
      f"{sum(r['here_error'] is None for r in rows)}, full run usable {sum(r['component_id'] in here_ok for r in rows)}")

print("== 3. MADoc-D: attempts and longest calls")
outcomes, merr = collections.Counter(), collections.Counter()
for repo, c in journals("madoc_d"):
    for o, e in c.execute("select outcome, error from attempts"):
        outcomes[o] += 1
        if e:
            merr[e[:90]] += 1
print("  outcomes:", dict(outcomes))
for e, n in merr.most_common(5):
    print(f"  {n:4} x {e}")
secs = []
for f in glob.glob("work/runs/sample/*/calls/madoc_d.jsonl"):
    for line in open(f):
        c = json.loads(line)
        if c.get("seconds"):
            secs.append((c["seconds"], c["role"], c.get("output_tokens")))
secs.sort(reverse=True)
if secs:
    print(f"  {len(secs)} calls; longest: " + ", ".join(f"{s:.0f}s ({r}, {o} out)" for s, r, o in secs[:5]))
    print(f"  calls over 400 s: {sum(s > 400 for s, _, _ in secs)}; median {secs[len(secs) // 2][0]:.0f}s")
