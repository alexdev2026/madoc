"""Choose the components for the second judge: stratified by dependency use, repository, kind
and size; deterministic (no random numbers).

    python3 scripts/judge/select_subset.py INPUTS OUT.txt [--with-deps 40] [--without-deps 20]

Weighted toward targets that use code from other files (where repository awareness can be
graded), with targets that use none as a control. Within each group, each repository gets at
least min(2, available) components and the rest in proportion to its size; within a
repository, components are ordered by kind, then size, and picked at evenly spaced positions,
so kinds and sizes are spread.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def allocate(sizes: dict[str, int], total: int, minimum: int = 2) -> dict[str, int]:
    take = {k: min(minimum, n) for k, n in sizes.items()}
    left = total - sum(take.values())
    rest = {k: sizes[k] - take[k] for k in sizes}
    pool = sum(rest.values())
    if left <= 0 or pool == 0:
        return take
    shares = {k: left * rest[k] / pool for k in sizes}
    for k in sizes:
        take[k] += int(shares[k])
    # Largest remainder for what is left, ties by name.
    for k in sorted(sizes, key=lambda k: (-(shares[k] - int(shares[k])), k)):
        if sum(take.values()) >= total:
            break
        if take[k] < sizes[k]:
            take[k] += 1
    return take


def spread(items: list[dict], k: int) -> list[dict]:
    items = sorted(items, key=lambda i: (i["kind"], i["code_tokens_est"], i["component_id"]))
    n = len(items)
    return [items[int((j + 0.5) * n / k)] for j in range(k)]


def select(items: list[dict], with_deps: int, without_deps: int) -> list[dict]:
    chosen = []
    for uses, total in ((True, with_deps), (False, without_deps)):
        group = [i for i in items if i["uses_other_files"] == uses]
        by_repo: dict[str, list[dict]] = {}
        for i in group:
            by_repo.setdefault(i["repository"], []).append(i)
        counts = allocate({r: len(v) for r, v in by_repo.items()}, min(total, len(group)))
        for repo in sorted(by_repo):
            chosen += spread(by_repo[repo], counts[repo])
    return chosen


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs")
    parser.add_argument("out")
    parser.add_argument("--with-deps", type=int, default=40)
    parser.add_argument("--without-deps", type=int, default=20)
    args = parser.parse_args(argv)
    items = [json.loads(line) for line in open(args.inputs, encoding="utf-8")]
    chosen = select(items, args.with_deps, args.without_deps)
    Path(args.out).write_text("".join(i["component_id"] + "\n" for i in chosen))
    print(f"{len(chosen)} components -> {args.out}")
    print("  uses other files:", dict(Counter(i["uses_other_files"] for i in chosen)))
    print("  repository:", dict(sorted(Counter(i["repository"] for i in chosen).items())))
    print("  kind:", dict(sorted(Counter(i["kind"] for i in chosen).items())))
    sizes = sorted(i["code_lines"] for i in chosen)
    print(f"  code lines: min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]}")
    usable = Counter(label for i in chosen for label, c in i["candidates"].items() if c["docstring"])
    print("  usable candidates:", dict(sorted(usable.items())), "->", sum(usable.values()), "requests")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
