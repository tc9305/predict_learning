"""HW3 Problem 1 checks: does the SOM result depend on the random initial centers?

Run from HW3/:  ..\\.venv\\Scripts\\python -m practice.p1_checks
Trains the same batch SOM with seeds 0..19 and reports, for each seed:
  - number of empty units
  - whether each language group is "connected": the units holding its members can be
    linked through units that share a side or a corner (8-neighbourhood)
  - whether Hungarian is connected to Finnish/Estonian in the same sense
"""
from collections import Counter

from practice.p1_mine import GROUPS, KNOTS, load_data, print_map, train_som

N_SEEDS = 20


def connected(win, idx, members, knots=KNOTS):
    """True if the units of `members` form one group under the 8-neighbourhood on the map."""
    cells = {(win[idx[m]] // knots, win[idx[m]] % knots) for m in members}
    start = next(iter(cells))
    seen, stack = {start}, [start]
    while stack:
        r, c = stack.pop()
        for q in cells:
            if q not in seen and max(abs(q[0] - r), abs(q[1] - c)) <= 1:
                seen.add(q)
                stack.append(q)
    return len(seen) == len(cells)


def partition(langs, win):
    """Which languages share a unit; ignores where on the map the unit is (rotation/reflection free)."""
    return frozenset(frozenset(l for l, w in zip(langs, win) if w == u) for u in set(win))


if __name__ == "__main__":
    langs, X = load_data()
    idx = {l: i for i, l in enumerate(langs)}
    main_groups = ["Slavic", "Romance", "Germanic", "Finnic"]
    hung_finnic = ["Hungarian", "Finnish", "Estonian"]

    empties, partitions = [], Counter()
    ok_count = {g: 0 for g in main_groups}
    all_ok, hung_ok = 0, 0
    print(f"seed  empty  " + "  ".join(f"{g:8s}" for g in main_groups) + "  all4  Hung~Finnic")
    for seed in range(N_SEEDS):
        _, win = train_som(X, seed=seed)
        empty = KNOTS * KNOTS - len(set(win))
        empties.append(empty)
        partitions[partition(langs, win)] += 1
        flags = {g: connected(win, idx, GROUPS[g]) for g in main_groups}
        for g in main_groups:
            ok_count[g] += flags[g]
        all_ok += all(flags.values())
        h = connected(win, idx, hung_finnic)
        hung_ok += h
        print(f"{seed:4d}  {empty:5d}  " + "  ".join(f"{str(flags[g]):8s}" for g in main_groups)
              + f"  {str(all(flags.values())):5s} {h}")

    print(f"\nsummary over {N_SEEDS} seeds")
    for g in main_groups:
        print(f"  {g:9s} connected: {ok_count[g]}/{N_SEEDS}")
    print(f"  all 4 groups connected: {all_ok}/{N_SEEDS}")
    print(f"  Hungarian connected to Finnish/Estonian: {hung_ok}/{N_SEEDS}")
    print(f"  empty units: {dict(sorted(Counter(empties).items()))}")
    print(f"  distinct partitions (who shares a unit): {len(partitions)}; "
          f"most common appears {max(partitions.values())} times")

    for seed in [s for s in range(N_SEEDS)]:
        _, win = train_som(X, seed=seed)
        flags = [connected(win, idx, GROUPS[g]) for g in main_groups]
        if not all(flags):
            print(f"\nmap for seed {seed} (a group is split):")
            print_map(langs, win)
