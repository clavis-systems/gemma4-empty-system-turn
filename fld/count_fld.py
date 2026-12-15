"""Counts the answers of ask_fld.py and prints the numbers of the section on the problems of Ling et al.

    python count_fld.py answers.jsonl [PATH/FLD_gemma-4-E4B-it.json from their repository]
"""
import json, math, pathlib, random, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from read_fld import AT_THE_END, read


def interval(pairs, rounds=10000):
    """Mean difference in percentage points (first minus second) and 95% interval, resampling the problems."""
    d = [a - b for a, b in pairs]
    rng = random.Random(14122026)
    means = sorted(sum(rng.choices(d, k=len(d))) / len(d) * 100 for _ in range(rounds))
    return sum(d) / len(d) * 100, means[int(rounds * .025)], means[int(rounds * .975) - 1]


def mcnemar(pairs):
    up, down = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
    n = up + down
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(up, down) + 1)) / 2 ** n) if n else 1.0
    return up, down, p


def wilson(k, n):
    p, z = k / n, 1.96
    c, r = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / (1 + z * z / n) * 100, (c + r) / (1 + z * z / n) * 100


def load(path):
    t = {}
    for x in map(json.loads, open(path, encoding="utf-8")):
        r, source = read(x["answer"])
        assert (x["set"], x["id"], x["condition"]) not in t, "answer twice"
        t[x["set"], x["id"], x["condition"]] = {**x, "read": r, "source": source, "unknown_final": r == "Unknown" and source in AT_THE_END,
                                                "unknown_anywhere": r == "Unknown", "right": r == x["gold"]}
    return t


def table(t, name, conditions):
    ids = sorted({i for s, i, _ in t if s == name})
    ids = [i for i in ids if all((name, i, c) in t for c in conditions)]
    print(f"\n== {name}: {len(ids)} problems with an answer in every condition")
    if not ids:
        return ids
    for c in conditions:
        v = [t[name, i, c] for i in ids]
        n, s = len(v), sum(x["unknown_final"] for x in v)
        lo, hi = wilson(s, n)
        anywhere, right = sum(x["unknown_anywhere"] for x in v), sum(x["right"] for x in v)
        print(f"{c:24} Unknown as final answer {s:3} ({s / n:.1%}, {lo:.1f}-{hi:.1f}) | Unknown anywhere {anywhere:3} ({anywhere / n:.1%})"
              f" | right {right:3} ({right / n:.1%}) | wrong {sum(x['read'] in ('True', 'False') and not x['right'] for x in v)}"
              f" | unreadable {sum(x['read'] is None for x in v)} | cut at the limit {sum(x['done_reason'] == 'length' for x in v)}"
              f" | tokens {sum(x['tokens'] for x in v) / n:.0f}")
    return ids


def compare(t, name, ids, other, measure):
    pairs = [(int(t[name, i, "none"][measure]), int(t[name, i, other][measure])) for i in ids]
    d, lo, hi = interval(pairs)
    up, down, p = mcnemar(pairs)
    print(f"{measure:16} none - {other:22}: {d:+.1f} points [{lo:+.1f}, {hi:+.1f}] | only with none {up}, only with {other} {down}, p = {p:.4f}")
    return d, lo, hi


def main():
    t = load(sys.argv[1])
    conditions = ("none", "empty", "sys_helpful_assistant")
    ids = table(t, "FLD", conditions)
    if ids:
        results = {}
        for other in conditions[1:]:
            for measure in ("unknown_final", "unknown_anywhere", "right"):
                results[other, measure] = compare(t, "FLD", ids, other, measure)
            gone = [i for i in ids if t["FLD", i, "none"]["unknown_final"] and not t["FLD", i, other]["unknown_final"]]
            print(f"  of the {len(gone)} Unknown that are gone with {other}: right {sum(t['FLD', i, other]['right'] for i in gone)},"
                  f" wrong {sum(t['FLD', i, other]['read'] in ('True', 'False') and not t['FLD', i, other]['right'] for i in gone)}")
        d, lo, hi = results["empty", "unknown_final"]
        verdict = "HELPS HERE TOO" if d >= 10 and lo > 0 else "DOESN'T HELP" if d < 5 or lo <= 0 else "IN BETWEEN"
        print("VERDICT OF THE RULE WRITTEN BEFORE THE DATA:", verdict if len(ids) >= 300 else f"only {len(ids)} complete problems, too few")
    ids2 = table(t, "FLD_unknown", ("none", "empty"))
    if ids2:
        for measure in ("unknown_final", "unknown_anywhere"):
            compare(t, "FLD_unknown", ids2, "empty", measure)
    if len(sys.argv) > 2 and ids:
        theirs = {x["id"]: x for x in json.load(open(sys.argv[2], encoding="utf-8"))["per_sample"]}
        r = {i: read(theirs[i]["raw_s2"]) for i in ids}
        gold = {i: {0: "True", 1: "False"}[int(theirs[i]["answer_idx"])] for i in ids}
        final = {i: r[i][0] == "Unknown" and r[i][1] in AT_THE_END for i in ids}
        print(f"\nTheir answers (original weights, no system message), same {len(ids)} problems: Unknown as final answer {sum(final.values())}"
              f" ({sum(final.values()) / len(ids):.1%}) | Unknown anywhere {sum(r[i][0] == 'Unknown' for i in ids)} | right {sum(r[i][0] == gold[i] for i in ids)}")
        print(f"against the 4-bit file with no system message: Unknown as final answer in both {sum(final[i] and t['FLD', i, 'none']['unknown_final'] for i in ids)},"
              f" same yes or no {sum(final[i] == t['FLD', i, 'none']['unknown_final'] for i in ids)} of {len(ids)}")
    print(f"longest prompt: {max(x['prompt_tokens'] for x in t.values())} tokens")


if __name__ == "__main__":
    main()
