"""Count the answers of the run on the word "system" and the special marks, and print its table. Needs only Python 3
and score.py in the same folder.

    python word_or_marks.py

On 16 December 2026 I asked the 509 founding years again, one request at a time: Ollama 0.32.13, gemma4:e4b-it-qat,
temperature 0, seed 1, at most 60 tokens, thinking off. The model got the raw text in PROMPTS (Ollama's /api/generate
with "raw": true), with the question in place of {}. In Ollama 0.32.13 the written marks become the special tokens, so
in the two "as_text" ways a zero-width space (U+200B) inside each mark keeps it plain text. The seven ways of each
question went in a shuffled order, and data/word_or_marks.jsonl keeps the order of the run. "first_try" marks the 100
questions of a first, smaller run, done before I wrote down the rules for this one.
"""
import random

from score import judge, load, share

ZW = "\u200b"
USER = "<|turn>user\n{}<turn|>\n<|turn>model\n"
PROMPTS = {
    "none": "<bos>" + USER,
    "empty": "<bos><|turn>system\n<turn|>\n" + USER,
    "banana": "<bos><|turn>banana\n<turn|>\n" + USER,
    "system_as_text": "<bos><|" + ZW + "turn>system\n<turn" + ZW + "|>\n" + USER,
    "banana_as_text": "<bos><|" + ZW + "turn>banana\n<turn" + ZW + "|>\n" + USER,
    "direct": "<bos><|turn>user\nAnswer factual questions directly and concisely.\n\n{}<turn|>\n<|turn>model\n",
    "none_again": "<bos>" + USER,
}


def paired(a, b):
    """Points of a minus points of b on the same dates, with a 95% paired bootstrap interval."""
    rng = random.Random(1)
    n = len(a)
    d = []
    for _ in range(10000):
        s = rng.choices(range(n), k=n)
        d.append(100 * sum(a[j] - b[j] for j in s) / n)
    d.sort()
    return f"{100 * (sum(a) - sum(b)) / n:+5.1f} ({d[250]:+.1f} to {d[9749]:+.1f})"


def main():
    year = {q["id"]: q["year"] for q in load("questions.json")}
    rows = load("word_or_marks.jsonl")
    ids = list(dict.fromkeys(r["id"] for r in rows))  # the order of the run
    first = {r["id"] for r in rows if r["first_try"]}
    verdict = {}
    for r in rows:
        verdict.setdefault(r["condition"], {})[r["id"]] = judge(r["answer"], year[r["id"]])
    assert sorted(verdict) == sorted(PROMPTS) and all(len(v) == len(ids) for v in verdict.values())
    known = [i for i in ids if verdict["direct"][i] == "right"]

    def silent(condition, which):
        return [verdict[condition][i] == "silent" for i in which]

    print(f"Silent on the {len(known)} dates the model knows, of {len(ids)} questions")
    for c in ("none", "empty", "banana", "system_as_text", "banana_as_text", "none_again"):
        print(f"  {c:15} {share(silent(c, known))}")
    print("\nPoints of silence, paired on the same dates")
    later = [i for i in known if i not in first]
    for name, which in (("all known dates", known), (f"the {len(later)} known dates not in the first try", later)):
        def d(a, b):
            return paired(silent(a, which), silent(b, which))
        print(f"  {name}:")
        print(f"    the word,  banana_as_text minus system_as_text  {d('banana_as_text', 'system_as_text')}")
        print(f"    the marks, banana_as_text minus banana          {d('banana_as_text', 'banana')}")
        print(f"    as text,   none minus banana_as_text            {d('none', 'banana_as_text')}")
    moved = sum(verdict["none"][i] != verdict["none_again"][i] for i in ids)
    print(f"\nnone and none_again, the same prompt twice: a different verdict on {moved} of {len(ids)} questions")


if __name__ == "__main__":
    main()
