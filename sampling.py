"""Count the answers of the run at temperature 1 on all 509 questions, and print its numbers. Needs only Python 3,
and score.py and word_or_marks.py in the same folder.

    python sampling.py

On 16 December 2026 I asked the 509 founding years once more, one request at a time, in two ways, "none" and "empty",
with the raw texts of word_or_marks.py: Ollama 0.32.13, gemma4:e4b-it-qat, temperature 1, top_k 64, top_p 0.95, at most
60 tokens. Every request had its own seed: 1000 plus "n", its place in the run, counting from 0. I did not turn thinking
on, but in one answer (F189 with the empty message) the model began a thought after the year, and the 60 tokens cut it.
The two ways of each question went in a shuffled order, and data/sampling.jsonl keeps the order of the run. The known
dates are the ones that the model got right with the "direct" line in the second run (data/second_run.jsonl). A first
try of this run stopped after 403 answers, when my computer went to sleep: those 403 answers are the same, word for
word, as the answers to the same requests here.
"""
from score import judge, load, share
from word_or_marks import paired


def main():
    year = {q["id"]: q["year"] for q in load("questions.json")}
    rows = load("sampling.jsonl")
    ids = list(dict.fromkeys(r["id"] for r in rows))  # the order of the run
    verdict = {}
    for r in rows:
        verdict.setdefault(r["condition"], {})[r["id"]] = judge(r["answer"], year[r["id"]])
    assert sorted(verdict) == ["empty", "none"] and all(len(v) == len(ids) for v in verdict.values())
    assert len(rows) == 2 * len(ids)
    direct = {r["id"]: judge(r["answer"], year[r["id"]]) for r in load("second_run.jsonl") if r["condition"] == "direct"}
    assert sorted(direct) == sorted(ids)
    known = [i for i in ids if direct[i] == "right"]

    def silent(condition):
        return [verdict[condition][i] == "silent" for i in known]

    print(f"Temperature 1, silent on the {len(known)} dates the model knows, of {len(ids)} questions")
    for c in ("none", "empty"):
        print(f"  {c:6} {share(silent(c))}")
    print(f"  none minus empty, points, paired on the same dates: {paired(silent('none'), silent('empty'))}")
    print(f"\nTemperature 1, all {len(ids)} questions")
    for c in ("none", "empty"):
        v = list(verdict[c].values())
        print(f"  {c:6} answered {len(v) - v.count('silent')}: right {v.count('right')}, wrong {v.count('wrong')};"
              f" silent {v.count('silent')}")


if __name__ == "__main__":
    main()
