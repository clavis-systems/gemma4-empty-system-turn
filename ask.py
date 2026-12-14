"""Ask the questions again on your own computer and count the answers with the same rule as score.py.

    python ask.py none empty direct              the 509 founding years, three ways (about 1500 short answers)
    python ask.py none raw_banana --set famous   only the 196 famous names

The conditions are the ones in data/conditions.json. The answers are added to my_answers.jsonl, so data/ stays as it
is. Needs only Python 3 and Ollama running on this computer, with `ollama pull gemma4:e4b-it-qat`.
"""
import argparse
import collections
import json
import urllib.request
import zlib

from score import YEAR, judge, load


def ask(model, condition, question, seed):
    options = {"temperature": 0, "seed": seed, "num_predict": 60, "num_ctx": 2048, **condition.get("options", {})}
    body = {"model": model, "stream": False, "options": options}
    if "raw_prompt" in condition:
        path = "generate"
        body.update(prompt=condition["raw_prompt"].replace("{}", question), raw=True)
    else:
        path = "chat"
        think = condition.get("think", False)
        body.update(messages=[{**m, "content": m["content"].replace("{}", question)} for m in condition["messages"]], think=think)
    request = urllib.request.Request(f"http://127.0.0.1:11434/api/{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        x = json.load(reply)
    text = x["response"].rpartition("<channel|>")[2] if path == "generate" else x["message"]["content"]  # after the thinking, if any
    return " ".join(text.split()), x.get("eval_count")


def seed_for(name, question):
    """1 at temperature 0. At temperature 1 every question has its own seed in each run (t1_none_2 is run 2), always the same."""
    return zlib.crc32(f"{question}|{name[-1]}".encode()) & 0x7FFFFFFF if name.startswith("t1_") else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("conditions", nargs="+")
    p.add_argument("--set", nargs="+", default=["famous", "new"], help="famous, new, 'other dates', invented")
    p.add_argument("--model", default="gemma4:e4b-it-qat")
    p.add_argument("--limit", type=int, help="only the first N questions")
    a = p.parse_args()
    conditions = load("conditions.json")
    for c in a.conditions:
        if c not in conditions:
            p.error(f"no condition called {c}; they are: {', '.join(conditions)}")
    questions = [q for q in load("questions.json") if q["set"] in a.set][:a.limit]
    with open("my_answers.jsonl", "a", encoding="utf-8") as out:
        for c in a.conditions:
            count = collections.Counter()
            for q in questions:
                answer, tokens = ask(a.model, conditions[c], q["question"], seed_for(c, q["question"]))
                out.write(json.dumps({"model": a.model, "id": q["id"], "condition": c, "answer": answer, "tokens": tokens}, ensure_ascii=False) + "\n")
                out.flush()
                if q["set"] == "invented":
                    count["with a year" if YEAR.search(answer) else "without a year"] += 1
                else:
                    count[judge(answer, q["year"])] += 1
            print(f"{c:24} {len(questions)} questions |", ", ".join(f"{v} {n}" for v, n in sorted(count.items())))


if __name__ == "__main__":
    main()
