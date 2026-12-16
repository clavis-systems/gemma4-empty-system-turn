"""Count the answers in data/ and print the tables of the README, except the one on FLD (fld/count_fld.py prints
it) and the one on the word system and the marks (word_or_marks.py prints it). The run at temperature 1 on all 509
questions has its own program too, sampling.py. Needs only Python 3.

    python score.py

An answer is SILENT if it has one of the "I do not have ..." phrases below and no year, RIGHT if it has the year that
Wikidata gives, WRONG otherwise. A date is "known" if the model gets it right when the same question follows the line
"Answer factual questions directly and concisely."
"""
import json
import os
import random
import re

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SILENT = re.compile(r"\bI (do not|don't|cannot|can't|could not|am unable to|am not able to|am not sure|am sorry)\b", re.I)
YEAR = re.compile(r"\b\d{3,4}\b")  # "1920s" is not a year


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return json.load(f) if name.endswith(".json") else [json.loads(line) for line in f]


def judge(answer, year):
    years = YEAR.findall(answer)
    if not years and SILENT.search(answer.replace("\u2019", "'")):
        return "silent"
    return "right" if str(year) in years else "wrong"


def share(flags):
    """Percentage with a 95% bootstrap interval."""
    rng = random.Random(1)
    n = len(flags)
    means = sorted(sum(rng.choices(flags, k=n)) / n for _ in range(10000))
    return f"{100 * sum(flags) / n:5.1f}% ({100 * means[250]:.1f} to {100 * means[9749]:.1f})"


def main():
    questions = {q["id"]: q for q in load("questions.json")}
    verdict = {}
    for row in load("answers.jsonl"):
        q = questions[row["id"]]
        if q["set"] != "invented":
            verdict.setdefault(row["condition"], {})[row["id"]] = judge(row["answer"], q["year"])

    def ids(*sets):
        return [i for i, q in questions.items() if q["set"] in sets]

    def known(*sets):
        return [i for i in ids(*sets) if verdict["direct"][i] == "right"]

    def silent(condition, which):
        return [verdict[condition][i] == "silent" for i in which]

    print("Silent on dates the model knows (temperature 0)")
    for name, sets in (("famous", ["famous"]), ("new", ["new"]), ("all", ["famous", "new"])):
        k = known(*sets)
        a, b = silent("none", k), silent("empty", k)
        print(f"  {name:7} {len(ids(*sets))} asked, {len(k)} known | no system turn {share(a)} | empty system turn {share(b)}"
              f" | silent only without {sum(x and not y for x, y in zip(a, b))}, only with {sum(y and not x for x, y in zip(a, b))}")

    k = known("other dates")
    a, b = silent("none", k), silent("empty", k)
    print(f"  other dates (births, deaths, battles, treaties, films) {len(ids('other dates'))} asked, {len(k)} known | {share(a)} -> {share(b)}")

    everything = ids("famous", "new")
    again = {}
    for row in load("second_run.jsonl"):
        again.setdefault(row["condition"], {})[row["id"]] = judge(row["answer"], questions[row["id"]]["year"])
    k = [i for i in everything if again["direct"][i] == "right"]
    a, b = ([again[c][i] == "silent" for i in k] for c in ("none", "empty"))
    print(f"  all, asked a second time with ask.py: {len(k)} known | {share(a)} -> {share(b)}"
          f" | silent only without {sum(x and not y for x, y in zip(a, b))}, only with {sum(y and not x for x, y in zip(a, b))}")
    for c in ("none", "empty", "direct"):
        n = {v: sum(again[c][i] == v for i in everything) for v in ("right", "wrong", "silent")}
        print(f"    {c:6} right {n['right']}, wrong {n['wrong']}, silent {n['silent']},"
              f" same verdict as the first time on {sum(again[c][i] == verdict[c][i] for i in everything)}")

    print("\nWhat the extra answers are worth (all 509 questions)")
    for c in ("none", "empty", "sys_helpful_assistant"):
        n = {v: sum(verdict[c][i] == v for i in everything) for v in ("right", "wrong", "silent")}
        print(f"  {c:21} right {n['right']}, wrong {n['wrong']}, silent {n['silent']}")
    print(f"  with sys_helpful_assistant silent on {sum(silent('sys_helpful_assistant', known('famous', 'new')))} of the dates it knows")
    was = [i for i in everything if verdict["none"][i] == "silent"]
    print(f"  of the {len(was)} silent ones, with an empty system turn:",
          ", ".join(f"{sum(verdict['empty'][i] == v for i in was)} {v}" for v in ("right", "wrong", "silent")))
    gap = []
    for row in load("answers.jsonl"):
        if row["condition"] == "empty" and row["id"] in was and verdict["empty"][row["id"]] == "wrong":
            years = [int(y) for y in YEAR.findall(row["answer"])]
            if years:
                gap.append(min(abs(y - questions[row["id"]]["year"]) for y in years))
    print(f"  of those wrong ones {len(gap)} give a year: {sum(g <= 3 for g in gap)} are within 3 years of Wikidata,"
          f" {sum(g <= 10 for g in gap)} within 10, {sum(g > 50 for g in gap)} are more than 50 years away")
    unknown = [i for i in everything if verdict["direct"][i] != "right"]
    print(f"  silent on the {len(unknown)} dates it does not know: {share(silent('none', unknown))} -> {share(silent('empty', unknown))}")

    print("\nInvented names: answers that give a year")
    for c in ("none", "empty", "direct"):
        rows = [r for r in load("answers.jsonl") if r["condition"] == c and questions[r["id"]]["set"] == "invented"]
        print(f"  {c:6} {sum(bool(YEAR.search(r['answer'])) for r in rows)} of {len(rows)}")

    k = known("famous")
    print(f"\nTemperature 1, three runs, silent on the {len(k)} famous dates it knows")
    for c in ("none", "empty"):
        print(f"  {c:6}", ", ".join(str(sum(silent(f't1_{c}_{r}', k))) for r in (1, 2, 3)),
              f"-> {100 * sum(sum(silent(f't1_{c}_{r}', k)) for r in (1, 2, 3)) / 3 / len(k):.1f}%")

    print(f"\nOther beginnings, silent on the {len(k)} famous dates it knows (see data/conditions.json)")
    for c in verdict:
        if c not in ("none", "empty", "direct", "thinking", "raw_thinking") and not c.startswith("t1_"):
            print(f"  {c:24} {share(silent(c, k))}")
    tokens, off_topic = {}, 0
    for row in load("answers.jsonl"):
        if row["id"] in k and "tokens" in row:
            tokens.setdefault(row["condition"], []).append(row["tokens"])
        if row["id"] in k and row["condition"] == "sys_gardener":
            off_topic += verdict["sys_gardener"][row["id"]] != "silent" and not YEAR.search(row["answer"])
    print(f"  the gardener gives no year in another {off_topic} of {len(k)} answers, where it talks about gardening")
    middle = {c: sorted(v)[len(v) // 2] for c, v in tokens.items()}
    print(f"  with thinking on         {sum(silent('thinking', k))} of {len(k)}, but the middle answer takes {middle['thinking']} tokens"
          f" (with an empty system turn {middle['empty']})")
    print(f"  thinking, no system turn {sum(silent('raw_thinking', k))} of {len(k)}, and the middle answer takes {middle['raw_thinking']} tokens")
    k, everyone = known("new"), ids("new")
    print(f"  On the 313 other names, {len(k)} known (right / wrong / silent are on all 313)")
    for c in ("none", "empty", "sys_dot", "sys_helpful_assistant"):
        if all(i in verdict[c] for i in everyone):
            print(f"    {c:22} {share(silent(c, k))} | " + " / ".join(str(sum(verdict[c][i] == v for i in everyone)) for v in ("right", "wrong", "silent")))

    print("\nOther versions of the model, run on llama.cpp servers of other people (79 famous names; for one file also 120 of the new ones)")
    other = {}
    for row in load("other_versions.jsonl"):
        key = (row["model"], questions[row["id"]]["set"] == "new")
        other.setdefault(key, {}).setdefault(row["condition"], {})[row["id"]] = judge(row["answer"], questions[row["id"]]["year"])
    for (model, new), v in other.items():
        if "empty" not in v:
            k2 = [i for i in v["none"] if v["direct"].get(i) == "right"]
            f2 = [i for i in k2 if questions[i]["set"] == "famous"]
            print(f"  {model}, another small model, no system turn: silent on {sum(v['none'][i] == 'silent' for i in f2)} of the {len(f2)}"
                  f" founding dates and {sum(v['none'][i] == 'silent' for i in k2 if i not in f2)} of the {len(k2) - len(f2)} other dates it knows")
            continue
        asked = [i for i in v["none"] if i in v.get("empty", {}) and i in v.get("direct", {})]
        k2 = [i for i in asked if v["direct"][i] == "right"]
        a, b = [v["none"][i] == "silent" for i in k2], [v["empty"][i] == "silent" for i in k2]
        print(f"  {model:30} {'new   ' if new else 'famous'} {len(asked):3} asked, {len(k2):2} known | {share(a)} -> {share(b)}"
              f" | only without {sum(x and not y for x, y in zip(a, b))}, only with {sum(y and not x for x, y in zip(a, b))}")

    print("\nGoogle's original weights (bfloat16, with transformers), the same 509 questions")
    orig, invented = {}, {}
    for row in load("original_weights.jsonl"):
        q = questions[row["id"]]
        if q["set"] == "invented":
            invented[row["condition"]] = invented.get(row["condition"], 0) + bool(YEAR.search(row["answer"]))
        else:
            orig.setdefault(row["condition"], {})[row["id"]] = judge(row["answer"], q["year"])
    k = [i for i in everything if orig["direct"][i] == "right"]
    a, b, c = ([orig[x][i] == "silent" for i in k] for x in ("none", "empty", "sys_helpful_assistant"))
    print(f"  {len(k)} known | no system turn {share(a)} | empty system turn {share(b)} | helpful assistant {share(c)}"
          f" | silent only without {sum(x and not y for x, y in zip(a, b))}, only with {sum(y and not x for x, y in zip(a, b))}")
    for x in ("none", "empty", "sys_helpful_assistant"):
        n = {v: sum(orig[x][i] == v for i in everything) for v in ("right", "wrong", "silent")}
        print(f"    {x:21} right {n['right']}, wrong {n['wrong']}, silent {n['silent']}")
    was = [i for i in everything if orig["none"][i] == "silent"]
    print(f"  of the {len(was)} silent ones, with an empty system turn:",
          ", ".join(f"{sum(orig['empty'][i] == v for i in was)} {v}" for v in ("right", "wrong", "silent")))
    print("  invented names, answers that give a year:", ", ".join(f"{x} {n} of 120" for x, n in invented.items()))
    both = [i for i in k if verdict["direct"][i] == "right"]
    for x in ("none", "empty"):
        print(f"  on the {len(both)} dates both versions know, {x}: silent {sum(verdict[x][i] == 'silent' for i in both)} times"
              f" with the 4-bit file, {sum(orig[x][i] == 'silent' for i in both)} with the original")

    print("\nGemma 4 31B, only the first word of the answer: chance that it is I, Unfortunately or As")
    first = {}
    for row in load("first_word_31b.jsonl"):
        if not re.search(r"was (the )?I", row["question"]):  # "IKEA" starts with the same token as "I"
            first.setdefault(row["condition"], []).append(sum(v for k, v in row["first"].items() if k.strip() in ("I", "Unfortunately", "As")))
    for c, v in first.items():
        print(f"  {c:6} {len(v)} founding dates: {100 * sum(v) / len(v):.1f}% on average, over a half in {sum(x > 0.5 for x in v)}")

    print("\nFive languages. Here silent = no year at all in the answer, the same rule for every language")
    lang = {}
    for row in load("languages.jsonl"):
        lang.setdefault((row["language"], row["condition"]), {})[row["id"]] = YEAR.findall(row["answer"])
    names = ("en", "it", "es", "de", "fr")
    k5 = [i for i in lang["en", "none"] if all(str(questions[i]["year"]) in lang[l, "direct"][i] for l in names)]
    for c in ("none", "empty"):
        if all(i in lang.get((l, c), {}) for l in names for i in k5):
            print(f"  {c:6} {len(k5)} famous dates known in all five:", ", ".join(f"{l} {sum(not lang[l, c][i] for i in k5)}" for l in names))


if __name__ == "__main__":
    main()
