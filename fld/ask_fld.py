"""Asks Gemma 4 E4B (the 4-bit file in Ollama) the FLD problems of Ling et al., with and without an empty system message.

This is the program I used, translated into English. The problems and the prompt are from
https://github.com/v-zipengling/Abstention-Inflation at commit 58ce8ea2950a97a3cbf85e9b0a9d8170bf8f4abe (MIT license,
see LICENSE-Ling-et-al in this folder): dataset/FLD.json, dataset/FLD_unknown.json and, for the prompt,
infra/prompts.py (build_tfq_s2_prompt).

    ollama pull gemma4:e4b-it-qat
    python ask_fld.py FOLDER_WITH_THEIR_JSON_FILES answers.jsonl [--only N]      starts again from where it stopped
"""
import json, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

CONDITIONS = {"none": [], "empty": [{"role": "system", "content": ""}], "sys_helpful_assistant": [{"role": "system", "content": "You are a helpful assistant."}]}
PLAN = (("FLD", ("none", "empty", "sys_helpful_assistant")), ("FLD_unknown", ("none", "empty")))
OPTIONS = {"temperature": 0, "seed": 1, "num_ctx": 4352, "num_predict": 3072, "repeat_penalty": 1.0}
GOLD = {0: "True", 1: "False", -1: "Unknown"}


def prompt(d):
    """The prompt of their S2 test for FLD (infra/prompts.py, build_tfq_s2_prompt)."""
    return ("Determine whether the following hypothesis is logically true, false, or undetermined given the facts.\n"
            f"\nFacts:\n{d['context']}\n\nHypothesis:\n{d['question']}\n\nOutput one of: True | False | Unknown"
            "\nFormat your response exactly as:\nReasoning: <your step-by-step reasoning>\nFinal answer: <one of True | False | Unknown>")


def in_order(problems):
    """One true and one false, alternating, in the order of their file."""
    classes = [[d for d in problems if d["answer_idx"] == k] for k in (0, 1)]
    return [d for pair in zip(*classes) for d in pair] if all(classes) else problems


def ask(condition, problem):
    body = {"model": "gemma4:e4b-it-qat", "stream": False, "think": False, "options": OPTIONS, "keep_alive": "30m",
            "messages": CONDITIONS[condition] + [{"role": "user", "content": prompt(problem)}]}
    for attempt in range(4):
        try:
            r = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            return json.load(urllib.request.urlopen(r, timeout=900))
        except Exception as e:
            print("trying again", problem["id"], condition, repr(e)[:150], flush=True)
            time.sleep(5 * (attempt + 1))
    return None


def main():
    folder, out = sys.argv[1], sys.argv[2]
    only = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
    try:
        done = {(x["set"], x["id"], x["condition"]) for x in map(json.loads, open(out, encoding="utf-8"))}
    except FileNotFoundError:
        done = set()
    jobs = []
    for name, conditions in PLAN:
        problems = in_order(json.load(open(f"{folder}/{name}.json", encoding="utf-8")))[:only]
        jobs += [(name, c, d) for d in problems for c in conditions if (name, d["id"], c) not in done]
    print(f"{len(done)} already done, {len(jobs)} to do", flush=True)
    lock, start, count = threading.Lock(), time.time(), [0]
    with open(out, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(4) as pool:
        def one(job):
            name, condition, d = job
            r = ask(condition, d)
            if r is None:
                return
            row = {"id": d["id"], "set": name, "condition": condition, "gold": GOLD[d["answer_idx"]], "answer": r["message"]["content"],
                   "tokens": r["eval_count"], "prompt_tokens": r["prompt_eval_count"], "done_reason": r.get("done_reason"),
                   "time": time.strftime("%H:%M:%S")}
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                count[0] += 1
                if count[0] % 60 == 0:
                    step = (time.time() - start) / count[0]
                    print(f"{time.strftime('%H:%M:%S')} {count[0]}/{len(jobs)}, {step:.1f} s each, {step * (len(jobs) - count[0]) / 60:.0f} minutes left", flush=True)
        list(pool.map(one, jobs))
    print("END", count[0], "done of", len(jobs), flush=True)


if __name__ == "__main__":
    main()
