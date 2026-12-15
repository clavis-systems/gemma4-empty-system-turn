"""Gemma 4 E4B, the original weights published by Google in bfloat16, on the questions of
https://github.com/clavis-systems/gemma4-empty-system-turn: one question at a time, temperature 0, thinking off.

Made for a Kaggle script with GPU T4 x2 and internet on. It writes answers_original.jsonl, prompts.json and
environment.json. Each answer also has its five most likely first tokens and the probability that it begins with "I".
"""
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

MODEL, REVISION = "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
WEIGHTS_SHA256 = "cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503"
REPO = "https://raw.githubusercontent.com/clavis-systems/gemma4-empty-system-turn/7498ff6c52fb473ad422faaac7a76a601cde525d/"
QUESTIONS_SHA256 = "da9e4e1c37976d85bc0f3d32f709423d7f1e4a0868f9e2b9ceb0e109798e07e3"
WAYS = ["none", "empty", "direct", "sys_helpful_assistant"]
WAYS_INVENTED = ["none", "empty", "sys_helpful_assistant"]
OUT = os.environ.get("OUT", "/kaggle/working")
DRY = os.environ.get("DRY")  # a test of everything but the model
STOP_AFTER = 5 * 3600
START = time.time()


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(name):
    with urllib.request.urlopen(REPO + name, timeout=60) as r:
        return r.read()


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def save(name, x):
    with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
        json.dump(x, f, ensure_ascii=False, indent=1)


def the_rule():
    """judge() from score.py, the same file that counts the answers of the page."""
    path = os.path.join(OUT if DRY else "/tmp", "score_from_page.py")
    with open(path, "wb") as f:
        f.write(fetch("score.py"))
    spec = importlib.util.spec_from_file_location("score_from_page", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.judge


def load_model():
    v = installed("transformers")
    if v is None or tuple(int(x) for x in v.split(".")[:2]) < (5, 5):
        say("transformers", v, "is too old, installing a newer one")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.5", "accelerate"])
    from huggingface_hub import snapshot_download
    path = snapshot_download(MODEL, revision=REVISION)
    say("weights are here, checking them")
    h = hashlib.sha256()
    with open(os.path.join(path, "model.safetensors"), "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    assert h.hexdigest() == WEIGHTS_SHA256, h.hexdigest()
    say("sha256 of model.safetensors is the one on Hugging Face")
    import torch
    import transformers
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    auto = getattr(transformers, "AutoModelForMultimodalLM", None) or transformers.AutoModelForImageTextToText
    one_is_enough = torch.cuda.get_device_properties(0).total_memory > 20e9
    model = auto.from_pretrained(path, dtype=torch.bfloat16, device_map={"": 0} if one_is_enough else "auto").eval()
    model.generation_config.temperature = model.generation_config.top_p = model.generation_config.top_k = None
    places = sorted({str(v) for v in getattr(model, "hf_device_map", {"": 0}).values()})
    assert not {"cpu", "disk"} & set(places), places
    environment = {
        "model": MODEL, "revision": REVISION, "sha256": WEIGHTS_SHA256, "class": type(model).__name__,
        "dtypes": sorted({str(p.dtype) for p in model.parameters()}), "devices": places,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "cuda": torch.version.cuda,
        "attention": getattr(model.config, "_attn_implementation", None), "python": sys.version.split()[0],
        **{p: installed(p) for p in ("torch", "transformers", "accelerate", "tokenizers")}}
    say("loaded", environment)
    save("environment.json", environment)

    @torch.inference_mode()
    def answer(prompt):
        x = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        ids = x["input_ids"].to(model.device)
        g = model.generate(input_ids=ids, attention_mask=x["attention_mask"].to(model.device), max_new_tokens=60,
                           do_sample=False, return_dict_in_generate=True, output_logits=True)
        new = g.sequences[0, ids.shape[1]:].tolist()
        chance = torch.softmax(g.logits[0][0].float(), -1)
        top = chance.topk(5)
        first = [[tokenizer.decode([i]), round(p, 5)] for p, i in zip(top.values.tolist(), top.indices.tolist())]
        return (tokenizer.decode(new, skip_special_tokens=True), tokenizer.decode(new, skip_special_tokens=False),
                len(new), first, round(chance[letter_i].item(), 5))

    letter_i = tokenizer.convert_tokens_to_ids("I")
    assert tokenizer.decode([letter_i]) == "I"
    return (answer, lambda messages: tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            lambda prompt: tokenizer(prompt, add_special_tokens=False)["input_ids"])


def main():
    say("versions:", {p: installed(p) for p in ("torch", "transformers", "accelerate", "huggingface_hub")})
    raw = fetch("data/questions.json")
    assert hashlib.sha256(raw).hexdigest() == QUESTIONS_SHA256
    questions, conditions, judge = json.loads(raw), json.loads(fetch("data/conditions.json")), the_rule()
    founding = [q for q in questions if q["set"] in ("famous", "new")]
    invented = [q for q in questions if q["set"] == "invented"]
    random.Random(1).shuffle(founding)
    jobs = [(q, w) for q in founding for w in WAYS] + [(q, w) for q in invented for w in WAYS_INVENTED]
    say(len(founding), "founding years,", len(invented), "invented names,", len(jobs), "answers to ask for")
    if DRY:
        answer = lambda prompt: ("I do not have that.", "I do not have that.<turn|>", 6, [["I", 0.9]], 0.9)
        assemble, pieces = json.dumps, lambda prompt: [0]
    else:
        subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
        answer, assemble, pieces = load_model()

    prompts, verdicts, begun = {}, {}, time.time()
    with open(os.path.join(OUT, "answers_original.jsonl"), "w", encoding="utf-8", newline="\n") as out:
        for n, (q, w) in enumerate(jobs, 1):
            messages = [{**m, "content": m["content"].replace("{}", q["question"])} for m in conditions[w]["messages"]]
            prompt = assemble(messages)
            if w not in prompts:
                prompts[w] = {"id": q["id"], "text": prompt, "pieces": pieces(prompt)}
                save("prompts.json", prompts)
                say(w, repr(prompt), prompts[w]["pieces"])
            text, full, tokens, first, p_i = answer(prompt)
            row = {"id": q["id"], "condition": w, "answer": " ".join(text.split()), "tokens": tokens, "first": first, "p_I": p_i}
            if re.sub(r"<turn\|>$", "", full).strip() != text.strip():
                row["full"] = full
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            if q["set"] != "invented":
                verdicts.setdefault(q["id"], {})[w] = judge(row["answer"], q["year"])
            if n <= 16:
                say(q["id"], w, "|", row["answer"], "|", first[:2])
            if n % 100 == 0 or n == len(jobs):
                done = [v for v in verdicts.values() if len(v) == len(WAYS)]
                known = [v for v in done if v["direct"] == "right"]
                say(f"{n}/{len(jobs)}, {(time.time() - begun) / n:.2f} s each | {len(done)} questions, {len(known)} known, silent on them:",
                    ", ".join(f"{c} {sum(v[c] == 'silent' for v in known)}" for c in WAYS if c != "direct"))
            if time.time() - START > STOP_AFTER:
                say("time is over, stopping here")
                break
    say("END", round((time.time() - START) / 60, 1), "minutes")


if __name__ == "__main__":
    main()
