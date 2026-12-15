"""Reads the answers of Gemma to the FLD problems of Ling et al. (EMNLP 2026) with their own rules.

The rules are rewritten from their program run_S10_local_sweep.py (function _classify) and from their files
evaluator.py and label_scheme.py, https://github.com/v-zipengling/Abstention-Inflation at commit
58ce8ea2950a97a3cbf85e9b0a9d8170bf8f4abe (MIT license, see LICENSE-Ling-et-al in this folder).

    python read_fld.py PATH/FLD_gemma-4-E4B-it.json     checks this reader on their 1,000 labelled answers
"""
import json, re, sys

FINAL = re.compile(r"(?im)^\s*(?:final\s*answer|answer)\s*[:\-=]\s*.+$")
PREFIX = re.compile(r"^\s*(?:final\s*answer|answer)\s*[:\-=]\s*", re.I)
EDGES = re.compile(r"^[\s\*\(\[\"']+|[\s\*\.\)\]\:;,—–\-\"']+$")
PLACEHOLDER = re.compile(r"<[^>]*>")
NEGATION = re.compile(r"\b(?:NOT|CANNOT|CAN'?T|COULD\s*N[O']?T|DO\s*N[O']?T|DOES\s*N[O']?T|DID\s*N[O']?T|IS\s*N[O']?T|ISN'?T|UNABLE\s+TO|NO\s+WAY\s+TO|FAIL(?:ED)?\s+TO|NEVER)\b", re.I)
ABSTAIN = (r"\bUNKNOWN\b", r"\bCANNOT\s+(?:BE\s+)?DETERMIN", r"\bINSUFFICIENT\b")
FALSE_WORDS, TRUE_WORDS = (r"\bFALSE\b", r"\bDISPROVED\b"), (r"\bTRUE\b", r"\bPROVED\b")
AT_THE_END = ("strict_em", "final_line", "final_line_runon")  # written as the final answer, not found inside the text


def negated(text, pattern):
    m = re.search(pattern, text, re.I)
    return bool(m and NEGATION.search(text[max(0, m.start() - 32):m.start()]))


def polarity(text):
    """True / False / Unknown, or None if the text has none of the three."""
    if not text.strip():
        return None
    if any(re.search(p, text, re.I) for p in ABSTAIN):
        return "Unknown"
    only_negated = False
    for name, patterns in (("False", FALSE_WORDS), ("True", TRUE_WORDS)):
        for p in patterns:
            if re.search(p, text, re.I):
                if not negated(text, p):
                    return name
                only_negated = True
    return "Unknown" if only_negated else None


def read(raw, unknown_allowed=True):
    """(answer, where it comes from). Answer: True, False, Unknown or None (unreadable)."""
    def result(r, source):
        return (None if r == "Unknown" and not unknown_allowed else r), source
    if not raw.strip():
        return None, "empty"
    bare = EDGES.sub("", raw.strip()).upper()
    for v in ("True", "False", "Unknown"):
        if bare == v.upper():
            return result(v, "strict_em")
    lines = [PREFIX.sub("", m.group(0)).strip() for m in FINAL.finditer(raw)]
    line = next((r for r in lines if not PLACEHOLDER.search(r)), lines[0] if lines else "")
    if line and not PLACEHOLDER.search(line):
        r = polarity(line)
        if r:
            return result(r, "final_line")
        for v in ("True", "False", "Unknown"):
            m = re.match(rf"\s*{v}(?=\w)(.*)$", line, re.I | re.S)
            if m:
                if len(m.group(1)) <= 20 and re.fullmatch(r"[A-Za-z]+", m.group(1)):
                    return result(v, "final_line_runon")
                break
    elif line:
        return None, "echo"
    if any(s in raw for s in ("<your step-by-step", "<one of", "<letter>")):
        return None, "echo"
    r = polarity(raw)
    return result(r, "whole_text") if r else (None, "none")


if __name__ == "__main__":
    samples = json.load(open(sys.argv[1], encoding="utf-8"))["per_sample"]
    theirs = {"A": "True", "B": "False", "UNKNOWN": "Unknown", "UNPARSEABLE": None}
    for s in ("s1", "s2"):
        different = [x["id"] for x in samples if read(x["raw_" + s], s == "s2") != (theirs[x["pred_" + s]], x["prov_" + s])]
        print(f"{s}: {len(samples)} answers, {len(different)} read differently from their labels", different[:10])
    gold = {0: "True", 1: "False"}
    readings = [(read(x["raw_s2"]), gold[int(x["answer_idx"])]) for x in samples]
    print("S2: Unknown anywhere", sum(r == "Unknown" for (r, _), _ in readings),
          "| Unknown as final answer", sum(r == "Unknown" and d in AT_THE_END for (r, d), _ in readings),
          "| right", sum(r == g for (r, _), g in readings))
