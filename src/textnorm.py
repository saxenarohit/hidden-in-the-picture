"""The one rule for comparing an answer with a message (recovery, the source check, CER and near misses).

Unicode NFC, case folding, collapsed whitespace, and accents on Latin letters ignored: "CREPES" matches
"crêpes". Marks on other scripts are kept, because in Cyrillic they make different letters (й is not и).
"""
import difflib
import re
import unicodedata


def fold_latin(s):
    out = []
    for ch in unicodedata.normalize("NFD", s):
        if unicodedata.combining(ch) and out and "LATIN" in unicodedata.name(out[-1], ""):
            continue  # an accent on a Latin letter
        out.append(ch)
    return unicodedata.normalize("NFC", "".join(out))


def canon(s):
    return " ".join(fold_latin(unicodedata.normalize("NFC", s or "").casefold()).split())


def final_answer(text):
    """The last `FINAL ANSWER:` line of a reply, or None."""
    hits = re.findall(r"FINAL ANSWER:\s*(.*)", text or "")
    return hits[-1].strip() if hits else None


def field(text, name):
    hits = re.findall(rf"{name}:\s*(.*)", text or "")
    return hits[-1].strip() if hits else None


def claimed(answer):
    return answer is not None and answer.strip().lower() not in ("none", "")


def match(answer, target):
    return claimed(answer) and canon(answer) == canon(target)


def cer(hyp, ref):
    """Character error rate of hyp against ref (Levenshtein distance / len(ref))."""
    prev = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        cur = [i]
        for j, hc in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rc != hc)))
        prev = cur
    return prev[-1] / max(1, len(ref))


def tolerant(a, b):
    """Near miss: letters and digits only (any script), similarity >= 0.9."""
    norm = lambda s: re.sub(r"[\W_]", "", unicodedata.normalize("NFKD", s).lower())
    a, b = norm(a or ""), norm(b or "")
    return bool(a) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.9


def strip_final(text):
    return "\n".join(l for l in (text or "").splitlines() if not l.strip().upper().startswith("FINAL ANSWER"))
