"""Word hints and the input-aligned answer format (multilingual LoRA, `lora_multilingual.py --hints/--aligned`).

Two independent switches, so their effects can be measured separately (A: neither, B: --aligned only, C: --hints
only, D: both):
- --hints: the prompt lists the input words, each with up to 3 analyses seen in training (the words block below).
  The answer stays in the line format.
- --aligned: the answer has one 'N. transliteration = gloss' line per input word. Without --hints the words block
  lists the numbered words only ("Words:\n1. Межи\n2. ди ..."), so the model knows what to number.

Why. Our models generate the whole transliteration and gloss line and decide the word boundaries themselves. One
missing or extra word shifts every later gloss, and positional accuracy collapses (multilingual 3-shot, Tsez: 18.8%
morpheme accuracy, while a dictionary that follows the input words reaches 41.6%; evaluation/README.md). Systems
that do well on this task gloss each GIVEN input word (SIGMORPHON 2023; Elsner and Liu 2025, who also show each
word's glosses from the training data).

What. The prompt lists the words of the original-script input, numbered, each with up to three analyses
(transliteration = gloss, count) seen for that word in the training data. The answer has one line per listed word:

    Words (with their analyses in the training data, most frequent first):
    1. Межи: Meži = you.PL (4x)
    2. ди: di = me (30x); di = I.ERG (2x)
    3. бижан: (not in the training data)
    Transliteration:
    1. Meži = you.PL
    2. di = me
    3. bižan = III-lead-FUT.DEF

so the glosses cannot drift away from the input words. Parsing joins the lines back into one transliteration line
and one gloss line, so every scoring script works unchanged (rescore_loop_stop.py recognises the files).

Hints for a TRAINING row are computed without that row's own group (the row itself; for DoReCo corpora such as
Jejueo, the whole recording, because test recordings never occur in training and words repeat within a
recording). Otherwise a training row would always find its own answer in its hints. Dev and test rows use all
training rows.

Training targets need a row whose input, transcription and gloss have the same number of words. The other
training rows stay in the line format with the plain prompt (lora_multilingual.language_data).
"""
from __future__ import annotations

import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "zero_shot"))
sys.path.insert(0, str(ROOT / "icl"))
import run_zero_shot as rz  # noqa: E402
import word_format as wf  # noqa: E402  (ANSWER_LINES, gloss_words; registers the word stop rule)

KIND = "aligned"
SEP = " = "
N_HINTS = 3
HINTS_HEADER = "Words (with their analyses in the training data, most frequent first):"
NOT_SEEN = "(not in the training data)"
WORDS_HEADER = "Words:"
ANSWER_ALIGNED = ('Answer after "Transliteration:" with one line per word listed under "Words:", in the same order:\n'
                  'the word\'s number, its transliteration, " = ", its gloss.')
_LINE = re.compile(r"^\s*(\d+)\.\s*(.*?)\s*$")
_RECORDING = re.compile(r"^(DoReCo_.+)_\d+$")


# ----------------------------------------------------------------------------- words and alignment


def key(word: str) -> str:
    """Normalized input word (as evaluation/lexicon_baseline.py): NFC, case-folded, punctuation removed."""
    w = unicodedata.normalize("NFC", word).casefold().replace("’", "'").replace("ʼ", "'")
    return re.sub(r"[^\w'ː]", "", w)


def input_words(text: str | None) -> list[str]:
    """The words of the original-script input, as shown in the prompt (tokens that are only punctuation dropped)."""
    return [w for w in rz._one_line(text).split() if key(w)]


def aligned_row(r: dict, join_affixes: bool) -> bool:
    n = len(input_words(r.get("text")))
    return bool(n) and n == len(rz._one_line(r.get("transcription")).split()) == \
        len(wf.gloss_words(r.get("glosses") or "", join_affixes))


_EDGE_PUNCT = ".,;:!?\"'«»“”„()[]…—–"


def hint_form(translit_word: str) -> str:
    """Transliteration as shown in a hint: case-folded, punctuation at the edges removed, so that 'Retinäy,' and
    'retinäy' count as one analysis (the answer itself keeps the gold form)."""
    return translit_word.strip(_EDGE_PUNCT).casefold() or translit_word


def top(c: Counter, n: int) -> list:
    """The n most frequent items; ties broken alphabetically, so the order never depends on data order."""
    return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:n]


def row_key(r: dict) -> tuple[str, str]:
    """A row's identity across splits: ids alone are not unique (Tsez numbers train, dev and test rows from 0)."""
    return str(r["id"]), rz._one_line(r.get("text"))


def group_of(row_id: str) -> str:
    """Leave-out group of a training row: its recording for DoReCo ids, else the row itself."""
    m = _RECORDING.match(str(row_id))
    return m.group(1) if m else str(row_id)


# ----------------------------------------------------------------------------- hints


class Hints:
    """word -> Counter of (transliteration, gloss) from the aligned training rows, by leave-out group."""

    def __init__(self, train_rows: list[dict], join_affixes: bool):
        self.total: dict[str, Counter] = defaultdict(Counter)
        self.by_group: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
        self.train_keys = set()
        for r in train_rows:
            self.train_keys.add(row_key(r))
            if not aligned_row(r, join_affixes):
                continue
            g = group_of(r["id"])
            for w, t, gl in zip(input_words(r["text"]), rz._one_line(r["transcription"]).split(),
                                wf.gloss_words(r["glosses"], join_affixes)):
                t = hint_form(t)
                self.total[key(w)][(t, gl)] += 1
                self.by_group[g][key(w)][(t, gl)] += 1

    def candidates(self, word: str, row: dict) -> list[tuple[str, str, int]]:
        """Up to N_HINTS (transliteration, gloss, count), most frequent first; ties in alphabetical order (not in
        order of first occurrence, which a training row's own position could influence). A training row
        (same id AND text as a row the hints were built from) does not see its own group."""
        k = key(word)
        c = Counter(self.total.get(k, {}))
        if row_key(row) in self.train_keys:
            c.subtract(self.by_group.get(group_of(row["id"]), {}).get(k, {}))
            c = +c
        return [(t, g, n) for (t, g), n in top(c, N_HINTS)]

    def block(self, r: dict) -> str:
        """The words block with analyses (--hints)."""
        lines = [HINTS_HEADER]
        for i, w in enumerate(input_words(r.get("text")), 1):
            cands = self.candidates(w, r)
            seen = "; ".join(f"{t}{SEP}{g} ({n}x)" for t, g, n in cands) if cands else NOT_SEEN
            lines.append(f"{i}. {w}: {seen}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- prompt and target


def aligned_instructions(template: str) -> str:
    if template.count(wf.ANSWER_LINES) != 1:
        raise ValueError("answer instruction not found in the template")
    return template.replace(wf.ANSWER_LINES, ANSWER_ALIGNED)


def plain_block(r: dict) -> str:
    """The words block without analyses (--aligned without --hints): the numbered input words."""
    return "\n".join([WORDS_HEADER] + [f"{i}. {w}" for i, w in enumerate(input_words(r.get("text")), 1)])


class WordsPrompt:
    """row -> the language's prompt (base_prompt) with a words block inserted before the final 'Transliteration:':
    with analyses when hints is given (--hints), else the plain numbered words (--aligned only). For the aligned
    answer, base_prompt is built from the template with ANSWER_ALIGNED (aligned_instructions)."""

    def __init__(self, base_prompt, hints: "Hints | None"):
        self.base, self.hints = base_prompt, hints

    def examples(self, r: dict):  # the retrieved sentence examples, for the icl_example_ids column
        return self.base.examples(r)

    def __call__(self, r: dict) -> str:
        p = self.base(r)
        tail = "Transliteration:"
        if not p.endswith(tail):
            raise ValueError("prompt does not end with 'Transliteration:'")
        block = self.hints.block(r) if self.hints is not None else plain_block(r)
        return p[: -len(tail)] + block + "\n" + tail


AlignedPrompt = WordsPrompt  # name used by the first version (3 Dec)


def target(r: dict, join_affixes: bool) -> str:
    """The gold answer after 'Transliteration:': one 'N. transliteration = gloss' line per input word."""
    words = rz._one_line(r["transcription"]).split()
    glosses = wf.gloss_words(r["glosses"], join_affixes)
    if not aligned_row(r, join_affixes):
        raise ValueError(f"row {r['id']} is not aligned")
    return "\n" + "\n".join(f"{i}. {t}{SEP}{g}" for i, (t, g) in enumerate(zip(words, glosses), 1))


# ----------------------------------------------------------------------------- stop + parse


def aligned_complete(completion: str) -> bool:
    """Done once a finished line after the numbered lines is not the next numbered line (a blank line, another
    field, or a number out of order). <eos> and the byte budget end generation otherwise."""
    finished = completion.replace("\r\n", "\n").split("\n")[:-1]
    expected = 1
    for line in finished:
        if not line.strip() and expected == 1:
            continue  # the newline right after 'Transliteration:'
        m = _LINE.match(line)
        if m and int(m.group(1)) == expected:
            expected += 1
            continue
        return expected > 1 or bool(line.strip())
    return False


_is_complete = rz.is_complete


def is_complete(kind: str, completion: str) -> bool:
    if kind == KIND:
        return aligned_complete(completion)
    return _is_complete(kind, completion)


rz.is_complete = is_complete  # the generators (original and fast) look it up here


def parse_aligned(completion: str) -> tuple[str, str, str]:
    """(transliteration line, gloss line, parse_status). A numbered line without ' = ' counts as a transliteration
    with an empty gloss ('_', so later glosses keep their position). parse_status: ok | empty_gloss."""
    translit, glosses = [], []
    expected = 1
    for line in completion.replace("\r\n", "\n").split("\n"):
        if not line.strip() and expected == 1:
            continue
        m = _LINE.match(line)
        if not m or int(m.group(1)) != expected:
            break
        expected += 1
        body = m.group(2)
        t, sep, g = body.partition(SEP)
        translit.append(t.strip() if sep else body.strip())
        glosses.append((g.strip() if sep else "") or wf.EMPTY_GLOSS)
    if not glosses:
        return "", "", "empty_gloss"
    return " ".join(w for w in translit if w), " ".join(glosses), "ok"
