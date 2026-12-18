"""Download one Wikipedia dump (wikimedia/wikipedia, 20231101) and build the text the synthetic generator renders.

  python data_scripts/download_wikipedia.py                 # Kazakh, ~180 MB
  python data_scripts/download_wikipedia.py --lang ru       # Russian, first shard only, ~580 MB
  python data_scripts/download_wikipedia.py --lang en       # English, first shard only, ~420 MB

Kazakh writes data/text/kk_sentences.txt, kk_vocab.tsv (word<TAB>count) and kk_names.txt.
Russian and English write only <lang>_sentences.txt.

Sentence filters by language:
  kk  mostly Cyrillic and at least one Kazakh letter
  ru  mostly Cyrillic and no Kazakh letter (so Russian pages never teach Kazakh spellings)
  en  mostly Latin
"""

from __future__ import annotations

import argparse
import collections
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

from kzocr.common import DATA_DIR, KAZAKH_LETTERS  # noqa: E402

CYR = "А-ЯЁӘҒҚҢӨҰҮҺІа-яёәғқңөұүһі"
WORD = re.compile(rf"[{CYR}]+(?:-[{CYR}]+)?")
SENT_SPLIT = re.compile(rf"(?<=[.!?])\s+(?=[«\"(]?[{CYR}A-Z0-9])")
ALLOWED = re.compile(rf"^[{CYR}A-Za-z0-9\s.,:;!?()«»\"'/%№–—\-+]+$")
IS_CYR = re.compile(f"[{CYR}]")
IS_LAT = re.compile("[A-Za-z]")
# Holes left where the dump dropped templates (numbers, dates, coordinates): "понятие , совокупность", "()".
# Checked for ru/en only, so the Kazakh text (and the reading probes built from it) stays as in earlier runs.
HOLES = re.compile(r"\s[,.;:)]|\(\s*[,;)]|\s{2,}|\(\s*\)")
SHARDS = {"kk": "20231101.kk/train-00000-of-00001.parquet",
          "ru": "20231101.ru/train-00000-of-00021.parquet",
          "en": "20231101.en/train-00000-of-00041.parquet"}


def good_sentence(s: str, lang: str = "kk") -> bool:
    if not (25 <= len(s) <= 260) or not ALLOWED.match(s):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 15:
        return False
    if lang != "kk" and HOLES.search(s):
        return False
    has_kz = any(c in KAZAKH_LETTERS for c in s)
    if lang == "en":
        return sum(bool(IS_LAT.match(c)) for c in letters) / len(letters) > 0.95
    cyr = sum(bool(IS_CYR.match(c)) for c in letters) / len(letters)
    return cyr > 0.85 and (has_kz if lang == "kk" else not has_kz)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", default="kk", choices=sorted(SHARDS))
    ap.add_argument("--out", type=Path, default=DATA_DIR / "text")
    ap.add_argument("--max-sentences", type=int, default=None, help="default: 400k for kk, 200k for ru/en")
    args = ap.parse_args()
    max_sentences = args.max_sentences or (400_000 if args.lang == "kk" else 200_000)

    path = hf_hub_download("wikimedia/wikipedia", SHARDS[args.lang], repo_type="dataset")
    texts = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    print(f"{len(texts)} articles")

    split = SENT_SPLIT if args.lang != "en" else re.compile(r"(?<=[.!?])\s+(?=[\"(]?[A-Z0-9])")
    sentences, vocab, caps, lowers = set(), collections.Counter(), collections.Counter(), collections.Counter()
    for t in texts:
        for para in t.split("\n"):
            para = para.strip()
            if len(para) < 25:
                continue
            for s in split.split(para):
                s = re.sub(r"\s+", " ", s).strip()
                if good_sentence(s, args.lang):
                    sentences.add(s)
            if args.lang != "kk":
                continue
            for i, w in enumerate(WORD.findall(para)):
                vocab[w.lower()] += 1
                if w[0].isupper() and i > 0:
                    caps[w] += 1
                elif w[0].islower():
                    lowers[w.capitalize()] += 1
        if len(sentences) > 3 * max_sentences:  # the big dumps: enough to sample from
            break

    sentences = sorted(sentences)
    random.Random(0).shuffle(sentences)
    sentences = sentences[:max_sentences]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.lang}_sentences.txt").write_text("\n".join(sentences) + "\n", encoding="utf-8")
    if args.lang != "kk":
        print(f"{len(sentences)} sentences -> {args.out / f'{args.lang}_sentences.txt'}")
        return

    words = [(w, c) for w, c in vocab.most_common(250_000) if c >= 3 and len(w) >= 2]
    # Proper names: capitalized mid-sentence much more often than lowercase, containing a Kazakh letter.
    names = [w for w, c in caps.most_common() if c >= 3 and c > 4 * lowers[w] and any(x in KAZAKH_LETTERS for x in w)
             and len(w) >= 3][:30_000]
    (args.out / "kk_vocab.tsv").write_text("".join(f"{w}\t{c}\n" for w, c in words), encoding="utf-8")
    (args.out / "kk_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"{len(sentences)} sentences, {len(words)} words, {len(names)} names -> {args.out}")


if __name__ == "__main__":
    main()
