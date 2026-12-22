import csv
import unicodedata
from collections import Counter
import pandas as pd

from data_prep import clean_text #to check how my function works

#just to check what chars the dataset has
counts = Counter()
for split in ["train", "dev", "test"]:
    df = pd.read_csv(f"data/FeruzaSpeech/{split}.tsv", sep="\t", quoting=csv.QUOTE_NONE, usecols=["text_latin"])
    for text in df["text_latin"].dropna():
         counts.update(text)

for ch, n in counts.most_common():
    if not (ch.isascii() and ch.isalnum()):
        print(f"{ch!r:6} U+{ord(ch):04X}  {unicodedata.name(ch, '?'):40} x{n}")