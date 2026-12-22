import csv
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/FeruzaSpeech/train.tsv", sep="\t", quoting=csv.QUOTE_NONE)
durations = df["duration"]

# Hours kept for a few cutoffs
for cutoff in [15, 20, 25, 30]:
    kept = durations[durations <= cutoff]
    print(f"<= {cutoff} s: {len(kept)} clips, {kept.sum() / 3600:.1f} h")

# Histogram: number of clips in each 2-second bucket
plt.hist(durations, bins=range(0, 54, 2), edgecolor="black")
plt.axvline(25, color="red", linestyle="--", label="25 s cutoff")
plt.xlabel("Clip length (seconds)")
plt.ylabel("Number of clips")
plt.title("FeruzaSpeech training clips by length")
plt.legend()
plt.savefig("durations.png")
plt.show()