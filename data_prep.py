import os
import re
import csv
import pandas as pd
import librosa
import soundfile as sf
from scipy.signal import butter, sosfiltfilt
from tqdm import tqdm
from tokenizer import Tokenizer

allowed_chars = Tokenizer().char2id #dict of form '<PAD>': 0

def clean_text(text):
    """Cleaning up the text from chars that are not allowed"""
    text = str(text)

    text = text.replace("\u200b", "")
    text = text.replace("ӯ", "o'")
    text = text.replace("Ӯ", "O'")

    for apostrophe in "‘’`ʼʹʻ":
        text = text.replace(apostrophe, "'")

    text = text.replace("‑", "-")
    text = text.replace("…", "...")

    for ch in "\"“”«»„*": #not spoken, so delete
        text = text.replace(ch, "")

    # Dash between words = pause (just used comma for that)
    text = text.replace("—", ",").replace("–", ",")
    text = text.replace(",", ", ")

    while "  " in text:
        text = text.replace("  ", " ")

    text = text.replace(" ,", ",")

    #Punctuation + comma (after dashes were replaced, we can have this)
    for p in ".,!?:;":
        text = text.replace(p + ",", p)

    text = text.strip().lstrip(",")

    return text.strip()


def clean_table(path_to_data, split, max_duration=20.0):
    """cleaning the TSV table"""
    path_to_metadata = os.path.join(path_to_data, f"{split}.tsv")

    #playing with the columns and droping NA's
    metadata = pd.read_csv(path_to_metadata, sep="\t", quoting=csv.QUOTE_NONE)
    metadata = metadata[["audio", "text_latin", "duration"]]
    metadata.columns = ["file_path", "normalized_transcript", "duration"] #rename cols
    metadata = metadata.dropna().reset_index(drop=True) #NA

    #making the full path to the audio files
    full_path_function = lambda x: os.path.join(path_to_data, x)
    metadata["file_path"] = metadata["file_path"].apply(full_path_function)

    verify_function = lambda x: os.path.isfile(x) #if the file exists
    exists = metadata["file_path"].apply(verify_function)
    if not all(exists):
        raise Exception("Some path leads to a missing file")

    #cleaning the text
    metadata["normalized_transcript"] = metadata["normalized_transcript"].apply(clean_text)

    check_if_chars_valid = lambda x: all(ch in allowed_chars for ch in x)
    valid = metadata["normalized_transcript"].apply(check_if_chars_valid)
    print("unreadable: ", (~valid).sum())
    metadata = metadata[valid].reset_index(drop=True)

    #if the duration is too long
    check_if_too_long = lambda x: x > max_duration
    too_long = metadata["duration"].apply(check_if_too_long)
    metadata = metadata[~too_long].reset_index(drop=True)

    return metadata


def split(path_to_data, path_to_save="data/", max_clips=None, sort=True):

    #split
    train_df = pd.concat([clean_table(path_to_data, "train"), clean_table(path_to_data, "test")])
    test_df = clean_table(path_to_data, "dev")

    #small dataset for local training attempt
    if max_clips is not None:
        train_df = train_df.head(max_clips)
        test_df = test_df.head(max_clips // 10)


    #sorting from longest to shortest
    if sort:
        train_df = train_df.sort_values(by=["duration"], ascending=False)

    print(f"train: {len(train_df)} clips, {train_df['duration'].sum() / 3600:.1f} hours")
    print(f"dev: {len(test_df)} clips, {test_df['duration'].sum() / 3600:.1f} hours")

    os.makedirs(path_to_save, exist_ok=True)
    train_df.to_csv(os.path.join(path_to_save, "train_metadata.csv"), index=False)
    test_df.to_csv(os.path.join(path_to_save, "test_metadata.csv"), index=False)

    print("Done!!!!!!!!")


#now running split function
if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path_to_data", type=str, required=True)
    parser.add_argument("--path_to_save", type=str, required=True)
    parser.add_argument("--max_clips", type=int, default=None)

    args = parser.parse_args()

    split(args.path_to_data, args.path_to_save, args.max_clips)