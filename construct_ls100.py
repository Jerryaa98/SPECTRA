#!/usr/bin/env python3
"""Construct the LS-100 (LBS-100) FFCAC dataset from LibriSpeech train-clean-100.

The EDE README's construct_LS100.py is missing from the clone, so this reproduces
it to the documented spec:
  * the 100 speakers are taken from TAPE/labelmap/libriSpeech_100.json (already fixed)
  * each speaker's utterances are concatenated (sorted order) and cut into
    2-second, 16 kHz mono segments (LibriSpeech is already 16 kHz mono)
  * per speaker: up to 500 train + 100 test (+ up to 50 val) segments
  * writes WAVs to  datasets/ls100/100spks_segments/<spk>/<spk>_<idx>.wav
  * writes CSVs (columns: filename,label) to datasets/ls100-meta/
        librispeech_fscil_train.csv / _val.csv / _test.csv
  filename is relative to 100spks_segments/  (matches TAPE loader + EDE data.py)

Run inside the container (soundfile available):
  python construct_ls100.py
"""
import json, csv, sys
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets/librispeech_raw/LibriSpeech/train-clean-100"
SEG_DIR = ROOT / "datasets/ls100/100spks_segments"
META_DIR = ROOT / "datasets/ls100-meta"
LABELMAP = ROOT / "labelmap/libriSpeech_100.json"

SR = 16000
SEG_LEN = 2 * SR                 # 2-second segments = 32000 samples
N_TRAIN, N_TEST, N_VAL = 500, 100, 50

def main():
    spk2label = json.load(open(LABELMAP))            # {"1069": 0, ...}
    SEG_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    rows = {"train": [], "val": [], "test": []}
    missing, short = [], []

    for spk, label in sorted(spk2label.items(), key=lambda kv: kv[1]):
        sdir = RAW / spk
        if not sdir.is_dir():
            missing.append(spk); continue
        flacs = sorted(sdir.rglob("*.flac"))
        # concatenate all utterances of this speaker
        chunks = []
        for f in flacs:
            wav, sr = sf.read(f, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)               # to mono (LibriSpeech already mono)
            if sr != SR:                             # should not happen; safety only
                raise RuntimeError(f"{f} has sr={sr}, expected {SR}")
            chunks.append(wav)
        full = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        n_seg = len(full) // SEG_LEN
        if n_seg < (N_TRAIN + N_TEST):
            short.append((spk, n_seg))

        out_spk = SEG_DIR / spk
        out_spk.mkdir(parents=True, exist_ok=True)
        # how many of each split we can actually make (graceful degradation)
        n_use = min(n_seg, N_TRAIN + N_VAL + N_TEST)
        # split sequentially: train | val | test
        n_tr = min(N_TRAIN, max(0, int(n_use * N_TRAIN / (N_TRAIN + N_VAL + N_TEST))))
        n_va = min(N_VAL,  max(0, int(n_use * N_VAL  / (N_TRAIN + N_VAL + N_TEST))))
        n_te = n_use - n_tr - n_va
        for idx in range(n_use):
            seg = full[idx * SEG_LEN:(idx + 1) * SEG_LEN]
            fname_rel = f"{spk}/{spk}_{idx:04d}.wav"
            sf.write(SEG_DIR / fname_rel, seg, SR)
            split = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")
            rows[split].append((fname_rel, label))
        print(f"spk {spk} (label {label}): {n_seg} segs -> "
              f"{n_tr} train / {n_va} val / {n_te} test", flush=True)

    for split in ("train", "val", "test"):
        p = META_DIR / f"librispeech_fscil_{split}.csv"
        with p.open("w", newline="") as h:
            w = csv.writer(h); w.writerow(["filename", "label"])
            w.writerows(rows[split])
        print(f"wrote {p}  ({len(rows[split])} rows)")

    print(f"\nspeakers: {len(spk2label)} expected, {len(missing)} missing {missing}")
    if short:
        print(f"WARNING: {len(short)} speakers had < {N_TRAIN+N_TEST} segments: {short[:10]}")
    print("done.")

if __name__ == "__main__":
    main()
