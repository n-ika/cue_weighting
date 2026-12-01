import numpy as np
import pandas as pd
import os
import torch
from corpus_data_extraction import *
import torchaudio.functional as F

FORMANT_COLS = ["f1_norm", "f2_norm"]

def stim_cue_values(wudf, stim_ckpt):
    """{(spec_step, dur_step): (s_01, dur_01)} for the experimental stimuli."""
    df = prep_stim(wudf, stim_ckpt["log_dur"])
    df["s"] = df[FORMANT_COLS].to_numpy() @ np.asarray(stim_ckpt["w"])
    X = stim_ckpt["scaler"].transform(df[stim_ckpt["feature_names"]].to_numpy())
    df["s_01"], df["dur_01"] = X[:, 0], X[:, 1]
    g = df.groupby(["spec_step", "dur_step"])[["s_01", "dur_01"]].mean()
    return {k: (row.s_01, row.dur_01) for k, row in g.iterrows()}


def flat_z(z):
    return torch.flatten(z, start_dim=1).cpu().numpy()       # works for mu.ndim 2, 3 or 4

def _z(x):
    return (x - x.mean()) / x.std()          # same as your per-speaker lambda (pandas std, ddof=1)

def add_s_columns(df, stim_ckpt, by="spk"):
    """Adds f1_norm, f2_norm, dur_norm (z-scored within speaker), s, s_01, dur_01."""
    df = df.copy()
    df["_dur"] = np.log(df["dur"]) if stim_ckpt["log_dur"] else df["dur"]
    for name, src in [("f1", "f1"), ("f2", "f2"), ("dur", "_dur")]:
        df[f"{name}_norm"] = _z(df[src]) if by is None else df.groupby(by)[src].transform(_z)
    df = df.drop(columns="_dur")
    df["s"] = df[FORMANT_COLS].to_numpy() @ np.asarray(stim_ckpt["w"])
    ok = df[stim_ckpt["feature_names"]].notna().all(axis=1)      # Praat NaN formants stay NaN
    df["s_01"], df["dur_01"] = np.nan, np.nan
    X = stim_ckpt["scaler"].transform(df.loc[ok, stim_ckpt["feature_names"]].to_numpy())
    df.loc[ok, "s_01"], df.loc[ok, "dur_01"] = X[:, 0], X[:, 1]
    return df

def prep_stim(wudf, log_dur=False):
    """Copied from create_data.prep_stim -- keep the two IDENTICAL."""
    df = wudf.copy()
    df["dur"] = df.groupby("dur_step")["dur"].transform("mean")
    df["f1"] = df.groupby("spec_step")["f1"].transform("mean")
    df["f2"] = df.groupby("spec_step")["f2"].transform("mean")
    if log_dur:
        df["dur"] = np.log(df["dur"])
    for c in ["f1", "f2", "dur"]:
        df[f"{c}_norm"] = (df[c] - df[c].mean()) / df[c].std()
    return df


def get_max_len(train_dict,val_dict,type_in):
    if type_in == 'art':
        stims = torch.load('/fs/clip-realspeech/projects/speech_in_noise/me_final/data/stims_art_320_160.pt', weights_only=False)
    else:
        stims = torch.load('/fs/clip-realspeech/projects/speech_in_noise/me_final/data/stims_mel_512_128.pt', weights_only=False)
    
    train_lengths = [v.shape[-1] for v in train_dict.values()]
    test_lengths = [v.shape[-1] for v in val_dict.values()]
    exp_lengths = [v.shape[-1] for v in stims.values()]
    max_train = max(train_lengths)
    max_test = max(test_lengths)
    max_exp = max(exp_lengths)
    max_len = max(max_train, max_test, max_exp)
    max_len = ((max_len + 7) // 8) * 8

    return(max_len)

