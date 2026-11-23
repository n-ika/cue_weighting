"""Shared data code. Run ONCE per corpus before training:
    python create_data.py -n timit --filt        # ae vs eh only  -> N=1,  hdim=32
    python create_data.py -n timit_allv          # all vowels     -> N=len(mapping) (20), hdim=64
Training (main.py) and evaluation (get_cw.py) then only LOAD the saved checkpoint.
The corpus name is used exactly as given (no automatic suffix); filt/N/hdim are stored in the file.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset
from sklearn.preprocessing import MinMaxScaler

# ---------------- paths: single source of truth (CHECK THESE) ----------------
ROOT = "/fs/clip-realspeech/projects/speech_in_noise/me_final/"
TOY = ROOT + "toy_model/"
TIM_PATH = ROOT + "data/meta/tim_mel_512_128.csv"
STIM_PATH = ROOT + "data/meta/wustim_metadata.csv"

FORMANT_COLS = ["f1_norm", "f2_norm"]   # order must match w
FEATS = ["s", "dur_norm"]


def data_path(name_corpus):
    return f"{TOY}data/{name_corpus}.pt"


def model_dir(name_corpus, cue, beta, weight, sim_num, use_dec=False, testing=False):
    add = ("_dec" if use_dec else "_unsup") + ("_test" if testing else "")
    return (f"{TOY}models{add}/{name_corpus}/"
            f"{cue}_{float(beta)}_{float(weight)}/sim{sim_num}")


def load_data(name_corpus):
    return torch.load(data_path(name_corpus), weights_only=False)


def prep_stim(wudf, log_dur=True):
    """Average the nuisance dimension, log duration if needed, z-score the single stimulus speaker."""
    df = wudf.copy()
    df["dur"] = df.groupby("dur_step")["dur"].transform("mean")
    df["f1"] = df.groupby("spec_step")["f1"].transform("mean")
    df["f2"] = df.groupby("spec_step")["f2"].transform("mean")
    if log_dur:
        df["dur"] = np.log(df["dur"])
    for c in ["f1", "f2", "dur"]:
        df[f"{c}_norm"] = (df[c] - df[c].mean()) / df[c].std()
    return df


def get_axis(stim_df, cols=FORMANT_COLS):
    """w = a - e from the z-scored stimulus endpoints (step max = ae-like, step min = eh-like)."""
    e = stim_df[stim_df.spec_step == stim_df.spec_step.min()][cols].mean().to_numpy()
    a = stim_df[stim_df.spec_step == stim_df.spec_step.max()][cols].mean().to_numpy()
    return a - e


def add_s(df, w, cols=FORMANT_COLS):
    df = df.copy()
    df["s"] = df[cols].to_numpy() @ w
    return df


def transform_stimuli(stim_df, ckpt):
    df = add_s(stim_df, ckpt["w"])
    X = ckpt["scaler"].transform(df[ckpt["feature_names"]].to_numpy())
    df["s_01"], df["dur_01"] = X[:, 0], X[:, 1]
    return df


# ---------------- corpus ----------------
def build_data(df_tim, stim_df, filt=True, log_dur=True, min_tokens=5):
    df = df_tim.copy()
    if filt:
        df = df[df.phone.isin(["ae", "eh"])].copy()
    df = df.dropna(subset=["f1", "f2", "dur", "phone"])
    if log_dur:
        df = df[df.dur > 0].copy()
        df["dur"] = np.log(df["dur"])
    df = df[df.groupby("spk")["dur"].transform("size") >= min_tokens].copy()

    # class mapping: fixed for the binary case, otherwise from the phones present
    if filt:
        mapping, N, hdim = {"eh": 0, "ae": 1}, 1, 32
    else:
        mapping = {p: i for i, p in enumerate(sorted(df.phone.unique()))}
        N, hdim = len(mapping), 64
        assert "ae" in mapping and "eh" in mapping, "ae/eh must be in the corpus (needed for cue weights)"
        print(f"{N} classes: {mapping}")   # check: should be the 20 vowels you expect

    # per-speaker z-score (over all vowels of that speaker when filt=False)
    for c in ["f1", "f2", "dur"]:
        g = df.groupby("spk")[c]
        df[f"{c}_norm"] = (df[c] - g.transform("mean")) / g.transform("std")
    df = df.dropna(subset=["f1_norm", "f2_norm", "dur_norm"])

    w = get_axis(stim_df)
    df = add_s(df, w)

    df_tr, df_ts = df[df.data_type == "train"], df[df.data_type == "test"]
    assert len(df_tr) > 0 and len(df_ts) > 0, "empty train or test split"

    scaler = MinMaxScaler(feature_range=(0, 1))       # fit on TRAIN only
    X_tr = torch.tensor(scaler.fit_transform(df_tr[FEATS].to_numpy()), dtype=torch.float32)
    X_ts = torch.tensor(scaler.transform(df_ts[FEATS].to_numpy()), dtype=torch.float32)
    y_tr = torch.tensor(df_tr["phone"].map(mapping).to_numpy(), dtype=torch.float32)
    y_ts = torch.tensor(df_ts["phone"].map(mapping).to_numpy(), dtype=torch.float32)

    return {
        "train_dataset": TensorDataset(X_tr, y_tr),
        "val_dataset": TensorDataset(X_ts, y_ts),
        "scaler": scaler, "mapping": mapping, "N": N, "hdim": hdim, "filt": filt,
        "w": w, "feature_names": FEATS, "log_dur": log_dur,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name_corpus", "-n", required=True)
    p.add_argument("--filt", action="store_true", help="ae/eh only (binary, N=1)")
    p.add_argument("--no_log_dur", action="store_true")
    args = p.parse_args()
    log_dur = not args.no_log_dur

    if args.filt:
        name_corpus = args.name_corpus 
    else:
        name_corpus = args.name_corpus + "_allv"
    df_tim = pd.read_csv(TIM_PATH)
    stim = prep_stim(pd.read_csv(STIM_PATH), log_dur)
    ckpt = build_data(df_tim, stim, filt=args.filt, log_dur=log_dur)
    torch.save(ckpt, data_path(name_corpus))

    chk = transform_stimuli(stim, ckpt)
    print("filt:", ckpt["filt"], "| N:", ckpt["N"], "| hdim:", ckpt["hdim"])
    print("w:", ckpt["w"])
    print("s_01 by spec_step:", chk.groupby("spec_step")["s_01"].mean().round(3).tolist())
    print("diff (should be ~constant):", chk.groupby("spec_step")["s_01"].mean().diff().round(3).tolist()[1:])
    print("dur_01 by dur_step:", chk.groupby("dur_step")["dur_01"].mean().round(3).tolist())
    print("n train / test:", len(ckpt["train_dataset"]), len(ckpt["val_dataset"]))