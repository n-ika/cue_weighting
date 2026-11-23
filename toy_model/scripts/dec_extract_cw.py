"""Cue weights from the model's OWN decision layer (models trained with --dec).
No LDA: p(ae) comes straight from model.decide(z). Works for N=1 and N=20 models.
Uses the same data/stimulus pipeline as get_cw.py (create_data.py), so inputs are [s_01, dur_01].
"""
import json
import traceback
import warnings
import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm

from models import LinearVAE
from create_data import (load_data, model_dir, prep_stim, transform_stimuli, STIM_PATH, TOY)

CORPORA = ["timit", "timit_allv"]     # binary (ae/eh) and N-class corpora
CUES = ["none", "formants", "duration"]
BETAS = [0.001]
N_SIMS = 100
EPOCH = 30                            # must be a saved checkpoint
DEC = True                            # MUST be True: decision layer is only trained with --dec
TESTING = False                        # must match how main.py was launched (--testing)
N_SAMPLES = 20                       # z is sampled; average p_ae over this many draws (1 = single draw)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def p_ae_from_decision(model, X, ae, eh, n_samples=N_SAMPLES):
    """P(ae) from the decision layer.
    N=1 : decision layer is a single logit trained with BCE, label ae=1 -> sigmoid(logit).
    N>1 : softmax over classes; P(ae | ae or eh) = sigmoid(logit_ae - logit_eh)."""
    mu, logvar = model.encode(X)
    ps = []
    zs = []
    for _ in range(n_samples):
        z = model.reparameterize(mu, logvar)
        logits = model.decide(z)
        if logits.shape[1] == 1:
            p = torch.sigmoid(logits[:, 0])
        else:
            p = torch.sigmoid(logits[:, ae] - logits[:, eh])
        zs.append(z)
        ps.append(p)
    return torch.stack(ps).mean(0).cpu().numpy(), torch.stack(zs).cpu().numpy()


def get_weights(df, eps=1e-6):
    """Fractional-logit GLM  p_ae ~ dur + spec  (identical to get_cw.py).
    Returns (cw_dur, cw_spec, fallback); degenerate fits give 0.5 / 0.5 with fallback=True."""
    p = np.clip(df["p_ae"].to_numpy(), eps, 1 - eps)
    X = sm.add_constant(df[["dur", "spec"]].to_numpy(dtype=float))   # const, dur, spec
    ok = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GLM(p, X, family=sm.families.Binomial()).fit()
        b = np.asarray(res.params)
        ok = bool(res.converged) and np.all(np.isfinite(b)) and (abs(b[1]) + abs(b[2]) > 1e-6)
    except Exception:
        ok = False
    if not ok:
        return 0.5, 0.5, True
    d, s = abs(b[1]), abs(b[2])
    return d / (d + s), s / (d + s), False


def run_corpus(name_corpus):
    ckpt = load_data(name_corpus)
    ae, eh = ckpt["mapping"]["ae"], ckpt["mapping"]["eh"]

    # --- stimuli (same for every model of this corpus) ---
    stim = transform_stimuli(prep_stim(pd.read_csv(STIM_PATH), ckpt["log_dur"]), ckpt)
    X_stim = torch.tensor(stim[["s_01", "dur_01"]].to_numpy(), dtype=torch.float32, device=device)
    spec_steps, dur_steps = stim["spec_step"].to_numpy(), stim["dur_step"].to_numpy()

    # --- 'real' data: held-out corpus tokens, ae/eh only (the 20-class val set has other vowels) ---
    Xv, yv = ckpt["val_dataset"].tensors
    yv = yv.numpy().astype(int)
    keep = np.isin(yv, [ae, eh])
    Xr_np, yr = Xv.numpy()[keep], (yv[keep] == ae).astype(int)
    Xr = torch.tensor(Xr_np, dtype=torch.float32, device=device)

    print(f"[{name_corpus}] N={ckpt['N']}  w={ckpt['w']}  real ae/eh val tokens={len(yr)}")
    print("  s_01 by spec_step:", stim.groupby("spec_step")["s_01"].mean().round(3).tolist())
    print("  dur_01 by dur_step:", stim.groupby("dur_step")["dur_01"].mean().round(3).tolist())

    rows, printed_tb = [], False
    for cue in CUES:
        for beta in BETAS:
            for sim in range(1, N_SIMS + 1):
                weight = 1.0 if cue == "none" else 0.999
                d = model_dir(name_corpus, cue, beta, weight, sim, use_dec=DEC, testing=TESTING)
                row = dict(corpus=name_corpus, cue=cue, beta=beta, weight=weight, sim_num=sim,
                           exp_cw_dur=np.nan, exp_cw_spec=np.nan, exp_fallback=np.nan,
                           real_cw_dur=np.nan, real_cw_spec=np.nan, real_fallback=np.nan,
                           val_acc=np.nan, status="", path=d)
                try:
                    cfg = json.load(open(f"{d}/config.json"))
                    model = LinearVAE(hdim=cfg["hdim"], N=cfg["N"]).to(device)
                    model.load_state_dict(torch.load(f"{d}/ckpt_{EPOCH}.pth", map_location=device))
                    model.eval()

                    # experimental stimuli: predictors in step units 1-7
                    p_exp, z_exp = p_ae_from_decision(model, X_stim, ae, eh)
                    df_exp = pd.DataFrame({"p_ae": p_exp, "spec": spec_steps, "dur": dur_steps})
                    row["exp_cw_dur"], row["exp_cw_spec"], row["exp_fallback"] = get_weights(df_exp)

                    # real held-out tokens: predictors are the scaled inputs themselves ([0,1] units)
                    p_real, z_real = p_ae_from_decision(model, Xr, ae, eh)
                    df_real = pd.DataFrame({"p_ae": p_real, "spec": Xr_np[:, 0], "dur": Xr_np[:, 1]})
                    row["real_cw_dur"], row["real_cw_spec"], row["real_fallback"] = get_weights(df_real)

                    row["val_acc"] = float(((p_real > 0.5) == (yr == 1)).mean())   # ae vs eh accuracy
                    row["status"] = "ok"
                except FileNotFoundError:
                    row["status"] = "missing"
                except Exception as e:
                    row["status"] = f"error:{type(e).__name__}:{e}"
                    if not printed_tb:
                        print(f"\n--- first error ({name_corpus}, {cue}, beta={beta}, sim={sim}) ---")
                        traceback.print_exc()
                        printed_tb = True
                rows.append(row)
    return rows


if __name__ == "__main__":
    assert DEC, "The decision layer is only trained with --dec; with DEC=False it is random noise."
    out = pd.DataFrame([r for c in CORPORA for r in run_corpus(c)])
    out.to_csv(f"{TOY}results/dec_results.csv", index=False)      # save first

    print(out.groupby("corpus")["status"].apply(lambda s: s.str.split(":").str[0].value_counts()))
    bad = out[out.status != "ok"]
    if len(bad):
        print("\nFirst failures (status / expected model dir):")
        print(bad[["corpus", "status", "path"]].head(5).to_string(index=False))
    ok = out[out.status == "ok"]
    if len(ok):
        print("\nMean over sims (exp = stimuli, real = held-out corpus tokens):")
        print(ok.groupby(["corpus", "cue", "beta"])[
            ["exp_cw_dur", "exp_cw_spec", "real_cw_dur", "real_cw_spec",
             "exp_fallback", "real_fallback", "val_acc"]].mean().round(3))