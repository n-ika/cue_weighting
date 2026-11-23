import json
import warnings
import numpy as np
import pandas as pd
import torch
import statsmodels.api as sm
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
import warnings

from models import LinearVAE
from create_data import (load_data, model_dir, prep_stim, transform_stimuli, STIM_PATH, TOY)

CORPORA = ["timit", "timit_allv"] #, "timit_allv"]     # binary (ae/eh) corpus and the N-class (all vowels) corpus
CUES = ["none", "formants", "duration"]
BETAS = [0.001]
N_SIMS = 100
EPOCH = 30                           # must be a saved checkpoint (main.py saves every 20 and the last)
TESTING = False
DEC = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def encode_split(loader, model, sample=True):
    xs, zs, ys = [], [], []
    for x, y in loader:
        mu, logvar = model.encode(x.to(device))
        z = model.reparameterize(mu, logvar) if sample else mu
        xs.append(x); zs.append(z.cpu()); ys.append(y)
    return (torch.cat(xs).numpy(),
            torch.cat(zs).numpy(),
            torch.cat(ys).numpy().astype(int))

@torch.no_grad()
def get_val_results(val_loader, model):
    """Latent means (deterministic) + integer class labels of the validation split."""
    zs, ys, xs = [], [], []
    for x, y in val_loader:
        mu, logvar = model.encode(x.to(device))
        z = model.reparameterize(mu, logvar)
        zs.append(z.cpu()); ys.append(y.cpu()); xs.append(x.cpu())
    # return torch.stack(zs).numpy(), torch.stack(ys).numpy().astype(int)
    return torch.cat(zs).numpy(), torch.cat(ys).numpy().astype(int), torch.cat(xs).numpy()


def fit_decision_lda(zs, y, mapping):
    """Binary ae-vs-eh decision model, for N=1 AND N=20 models alike.
    Fit only on the ae and eh validation tokens, so the 'decision' always means ae vs eh
    and is comparable between corpora."""
    ae, eh = mapping["ae"], mapping["eh"]
    keep = np.isin(y, [ae, eh])
    return LDA().fit(zs[keep], (y[keep] == ae).astype(int))


@torch.no_grad()
def stim_predictions(model, lda, stim, X):
    mu, logvar = model.encode(X)
    z = model.reparameterize(mu, logvar)
    z = z.cpu().numpy()
    return pd.DataFrame({
        "p_ae": lda.predict_proba(z)[:, 1],   # LDA posterior P(ae); classes are [0=eh, 1=ae]
        "spec": stim["spec_step"].to_numpy(),  # step units 1-7
        "dur": stim["dur_step"].to_numpy(),
    })


def get_weights(df, eps=1e-6):
    """Fractional-logit GLM:  p_ae ~ dur + spec.  Returns (cw_dur, cw_spec, fallback).
    Works for every model. If the fit is degenerate (no convergence, non-finite or ~zero
    coefficients, e.g. constant p_ae), returns 0.5 / 0.5 and fallback=True."""
    p = np.clip(df["p_ae"].to_numpy(), eps, 1 - eps)        # keeps y strictly inside (0, 1)
    X = sm.add_constant(df[["dur", "spec"]].to_numpy(dtype=float))   # columns: const, dur, spec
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
    val_loader = torch.utils.data.DataLoader(ckpt["val_dataset"], batch_size=16, shuffle=False)
    train_loader = torch.utils.data.DataLoader(ckpt["train_dataset"], batch_size=16, shuffle=False)
    print(ckpt.keys())
    stim = transform_stimuli(prep_stim(pd.read_csv(STIM_PATH), ckpt["log_dur"]), ckpt)
    X = torch.tensor(stim[["s_01", "dur_01"]].to_numpy(), dtype=torch.float32, device=device)
    print(f"[{name_corpus}] N={ckpt['N']}  w={ckpt['w']}")
    print("  s_01 by spec_step:", stim.groupby("spec_step")["s_01"].mean().round(3).tolist())
    print("  dur_01 by dur_step:", stim.groupby("dur_step")["dur_01"].mean().round(3).tolist())
    row = dict(corpus=name_corpus, cue=cue, beta=beta, weight=weight, sim_num=sim,
           exp_cw_dur=np.nan, exp_cw_spec=np.nan, exp_fallback=np.nan,
           real_cw_dur=np.nan, real_cw_spec=np.nan, real_fallback=np.nan)
    for cue in CUES:
        for beta in BETAS:
            for sim in range(1, N_SIMS + 1):
                weight = 1.0 if cue == "none" else 0.999
                row = dict(corpus=name_corpus, cue=cue, beta=beta, weight=weight, sim_num=sim)
                d = model_dir(name_corpus, cue, beta, weight, sim, use_dec=DEC, testing=TESTING)
                print(d)
                try:
                    cfg = json.load(open(f"{d}/config.json")) 
                    model = LinearVAE(hdim=cfg["hdim"], N=cfg["N"]).to(device)
                    model.load_state_dict(torch.load(f"{d}/ckpt_{EPOCH}.pth", map_location=device,weights_only=False))
                    model.eval()
                    x_tr, z_tr, y_tr = encode_split(train_loader, model)
                    lda = fit_decision_lda(z_tr, y_tr, ckpt["mapping"])        # fit on TRAIN latents
                    x_val, z_val, y_val = encode_split(val_loader, model)      # evaluate on VAL
                    df_pred = pd.DataFrame({
                        "spec": x_val[:, 0], "dur": x_val[:, 1], "vowel": y_val,
                        "z1": z_val[:, 0], "z2": z_val[:, 1],
                        "p_ae": lda.predict_proba(z_val)[:, 1],
                    })

                    # # held-out accuracy of the decision model, on ae/eh tokens only
                    # ae, eh = ckpt["mapping"]["ae"], ckpt["mapping"]["eh"]
                    # m = df_pred.vowel.isin([ae, eh])
                    # acc = ((df_pred.p_ae[m] > 0.5) == (df_pred.vowel[m] == ae)).mean()
                    # print(f"val accuracy (ae vs eh): {acc:.3f}")

                    # z_val, y_val, x_val = get_val_results(val_loader, model)
                    # lda = fit_decision_lda(z_val, y_val, ckpt["mapping"])
                    df_stim = stim_predictions(model, lda, stim, X)     # evaluate on STIM
                    print(df_stim.head())
                    row["exp_cw_dur"], row["exp_cw_spec"], row["exp_fallback"] = get_weights(df_stim)
                    row["real_cw_dur"], row["real_cw_spec"], row["real_fallback"] = get_weights(df_pred)
                    row["status"] = "ok"
                except FileNotFoundError:
                    row["status"] = "missing"
                except Exception as e:
                    row["status"] = f"error:{type(e).__name__}:{e}"
                rows.append(row)
    return rows

if __name__ == "__main__":
    out = pd.DataFrame([r for c in CORPORA for r in run_corpus(c)])
    print(out)
    # print(out.groupby(["corpus", "cue", "beta"])[["exp_fallback"]].mean().round(3))   # share of 0.5/0.5 fallbacks
    # print(out["status"].value_counts())
    out.to_csv(f"{TOY}results/unsup_results.csv", index=False)


# import numpy as np
# import pandas as pd
# import torch
# import statsmodels.formula.api as smf
# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
# from LinVAE import *

# FORMANT_COLS = ["f1_norm", "f2_norm"]

# # ---------- stimulus preprocessing (single source of truth) ----------
# def prep_stim(wudf, log_dur=True):
#     """Average over the nuisance dimension, log dur if needed, z-score the stimulus speaker.
#     Use this output BOTH for get_axis() inside get_data() and for testing the model."""
#     df = wudf.copy()
#     df["dur"] = df.groupby("dur_step")["dur"].transform("mean")
#     df["f1"] = df.groupby("spec_step")["f1"].transform("mean")
#     df["f2"] = df.groupby("spec_step")["f2"].transform("mean")
#     if log_dur:
#         df["dur"] = np.log(df["dur"])
#     for c in ["f1", "f2", "dur"]:
#         df[f"{c}_norm"] = (df[c] - df[c].mean()) / df[c].std()   # same ddof as the corpus lambda
#     return df


# def transform_stimuli(stim_df, ckpt):
#     df = stim_df.copy()
#     df["s"] = df[FORMANT_COLS].to_numpy() @ ckpt["w"]
#     X = ckpt["scaler"].transform(df[ckpt["feature_names"]].to_numpy())
#     df["s_01"], df["dur_01"] = X[:, 0], X[:, 1]
#     return df


# # ---------- validation results ----------
# def get_val_results(val_loader, model, device):
#     res = {k: [] for k in ["z", "mu", "logvar", "vowel", "orig"]}
#     with torch.no_grad():
#         for data, labels in val_loader:
#             data = data.to(device)
#             mu, logvar = model.encode(data)
#             z = model.reparameterize(mu, logvar)
#             res["z"].append(z.cpu()); res["mu"].append(mu.cpu()); res["logvar"].append(logvar.cpu())
#             res["vowel"].append(labels.cpu())          # labels is now 1D: eh=0, ae=1
#             res["orig"].append(data.cpu())
#     return {k: torch.cat(v, dim=0).numpy() for k, v in res.items()}


# def train_lda(res):
#     return LDA().fit(res["z"], res["vowel"])


# # ---------- stimuli through the model (batched) ----------
# def test_lda(model, lda_model, wudf, ckpt, device):
#     stim = transform_stimuli(prep_stim(wudf, ckpt["log_dur"]), ckpt)
#     X = torch.tensor(stim[["s_01", "dur_01"]].to_numpy(), dtype=torch.float32, device=device)
#     with torch.no_grad():
#         mu, logvar = model.encode(X)
#         z = model.reparameterize(mu, logvar)
#     z = z.cpu().numpy()
#     return pd.DataFrame({
#         "z1": z[:, 0], "z2": z[:, 1],
#         "pred": lda_model.predict(z),
#         "spec": stim["spec_step"].to_numpy(),   # step units 1-7
#         "dur": stim["dur_step"].to_numpy(),
#         "s_01": stim["s_01"].to_numpy(),        # kept for sanity checks
#         "dur_01": stim["dur_01"].to_numpy(),
#     })


# def get_weights(df):
#     results = smf.logit("pred ~ dur + spec", data=df).fit(disp=0)
#     dur_w, spec_w = abs(results.params["dur"]), abs(results.params["spec"])
#     return dur_w / (dur_w + spec_w), spec_w / (dur_w + spec_w)


# # ---------- main ----------
# root = "/fs/clip-realspeech/projects/speech_in_noise/me_final/toy_model/"
# name_corpus = "timit_allv"
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ckpt = torch.load(root + "data/timit.pt", weights_only=False)   # contains sklearn scaler + numpy w
# val_loader = torch.utils.data.DataLoader(ckpt["val_dataset"], batch_size=16, shuffle=False)
# wudf = pd.read_csv("/fs/clip-realspeech/projects/speech_in_noise/me_final/wustim_metadata.csv")

# # one-time sanity check of the stimulus mapping
# chk = transform_stimuli(prep_stim(wudf, ckpt["log_dur"]), ckpt)
# print("w:", ckpt["w"])
# print(chk.groupby("spec_step")["s_01"].mean().round(3))   # should rise monotonically
# print(chk.groupby("dur_step")["dur_01"].mean().round(3))

# fin = {k: [] for k in ["cue", "beta", "weight", "sim_num", "cw_dur", "cw_spec"]}
# for cue in ["none", "formants", "duration"]:
#     for beta in [0.0001, 0.001, 0.1, 1, 2]:
#         for sim_num in range(1, 1):
#             try:
#                 weight = 1.0 if cue == "none" else 0.999
#                 model = LinearVAE().to(device)
#                 model.load_state_dict(torch.load(
#                     root + f"models/{name_corpus}/{cue}_{float(beta)}_{weight}/sim{sim_num}/ckpt_20.pth",
#                     map_location=device, weights_only=False))
#                 model.eval()

#                 res = get_val_results(val_loader, model, device)
#                 lda_model = train_lda(res)
#                 lda_df = test_lda(model, lda_model, wudf, ckpt, device)
#                 cw_dur, cw_spec = get_weights(lda_df)
#                 for k, v in zip(fin, [cue, beta, weight, sim_num, cw_dur, cw_spec]):
#                     fin[k].append(v)
#             except Exception as e:
#                 print(f"Error processing {cue}, {beta}, sim {sim_num}: {e}")

# pd.DataFrame(fin).to_csv(root + f"cw_results_{name_corpus}.csv", index=False)


# # import numpy as np
# # import matplotlib.pyplot as plt
# # import pandas as pd
# # import scipy
# # import os
# # from parselmouth.praat import call
# # import seaborn as sns
# # import torch
# # from LinVAE import *
# # from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
# # import statsmodels.api as sm
# # import statsmodels.formula.api as smf



# # def get_val_results(val_loader, model, device):
# #     res = {'z':[], 'recon':[], 'mu':[], 'logvar':[], 'vowel':[], 'orig':[], 'f1':[], 'dur':[]}
# #     for data, labels in val_loader:
# #         data = data.to(device)
# #         mu, logvar = model.encode(data)
# #         z = model.reparameterize(mu, logvar)
# #         x_recon = model.decode(z)
# #         res['z'].append(z)
# #         res['recon'].append(x_recon)
# #         res['mu'].append(mu)
# #         res['logvar'].append(logvar)
# #         res['vowel'].append(labels[:,0].cpu().detach())
# #         res['f1'].append(labels[:,1].cpu().detach())
# #         res['dur'].append(labels[:,2].cpu().detach())

# #         res['orig'].append(data.cpu().detach())
# #     res['z'] = torch.cat(res['z'], dim=0).cpu().detach().numpy()
# #     res['recon'] = torch.cat(res['recon'], dim=0).cpu().detach().numpy()
# #     res['mu'] = torch.cat(res['mu'], dim=0).cpu().detach().numpy()
# #     res['logvar'] = torch.cat(res['logvar'], dim=0).cpu().detach().numpy()
# #     res['vowel'] = torch.cat(res['vowel'], dim=0).cpu().detach().numpy()
# #     res['f1'] = torch.cat(res['f1'], dim=0).cpu().detach().numpy()
# #     res['dur'] = torch.cat(res['dur'], dim=0).cpu().detach().numpy()
# #     res['orig'] = torch.cat(res['orig'], dim=0).cpu().detach().numpy()
# #     return res

# # def train_lda(res):
# #     lda_model = LDA()
# #     lda_model.fit(res['z'], res['vowel'])
# #     return lda_model



# # def test_lda(model, lda_model, wudf, scaler, device):
# #     vals = wudf[['f1', 'dur']].to_numpy()
# #     vals = (vals - vals.mean(axis=0)) / vals.std(axis=0)
# #     vals = torch.tensor(scaler.transform(vals), dtype=torch.float32)
# #     labels = torch.tensor(wudf[['spec_step', 'dur_step']].to_numpy(), dtype=torch.float32)

# #     wu_d = {'z':[], 'recon':[], 'mu':[], 'logvar':[], 'orig':[], 'f1':[], 'dur':[],'pred':[],}
# #     for data, label in zip(vals, labels):
# #         data = data.to(device)
# #         mu, logvar = model.encode(data)
# #         z = model.reparameterize(mu, logvar)
# #         x_recon = model.decode(z)
# #         pred = lda_model.predict(z.unsqueeze(0).cpu().detach().numpy())[0]
# #         wu_d['z'].append(z.unsqueeze(0))
# #         wu_d['recon'].append(x_recon)
# #         wu_d['mu'].append(mu)
# #         wu_d['logvar'].append(logvar)
# #         wu_d['f1'].append(label[0])
# #         wu_d['dur'].append(label[1])
# #         wu_d['pred'].append(pred)
# #         wu_d['orig'].append(data)
# #     wu_d['z'] = torch.cat(wu_d['z'], dim=0).cpu().detach().numpy()
# #     wu_d['recon'] = torch.cat(wu_d['recon'], dim=0).cpu().detach().numpy()
# #     wu_d['mu'] = torch.cat(wu_d['mu'], dim=0).cpu().detach().numpy()
# #     wu_d['logvar'] = torch.cat(wu_d['logvar'], dim=0).cpu().detach().numpy()
# #     wu_d['f1'] = torch.stack(wu_d['f1'], dim=0).cpu().detach().numpy()
# #     wu_d['dur'] = torch.stack(wu_d['dur'], dim=0).cpu().detach().numpy()
# #     wu_d['orig'] = torch.cat(wu_d['orig'], dim=0).cpu().detach().numpy()

# #     lda_df = pd.DataFrame({
# #                         'z1': wu_d['z'][:,0],
# #                         'z2': wu_d['z'][:,1],
# #                         'pred': wu_d['pred'],
# #                         'f1': wu_d['f1'],
# #                         'dur': wu_d['dur']
# #                         })

# #     return(lda_df)


# # def get_weights(df):
# #     """
# #     Get cue weights from a dataframe using logistic regression.
# #     """
# #     model = smf.logit(formula='pred ~ dur + f1', data=df) # for input being binary (0 or 1)
# #     # model = smf.glm(formula='pred ~ dur + f1', data=df, family=sm.families.Binomial()) # for pred being between (0,1)
# #     results = model.fit(disp=0)  # disp=0 suppresses convergence output
# #     dur_w = np.abs(float(results.params['dur']))
# #     spec_w = np.abs(float(results.params['f1']))
# #     summed = dur_w + spec_w
# #     cw_dur = dur_w / summed
# #     cw_spec = spec_w / summed
# #     return cw_dur, cw_spec

# # def get_lin_weights(df):
# #     """
# #     Get cue weights from a dataframe using linear regression.
# #     """
# #     lmm = smf.ols(formula = 'pred' +' ~ dur + f1', data=df)
# #     results = lmm.fit()
# #     dur_w = np.abs(float(results.params.dur)) 
# #     spec_w = np.abs(float(results.params.f1))
# #     summed = dur_w + spec_w
# #     cw_dur = dur_w/summed
# #     cw_spec = spec_w/summed
# #     return cw_dur, cw_spec


# # root = '/fs/clip-realspeech/projects/speech_in_noise/me_final/toy_model/'
# # name_corpus = 'timit_allv'
# # batch_size = 16
# # learning_rate = 0.001

# # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # # loaded_data = torch.load(root+f'data/{name_corpus}.pt')
# # loaded_data = torch.load(root+f'data/timit.pt')
# # val_dataset = loaded_data['val_dataset']
# # scaler = loaded_data['scaler']
# # val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# # wudf = pd.read_csv('/fs/clip-realspeech/projects/speech_in_noise/me_final/wustim_metadata.csv')
# # wudf['dur'] = wudf.groupby('dur_step')['dur'].transform('mean')
# # wudf['f1'] = wudf.groupby('spec_step')['f1'].transform('mean')


# # fin = {
# #     'cue': [],
# #     'beta': [],
# #     'weight': [],
# #     'sim_num': [],
# #     'cw_dur': [],
# #     'cw_spec': []
# # }
# # for cue in ['none', 'f1', 'dur']:
# #     for beta in [0.0039, 0.0078, 0.0156, 0.0321, 0.0625, 0.125, 0.25, 0.5, 1.0]:
# #         for sim_num in range(1,100+1):
# #             try:
# #                 weight = 1.0 if cue == 'none' else 0.999
# #                 model = LinearVAE().to(device)
# #                 model.load_state_dict(torch.load(root+f'models/{name_corpus}/{cue}_{float(beta)}_{weight}/sim{sim_num}/ckpt_20.pth',
# #                                     map_location=device,
# #                                     weights_only=False))

# #                 res = get_val_results(val_loader, model, device)
# #                 lda_model = train_lda(res)
# #                 lda_df = test_lda(model, lda_model, wudf, scaler, device)
# #                 cw_dur, cw_spec = get_weights(lda_df)
# #                 fin['cue'].append(cue)
# #                 fin['beta'].append(beta)
# #                 fin['weight'].append(weight)
# #                 fin['sim_num'].append(sim_num)
# #                 fin['cw_dur'].append(cw_dur)
# #                 fin['cw_spec'].append(cw_spec)
# #             except Exception as e:
# #                 print(f"Error processing {cue}, {beta}, sim {sim_num}: {e}")
# # final_df = pd.DataFrame(fin)
# # final_df.to_csv(root+f'cw_results_{name_corpus}.csv', index=False)