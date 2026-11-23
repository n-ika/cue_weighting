import os
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from models import LinearVAE, omega_loss
from create_data import load_data, model_dir


def data2onehot(dataset, N):
    X, y = dataset.tensors
    if N > 1:
        return TensorDataset(X, F.one_hot(y.long(), num_classes=N).to(torch.float32))
    return TensorDataset(X, y.to(torch.float32))


def _labels(batch, device):
    labels = batch[1].to(device)
    return labels.unsqueeze(1) if labels.ndim == 1 else labels


def evaluate_vae(model, data_loader, device, cue, weight, beta, use_dec=False):
    was_training = model.training
    model.eval()
    sums = {"recon_loss": 0.0, "kl_loss": 0.0, "decision_loss": 0.0}
    count = 0
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Eval (VAE)", leave=False):
            data, labels = batch[0].to(device), _labels(batch, device)
            n = data.size(0)
            recon, mu, logvar, dec = model(data)
            _, r, k, d = omega_loss(recon, data, mu, logvar, dec, labels, device=device,
                                    cue=cue, weight=weight, beta=beta, use_dec=use_dec)
            sums["recon_loss"] += r.item() * n
            sums["kl_loss"] += k.item() * n
            sums["decision_loss"] += d.item() * n
            count += n
    if was_training:
        model.train()
    avg = {k: v / count for k, v in sums.items()}
    avg["total_loss"] = avg["recon_loss"] + beta * avg["kl_loss"] + avg["decision_loss"]
    return avg


def train_vae(model, dataloader, eval_loader, optimizer, device,
              cue, weight, epochs, beta, out_dir, use_dec=False):
    history, loss_track = [], []
    for epoch in range(1, epochs + 1):
        model.train()
        sums = {"recon_loss": 0.0, "kl_loss": 0.0, "decision_loss": 0.0}
        count = 0
        for batch in dataloader:
            data, labels = batch[0].to(device), _labels(batch, device)
            n = data.size(0)
            optimizer.zero_grad()
            recon, mu, logvar, dec = model(data)
            loss, r, k, d = omega_loss(recon, data, mu, logvar, dec, labels, device=device,
                                       cue=cue, weight=weight, beta=beta, use_dec=use_dec)
            loss.backward()
            optimizer.step()
            sums["recon_loss"] += r.item() * n
            sums["kl_loss"] += k.item() * n
            sums["decision_loss"] += d.item() * n
            count += n
            loss_track.append(loss.item())
        avg = {k: v / count for k, v in sums.items()}
        avg["total_loss"] = avg["recon_loss"] + beta * avg["kl_loss"] + avg["decision_loss"]
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in avg.items()}}
        print(f"Epoch {epoch}/{epochs}, Loss: {avg['total_loss']:.4f}, "
              f"Recon: {avg['recon_loss']:.4f}, KL: {avg['kl_loss']:.4f}"
              + (f", Decision: {avg['decision_loss']:.4f}" if use_dec else ""))

        if epoch % 20 == 0 or epoch == epochs:
            val = evaluate_vae(model, eval_loader, device, cue, weight, beta, use_dec)
            print(f"[Val] Epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in val.items()))
            row.update({f"val_{k}": v for k, v in val.items()})
            torch.save(model.state_dict(), f"{out_dir}/ckpt_{epoch}.pth")
        history.append(row)

    pd.DataFrame(loss_track, columns=["batch_loss"]).to_csv(f"{out_dir}/loss.csv")
    pd.DataFrame(history).to_csv(f"{out_dir}/history.csv", index=False)


def main(args):
    name_corpus = args.name_corpus
    if not args.filt:
        name_corpus += "_allv"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.sim_num); np.random.seed(args.sim_num); torch.manual_seed(args.sim_num)

    weight = args.weight if args.cue != "none" else 1.0
    print(f"Using weight: {weight}")

    # filt / N / hdim all come from the data file, so they cannot disagree with the data
    ckpt = load_data(name_corpus)
    assert ckpt["filt"] == args.filt, (
        f"--filt={args.filt} but data file '{name_corpus}' was built with filt={ckpt['filt']}")
    N, hdim = ckpt["N"], ckpt["hdim"]

    out_dir = model_dir(name_corpus, args.cue, args.beta, weight,
                        args.sim_num, args.dec, args.testing)
    print(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/config.json", "w") as f:        # eval rebuilds the model from this
        json.dump({"hdim": hdim, "N": N, "log_dur": ckpt["log_dur"]}, f)

    train_loader = DataLoader(data2onehot(ckpt["train_dataset"], N), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(data2onehot(ckpt["val_dataset"], N), batch_size=args.batch_size, shuffle=False)

    model = LinearVAE(hdim=hdim, N=N).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    train_vae(model, train_loader, val_loader, optimizer, device, cue=args.cue, weight=weight,
              epochs=args.epochs, beta=args.beta, out_dir=out_dir, use_dec=args.dec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name_corpus", "-n", type=str, default="timit", help="timit (binary, --filt) or timit_allv")
    p.add_argument("--weight", "-w", type=float, default=0.999)
    p.add_argument("--beta", "-b", type=float, default=1.0)
    p.add_argument("--epochs", "-e", type=int, default=100)
    p.add_argument("--batch_size", "-bs", type=int, default=16)
    p.add_argument("--learning_rate", "-lr", type=float, default=1e-3)
    p.add_argument("--cue", "-c", type=str, choices=["duration", "formants", "none"], default="none")
    p.add_argument("--sim_num", "-sn", type=int, default=1)
    p.add_argument("--filt", action="store_true", help="must match how the data file was built")
    p.add_argument("--dec", action="store_true", help="Add decision-model loss")
    p.add_argument("--testing", action="store_true")
    args = p.parse_args()
    print(args, "| CUDA:", torch.cuda.is_available())
    main(args)

# import torch
# from sklearn.preprocessing import MinMaxScaler
# from torch.utils.data import DataLoader
# from torch.utils.data import TensorDataset
# import torch.nn.functional as F
# import os
# from LinVAE import *
# import pandas as pd
# import argparse
# from tqdm import tqdm
# from get_data import *

# def evaluate_vae(model, data_loader, device, cue, weight, beta, use_dec=False):
#     """
#     Evaluates a VAE on speech data, returning separated loss components.
#     """
#     was_training = model.training
#     model.eval()
#     sums = {
#         # 'total_loss': 0.0,
#         'recon_loss': 0.0,
#         'kl_loss': 0.0,
#         'decision_loss': 0.0,
#         # 'count': 0
#     }
#     count = 0
#     with torch.no_grad():
#         pbar = tqdm(data_loader, desc="Eval (VAE)")
#         for batch in pbar:
#             data = batch[0].to(device) if isinstance(batch, (list, tuple)) else batch.to(device)
#             labels = batch[1].to(device)
#             if labels.ndim == 1:
#                 labels=labels.unsqueeze(1)
#             batch_size = data.size(0)
#             recon_batch, mu, logvar, decisions = model(data)
#             loss, recon_loss, kl_loss, d_loss = omega_loss(recon_batch, 
#                                                            data, 
#                                                            mu, 
#                                                            logvar, 
#                                                            decisions, 
#                                                            labels, 
#                                                            device=device, 
#                                                            cue=cue, 
#                                                            weight=weight, 
#                                                            beta=beta,
#                                                            use_dec=use_dec)
#             # metrics['total_loss'] += loss.item()
#             sums['recon_loss'] += recon_loss.item() * batch_size
#             sums['kl_loss'] += kl_loss.item() * batch_size
#             sums['decision_loss'] += d_loss.item() * batch_size
#             # sums['count'] += batch_size
#             count += batch_size
#             pbar.set_postfix({k: f"{v / count:.4f}" for k, v in sums.items()})
#     if was_training:
#         model.train()   # eval() would otherwise leave the model in eval mode
#     # Normalize by total samples
#     avg = {k: v / count for k, v in sums.items()}
#     avg['total_loss'] = avg['recon_loss'] + beta * avg['kl_loss'] + avg['decision_loss']
#     return avg


# def train_vae(model, dataloader, eval_loader, optimizer, device, 
#               cue, weight, epochs, beta, corpus_out_dir, use_dec=False):
#     """Train the VAE model"""
#     model.train()
#     history = []     # one row per epoch (train averages, plus val when evaluated)
#     loss_track = []  # per-batch total loss, as in the original

#     for epoch in range(1, epochs + 1):
#         model.train()
#         sums = {'recon_loss': 0.0, 'kl_loss': 0.0, 'decision_loss': 0.0}
#         count = 0
#         # total_loss = 0
#         # total_recon_loss = 0
#         # total_kl_loss = 0
#         for idx, batch in enumerate(dataloader):
#             data = batch[0].to(device)
#             labels = batch[1].to(device) #[:,0].unsqueeze(1).to(device) #FIXME
#             if labels.ndim == 1:
#                 labels=labels.unsqueeze(1)
#             n = data.size(0)

#             optimizer.zero_grad()
#             recon_batch, mu, logvar, decisions = model(data) #FIXME
#             loss, recon_loss, kl_loss, d_loss = omega_loss(recon_batch, 
#                                                            data, 
#                                                            mu, 
#                                                            logvar, 
#                                                            decisions, 
#                                                            labels, 
#                                                            device=device, 
#                                                            cue=cue, 
#                                                            weight=weight, 
#                                                            beta=beta,
#                                                            use_dec=use_dec)
#             loss.backward()
#             optimizer.step()
#             # total_loss += loss.item()
#             # total_recon_loss += recon_loss.item()
#             # total_kl_loss += kl_loss.item()
#             # dec_loss_item = d_loss.item()
#             # loss_track.append(loss.item())
#             sums['recon_loss'] += recon_loss.item( )* n  
#             sums['kl_loss'] += kl_loss.item() * n   
#             sums['decision_loss'] += d_loss.item() * n 
#             count += n
#             loss_track.append(loss.item())
#         avg = {k: v / count for k, v in sums.items()}
#         avg['total_loss'] = avg['recon_loss'] + beta * avg['kl_loss'] + avg['decision_loss']
#         row = {'epoch': epoch, **{f'train_{k}': v for k, v in avg.items()}}

#         msg = (f"Epoch {epoch}/{epochs}, Loss: {avg['total_loss']:.4f}, "
#                f"Recon: {avg['recon_loss']:.4f}, KL: {avg['kl_loss']:.4f}")
#         if use_dec:
#             msg += f", Decision: {avg['decision_loss']:.4f}"
#         print(msg)
#         if epoch % 20 == 0:
#             val = evaluate_vae(model, eval_loader, device, cue, weight, beta, use_dec=use_dec)
#             print(f"[Val] Epoch {epoch}: " + ", ".join(f"{k}={v:.4f}" for k, v in val.items()))
#             row.update({f'val_{k}': v for k, v in val.items()})
#             torch.save(model.state_dict(), f"{corpus_out_dir}/ckpt_{epoch}.pth")

#         history.append(row)
#         # # if epoch % 20 == 0:
#         # #     evaluate_vae(model, eval_loader, device, cue, weight, beta, use_dec=use_dec)
#         # #     torch.save(model.state_dict(), f"{corpus_out_dir}/ckpt_{epoch}.pth")
#         # avg_loss = total_loss / len(dataloader.dataset)
#         # avg_recon_loss = total_recon_loss / len(dataloader.dataset)
#         # avg_kl_loss = total_kl_loss / len(dataloader.dataset)
#         # msg = (f'Epoch {epoch}/{epochs}, Loss: {avg_loss:.4f}, '
#         #        f'Recon Loss: {avg_recon_loss:.4f}, KL Loss: {avg_kl_loss:.4f}')
#         # if use_dec:
#         #     msg += f', Decision Loss: {dec_loss_item:.4f}'
#         # print(msg)
#         # # print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, '
#         # #       f'Recon Loss: {avg_recon_loss:.4f}, KL Loss: {avg_kl_loss:.4f}',
#         # #       f'Decision Loss: {dec_loss_item:.4f}')
#     # df = pd.DataFrame(loss_track)
#     # df.to_csv(f'{corpus_out_dir}/loss.csv')
#     pd.DataFrame(loss_track, columns=['batch_loss']).to_csv(f'{corpus_out_dir}/loss.csv')
#     pd.DataFrame(history).to_csv(f'{corpus_out_dir}/history.csv', index=False)



# # def get_data(df_tim, filt):
# #     if filt:
# #         df_tim = df_tim[(df_tim.phone == 'ae') | (df_tim.phone == 'eh')]
# #     df_tim['f1_norm'] = df_tim.groupby('spk')['f1'].transform(lambda x: (x - x.mean()) / x.std())
# #     df_tim['f2_norm'] = df_tim.groupby('spk')['f2'].transform(lambda x: (x - x.mean()) / x.std())
# #     df_tim['dur_norm'] = df_tim.groupby('spk')['dur'].transform(lambda x: (x - x.mean()) / x.std())

# #     df_tr = df_tim[df_tim.data_type=='train']
# #     df_ts = df_tim[df_tim.data_type=='test']
# #     vals_tr = torch.tensor(df_tr[['f1_norm', 'dur_norm']].values).to(torch.float32)
# #     vals_ts = torch.tensor(df_ts[['f1_norm', 'dur_norm']].values).to(torch.float32)
# #     unique_labels = df_tim['phone'].unique()
# #     mapping = {label: index for index, label in enumerate(unique_labels)}
# #     labels_tr = torch.tensor([mapping[val] for val in df_tr['phone'].values]).to(torch.float32)
# #     labels_ts = torch.tensor([mapping[val] for val in df_ts['phone'].values]).to(torch.float32)

# #     scaler = MinMaxScaler(feature_range=(0, 1))
# #     X_train_scaled = scaler.fit_transform(vals_tr)
# #     X_val_scaled = scaler.transform(vals_ts) # Crucial: only use .transform() here!
# #     X_train_scaled = torch.from_numpy(X_train_scaled).float()
# #     X_val_scaled = torch.from_numpy(X_val_scaled).float()

# #     train_dataset = TensorDataset(X_train_scaled, labels_tr)
# #     val_dataset = TensorDataset(X_val_scaled, labels_ts)
# #     checkpoint = {
# #         'train_dataset': train_dataset,
# #         'val_dataset': val_dataset,
# #         'scaler': scaler,
# #         'mapping': mapping
# #     }
# #     return(checkpoint)

# def data2onehot(dataset,N):
#     # make dataset into data + labels which are onehot instead of ints
#     X = dataset.tensors[0] 
#     y = dataset.tensors[1] 
#     if N > 1:
#         y_onehot = F.one_hot(y.long(), num_classes=N)
#         dataset_newlabels = TensorDataset(X, y_onehot.to(torch.float32))
#     else:
#         dataset_newlabels = TensorDataset(X, y.to(torch.float32))
#     return(dataset_newlabels)

# def main(args):
#     # Set device
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # Hyperparameters
#     root = args.root if hasattr(args, 'root') else '/fs/clip-projects/realspeech/projects/speech_in_noise/me_final/toy_model/'
#     batch_size = args.batch_size
#     learning_rate = args.learning_rate
#     epochs = args.epochs
#     beta = args.beta  # KL weight
#     cue = args.cue
#     weight = args.weight if cue != 'none' else 1.0
#     name_corpus = args.name_corpus
#     sim_num = args.sim_num
#     filt = args.filt
#     use_dec = args.dec
#     testing = args.testing

#     print(f"Using weight: {weight}")

#     if filt == False:
#         name_corpus = name_corpus + '_all'
#         N = 20
#         hdim = 64
#     else:
#         N = 1
#         hdim = 32
#     if not use_dec:
#         folder_add = ''
#     elif use_dec:
#         folder_add = '_dec'
#     if testing:
#         folder_add = folder_add + '_test'
    
#     corpus_out_dir = root+f"models{folder_add}/{name_corpus}/{cue}_{beta}_{weight}/sim{sim_num}" #FIXME !!!
#     os.makedirs(corpus_out_dir, exist_ok=True)
#     os.makedirs(root+'figs', exist_ok=True)
#     df_tim = pd.read_csv('/fs/clip-realspeech/projects/speech_in_noise/me_final/data/meta/tim_mel_512_128.csv')
#     stim_df = pd.read_csv('/fs/clip-realspeech/projects/speech_in_noise/me_final/data/meta/wustim_metadata.csv')

#     loaded_data = torch.load(root+f'data/{name_corpus}.pt',weights_only=False)
#     # loaded_data = get_data(df_tim, stim_df, filt=True, log_dur=True)
#     # num_labels = torch.unique(loaded_data['train_dataset'].tensors[1]).shape[0]
#     # if num_labels > 2:
#     #     N = 20 
#     # else:
#     #     N = 1
#     train_dataset = data2onehot(loaded_data['train_dataset'],N)
#     val_dataset = data2onehot(loaded_data['val_dataset'],N)
#     train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
#     val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

#     # Create model
#     model = LinearVAE(hdim=hdim,N=N).to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
#     # Train model
#     train_vae(model, train_loader, val_loader, optimizer, device, 
#                 cue=cue, weight=weight, epochs=epochs, beta=beta, 
#                 corpus_out_dir=corpus_out_dir, use_dec=use_dec)

    
# if __name__ == "__main__":
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--root", "-r", type=str, default="/fs/clip-projects/realspeech/projects/speech_in_noise/me_final/toy_model/", help="Root directory for data and models")
#     parser.add_argument("--name_corpus", "-n", type=str, default="timit", help="Corpus name for data loading")  
#     parser.add_argument("--weight", "-w", type=float, default=0.999, help="Weight for the upweighting filter, between 0 and 1")
#     parser.add_argument("--beta", "-b", type=float, default=1.0, help="Weight for the KL divergence term")
#     parser.add_argument("--epochs", "-e", type=int, default=100, help="Number of training epochs")
#     parser.add_argument("--batch_size", "-bs", type=int, default=16, help="Batch size for training")
#     parser.add_argument("--learning_rate", "-lr", type=float, default=1e-3, help="Learning rate for the optimizer")
#     parser.add_argument("--cue", "-c", type=str, choices=["duration", "formants", "none"], default="none")
#     parser.add_argument("--sim_num", "-sn", type=int, default=1, help="Simulation number")
#     parser.add_argument("--filt", action='store_true', help="Only ae and eh used in training")
#     parser.add_argument("--dec", action='store_true',
#                         help="Add decision-model loss to the VAE objective")
#     parser.add_argument("--testing", action='store_true', help="Run in testing mode")

#     args = parser.parse_args()
#     print(args)
#     print("Using CUDA:", torch.cuda.is_available())
#     main(args)