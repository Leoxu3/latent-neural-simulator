import torch
import argparse
import torch.nn as nn

from tqdm import tqdm
from torch.utils.data import DataLoader
from src.config import load_config
from src.models.transformer import BallTransformer
from src.datasets.latent_dataset import LatentDataset

@torch.no_grad()
def eval_teacher_forced(data_json, model_path, batch_size, latent_dim):
    dataset = LatentDataset(data_json)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = BallTransformer(latent_dim=latent_dim).to(dev)
    net.load_state_dict(torch.load(model_path, map_location=dev))
    crit = nn.MSELoss()
    net.eval()

    total_loss = 0.0
    num_batches = 0
    all_preds = []

    print(f"Start teacher-forced evaluation on {dev} with {len(dataset)} runs.")
    for batch in tqdm(loader, desc="Eval (teacher-forced)"):
        context = batch['context'].to(dev)
        traj    = batch['traj'].to(dev)
        input_traj = traj[:, :-1, :]

        preds = net(context, input_traj)
        all_preds.append(preds.detach().cpu())

        loss = crit(preds, traj)
        total_loss  += loss.item()
        num_batches += 1

    avg_mse = total_loss / num_batches
    print(f"Teacher-forced Eval MSE: {avg_mse:.6f}")

@torch.no_grad()
def eval_autoregressive(data_json, model_path, batch_size, latent_dim):
    dataset = LatentDataset(data_json)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = BallTransformer(latent_dim=latent_dim).to(dev)
    net.load_state_dict(torch.load(model_path, map_location=dev))
    crit = nn.MSELoss()
    net.eval()

    total_loss = 0.0
    num_batches = 0
    all_preds = []

    print(f"Start autoregressive evaluation on {dev} with {len(dataset)} runs.")
    for batch in tqdm(loader, desc="Eval (autoregressive)"):
        context = batch['context'].to(dev)
        traj    = batch['traj'].to(dev)
        B, T, D = traj.shape

        hist = torch.empty(B, 0, D, device=dev)
        preds_list = []

        for t in range(T):
            out_full = net(context, hist)
            y_t = out_full[:, -1, :]
            preds_list.append(y_t)

            hist = torch.cat([hist, y_t.unsqueeze(1)], dim=1)

        preds = torch.stack(preds_list, dim=1)
        all_preds.append(preds.detach().cpu())

        loss = crit(preds, traj)
        total_loss  += loss.item()
        num_batches += 1

    avg_mse = total_loss / num_batches
    print(f"Autoregressive Eval MSE: {avg_mse:.6f}")

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate a trained Transformer model on ball-in-box trajectory data."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_json", type=str, default="./tf_vec_data.json", help="Path to evaluation data JSON.")
    p.add_argument("--model_path", type=str, default="./transformer_models/base.pth", help="Path to the trained Transformer model.")
    p.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size.")

    return p.parse_args()

def main():
    args = parse_args()
    
    cfg = load_config(args.config)

    eval_teacher_forced(
        data_json=args.data_json,
        model_path=args.model_path,
        batch_size=args.batch_size,
        latent_dim=cfg["latent_dim"],
    )

    eval_autoregressive(
        data_json=args.data_json,
        model_path=args.model_path,
        batch_size=args.batch_size,
        latent_dim=cfg["latent_dim"],
    )

if __name__ == "__main__":
    main()