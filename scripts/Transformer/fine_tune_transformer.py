import torch
import os
import torch.nn as nn
import argparse

from torch.utils.data import DataLoader
from tqdm import tqdm
from src.config import load_config
from src.models.transformer import BallTransformer
from src.datasets.latent_dataset import LatentDataset

MAX_GRAD_NORM = 1.0
SAVE_EVERY = 5

def train(data_json, model_folder, model_path, batch_size, epochs, latent_dim, lr, K, stop_grad_history):
    os.makedirs(model_folder, exist_ok=True)

    dataset = LatentDataset(data_json)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = BallTransformer(latent_dim=latent_dim).to(dev)
    net.load_state_dict(torch.load(model_path, map_location=dev))
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    crit = nn.MSELoss()
    net.train()

    print(f"Start training on {dev} with {len(dataset)} runs.")
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        k = min(K, ep)

        batch_iter = tqdm(dataloader, desc=f"Epoch {ep}/{epochs}")
        for runs in batch_iter:
            context = runs["context"].to(dev)
            traj = runs["traj"].to(dev)
            B, T, D = traj.shape

            if T < k:
                continue

            opt.zero_grad(set_to_none=True)

            num_windows = T - k + 1
            batch_loss_sum = 0.0

            for t in range(0, num_windows):
                hist = traj[:, :t, :]

                preds_k = []
                cur_hist = hist
                for _ in range(k):
                    out_full = net(context, cur_hist)
                    y_t = out_full[:, -1, :]
                    preds_k.append(y_t)

                    feed = y_t.detach() if stop_grad_history else y_t
                    cur_hist = torch.cat([cur_hist, feed.unsqueeze(1)], dim=1)

                preds_k = torch.stack(preds_k, dim=1)
                target = traj[:, t : t + k, :]

                loss_win = crit(preds_k, target)
                (loss_win / num_windows).backward()
                batch_loss_sum += loss_win.item()

            loss_batch = batch_loss_sum / num_windows
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=MAX_GRAD_NORM)

            opt.step()
            total_loss += loss_batch
            batch_iter.set_postfix(loss=loss_batch)

        print(f"Epoch {ep:02d} | Loss: {total_loss / len(dataloader):.6f} | K: {k}")
        if ep % SAVE_EVERY == 0:
            save_path = f"{model_folder}/unrolled_ep{ep}.pth"
            torch.save(net.state_dict(), save_path)

    torch.save(net.state_dict(), f"{model_folder}/unrolled.pth")
    print(f"Training completed and model saved to {model_folder}/unrolled.pth")

def parse_args():
    p = argparse.ArgumentParser(
        description="Train Transformer model on ball-in-box trajectory data."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_json", type=str, default="./tf_vec_data.json", help="Path to training data JSON.")
    p.add_argument("--model_path", type=str, default="./transformer_models/base.pth", help="Path to the pre-trained model.")
    p.add_argument("--model_folder", type=str, default="./transformer_models", help="Folder to save trained models.")
    p.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    p.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=1e-5, help="Learning rate.")
    p.add_argument("--K", type=int, default=15, help="Unroll length K.")
    p.add_argument("--stop_grad_history", default=False, help="Stop gradient through history during unrolling.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return p.parse_args()

def main():
    args = parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)

    train(
        data_json=args.data_json,
        model_folder=args.model_folder,
        model_path=args.model_path,
        batch_size=args.batch_size,
        epochs=args.epochs,
        latent_dim=cfg["latent_dim"],
        lr=args.lr,
        K=args.K,
        stop_grad_history=args.stop_grad_history,
    )
    
if __name__ == "__main__":
    main()