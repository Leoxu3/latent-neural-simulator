import torch
import os
import torch.nn as nn
import argparse

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from src.config import load_config
from src.models.transformer import BallTransformer
from src.datasets.latent_dataset import LatentDataset

LR_ANNEAL = 100
SAVE_EVERY = 100

def train(data_json, model_folder, batch_size, epochs, latent_dim, lr):
    os.makedirs(model_folder, exist_ok=True)

    dataset = LatentDataset(data_json)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = BallTransformer(latent_dim=latent_dim).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    sch = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / LR_ANNEAL)
    crit = nn.MSELoss()
    net.train()

    print(f"Start training on {dev} with {len(dataset)} runs.")
    for ep in range(1, epochs + 1):
        total_loss = 0
        
        batch_iter = tqdm(dataloader, desc=f"Epoch {ep}/{epochs}")
        for runs in batch_iter:
            context = runs['context'].to(dev)
            traj    = runs['traj'].to(dev)
            input_traj = traj[:, :-1, :]

            pred = net(context, input_traj)
            loss = crit(pred, traj)
            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += loss.item()
            batch_iter.set_postfix(loss=loss.item())

        sch.step()
        print(f"Epoch {ep:02d} | Loss: {total_loss / len(dataloader):.6f} | LR: {sch.get_last_lr()[0]:.6f}")

        if ep % SAVE_EVERY == 0:
            save_path = f"{model_folder}/base_ep{ep}.pth"
            torch.save(net.state_dict(), save_path)

    torch.save(net.state_dict(), f"{model_folder}/base.pth")
    print(f"Training completed and model saved to {model_folder}/base.pth")

def parse_args():
    p = argparse.ArgumentParser(
        description="Train Transformer model on ball-in-box trajectory data."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_json", type=str, default="./tf_vec_data.json", help="Path to training data JSON.")
    p.add_argument("--model_folder", type=str, default="./transformer_models", help="Folder to save trained models.")
    p.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    p.add_argument("--epochs", type=int, default=1000, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return p.parse_args()

def main():
    args = parse_args()

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)

    train(
        data_json=args.data_json,
        model_folder=args.model_folder,
        batch_size=args.batch_size,
        epochs=args.epochs,
        latent_dim=cfg["latent_dim"],
        lr=args.lr,
    )

if __name__ == "__main__":
    main()