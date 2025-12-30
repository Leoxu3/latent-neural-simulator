import torch
import os
import argparse

from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from src.config import load_config
from src.models.vae import VAE
from src.datasets.image_dataset import ImageDataset

BG_THRESH = 0.98
BETA = 1e-4
LR_ANNEAL = 10
MAX_GRAD_NORM = 1.0
SAVE_EVERY = 10

def vae_loss_function(recon_x, x, mu, logvar, alpha, beta):
    is_bg = (x > BG_THRESH).all(dim=1, keepdim=True)
    mask = (~is_bg).float()
    bg_loss = ((1-mask) * (x - recon_x).abs()).mean()
    fg_loss = (mask * (x - recon_x).abs()).mean()
    recon_loss = bg_loss + alpha * fg_loss

    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kld

def train(data_folder, model_folder, batch_size, epochs, latent_dim, lr, alpha, warmup_epochs):
    os.makedirs(model_folder, exist_ok=True)

    dataset = ImageDataset(data_folder)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = VAE(latent_dim=latent_dim).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = CosineAnnealingLR(opt, T_max=epochs, eta_min=lr / LR_ANNEAL)
    net.train()

    print(f"Start training on {dev} with {len(dataset)} images.")
    for ep in range(1, epochs+1):
        epoch_loss = 0.0
        beta = BETA * min(1.0, ep / warmup_epochs)

        batch_iter = tqdm(dataloader, desc=f"Epoch {ep}/{epochs}")
        for imgs in batch_iter:
            imgs = imgs.to(dev)

            recon, mu, logvar = net(imgs)
            loss = vae_loss_function(recon, imgs, mu, logvar, alpha=alpha, beta=beta)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=MAX_GRAD_NORM)
            opt.step()
            
            epoch_loss += loss.item() * imgs.size(0)
            batch_iter.set_postfix(loss=loss.item())

        epoch_loss /= len(dataset)
        sch.step()
        print(f"Epoch {ep:3d} | Loss: {epoch_loss:.6f} | LR: {sch.get_last_lr()[0]:.6f}")

        if ep % SAVE_EVERY == 0:
            save_path = f"{model_folder}/vae_ep{ep}.pth"
            torch.save(net.state_dict(), save_path)

    torch.save(net.state_dict(), f"{model_folder}/vae.pth")
    print(f"Training completed and model saved to {model_folder}/vae.pth")
def parse_args():
    p = argparse.ArgumentParser(
        description="Train a VAE on the ball-in-box image dataset."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_folder", type=str, default="./vae_data", help="Path to training data folder.")
    p.add_argument("--model_folder", type=str, default="./vae_models", help="Folder to save trained models.")
    p.add_argument("--batch_size", type=int, default=32, help="Training batch size.")
    p.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate.")
    p.add_argument("--alpha", type=float, default=60.0, help="Reconstruction loss weight for foreground.")
    p.add_argument("--warmup_epochs", type=int, default=15, help="Number of warmup epochs for KLD loss.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")

    return p.parse_args()

def main():
    args = parse_args()
    
    cfg = load_config(args.config)
    torch.manual_seed(args.seed)

    train(
        data_folder=args.data_folder,
        model_folder=args.model_folder,
        batch_size=args.batch_size,
        epochs=args.epochs,
        latent_dim=cfg["latent_dim"],
        lr=args.lr,
        alpha=args.alpha,
        warmup_epochs=args.warmup_epochs,
    )

if __name__ == "__main__":
    main()