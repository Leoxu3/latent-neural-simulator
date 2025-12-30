import torch
import os
import argparse
import torch.nn as nn
import torchvision.utils as vutils

from tqdm import tqdm
from torch.utils.data import DataLoader
from src.config import load_config
from src.models.vae import VAE
from src.datasets.image_dataset import ImageDataset

def eval(data_folder, model_path, latent_dim, batch_size, show_images, out_folder):
    dataset = ImageDataset(data_folder)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = VAE(latent_dim=latent_dim).to(dev)
    net.load_state_dict(torch.load(model_path, map_location=dev))
    net.eval()

    crit = nn.L1Loss()
    total_loss = 0.0

    os.makedirs(out_folder, exist_ok=True)

    print(f"Start evaluation on {dev} with {len(dataset)} images.")
    with torch.no_grad():
        for idx, imgs in enumerate(tqdm(dataloader, desc="Testing")):
            imgs = imgs.to(dev)
            mu, _ = net.encoder(imgs)
            recon = net.decoder(mu)
            loss = crit(recon, imgs)
            total_loss += loss.item() * imgs.size(0)

            if idx < show_images:
                orig_grid = vutils.make_grid((imgs.cpu()+1)/2, nrow=imgs.size(0))
                recon_grid = vutils.make_grid((recon.cpu()+1)/2, nrow=recon.size(0))
                vutils.save_image(orig_grid, f"{out_folder}/orig_{idx}.png")
                vutils.save_image(recon_grid, f"{out_folder}/recon_{idx}.png")

    avg_loss = total_loss / len(dataset)
    print(f"Test L1 Loss: {avg_loss:.6f}")

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate a trained VAE on the ball-in-box image dataset."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_folder", type=str, default="./vae_data", help="Path to evaluation data folder.")
    p.add_argument("--model_path", type=str, default="./vae_models/vae.pth", help="Path to the trained VAE model.")
    p.add_argument("--batch_size", type=int, default=4, help="Evaluation batch size.")
    p.add_argument("--show_images", type=int, default=5, help="Number of images to save reconstructions for visualization.")
    p.add_argument("--out_folder", type=str, default="./vae_results", help="Folder to save reconstruction results.")
    return p.parse_args()

def main():
    args = parse_args()
    
    cfg = load_config(args.config)

    eval(
        data_folder=args.data_folder,
        model_path=args.model_path,
        latent_dim=cfg["latent_dim"],
        batch_size=args.batch_size,
        show_images=args.show_images,
        out_folder=args.out_folder
    )

if __name__ == "__main__":
    main()
    