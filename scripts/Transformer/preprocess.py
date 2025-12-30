import json
import torch
import argparse

from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from src.config import load_config
from src.models.vae import VAE

def img_to_vec(data_json, model_path, latent_dim, out_json):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    vae = VAE(latent_dim=latent_dim).to(dev)
    vae.load_state_dict(torch.load(model_path, map_location=dev))
    encoder = vae.encoder
    encoder.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)
    ])

    with open(data_json, 'r') as f:
        samples = json.load(f)

    all_img_files = set()
    for s in samples:
        all_img_files.add(s['context'][0])
        for img_path in s['traj']:
            all_img_files.add(img_path)

    img2latent = {}
    with torch.no_grad():
        for img_path in tqdm(all_img_files, desc='Encoding images'):
            img = Image.open(img_path).convert('RGB')
            img = transform(img).unsqueeze(0).to(dev)
            mu, logvar = encoder(img)
            latent = mu.squeeze(0).cpu().numpy()
            img2latent[img_path] = latent

    def latent_to_str(latent):
        return ','.join([f'{x:.6f}' for x in latent])

    for s in samples:
        s['context'][0] = latent_to_str(img2latent[s['context'][0]])
        s['traj'] = [latent_to_str(img2latent[p]) for p in s['traj']]

    with open(out_json, 'w') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)

def parse_args():
    p = argparse.ArgumentParser(
        description="Convert images to latent vectors using a trained VAE."
    )

    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--data_json", type=str, default="./tf_img_data.json", help="Path to image data JSON file.")
    p.add_argument("--model_path", type=str, default="../VAE/vae_models/vae.pth", help="Path to trained VAE model.")
    p.add_argument("--out_json", type=str, default="./tf_vec_data.json", help="Path to output vector JSON file.")

    return p.parse_args()

def main():
    args = parse_args()

    cfg = load_config(args.config)

    img_to_vec(
        data_json=args.data_json,
        model_path=args.model_path,
        latent_dim=cfg["latent_dim"],
        out_json=args.out_json
    )

if __name__ == "__main__":
    main()
