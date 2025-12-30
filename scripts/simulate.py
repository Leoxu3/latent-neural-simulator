import argparse
import random
import numpy as np
import torch
import pygame
import imageio

from PIL import Image
from torchvision import transforms
from src.config import load_config
from src.render import build_walls_spec
from src.models.vae import VAE
from src.models.transformer import BallTransformer

cfg = None

FPS = 20
MAX_VELOCITY = 100

def construct_scene(bx, by):
    pygame.init()

    ppm = cfg["ppm"]
    w = cfg["w"]
    h = cfg["h"]
    wall_thickness = cfg["wall_thickness"]
    ball_radius = cfg["ball_radius"]

    surf_w, surf_h = int(w * ppm), int(h * ppm)
    screen = pygame.Surface((surf_w, surf_h))

    walls_spec = build_walls_spec(w, h, wall_thickness)

    screen.fill((255, 255, 255))
    for wall in walls_spec:
        x, y, hw, h = wall
        rect = pygame.Rect(
            int((x - hw) * ppm), int((y - h) * ppm),
            int(hw * 2 * ppm), int(h * 2 * ppm)
        )
        pygame.draw.rect(screen, (0, 0, 0), rect)

    pos = (int(bx * ppm), int(by * ppm))
    pygame.draw.circle(screen, (200, 0, 0), pos, int(ball_radius * ppm))

    arr = pygame.surfarray.array3d(screen)
    arr = np.transpose(arr, (1, 0, 2))
    pil_img = Image.fromarray(arr)
    return pil_img

def pil_to_latent(pil_img, encoder, dev):
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x * 2 - 1)
    ])
    with torch.no_grad():
        x = transform(pil_img).unsqueeze(0).to(dev)
        mu, logvar = encoder(x)
        latent = mu.squeeze(0).detach().cpu().numpy().astype(np.float32)
    return latent

@torch.no_grad()
def generate(context, net, dev, steps, latnet_dim):
    context = context.to(dev)
    hist = torch.empty(1, 0, latnet_dim, device=dev)
    preds_list = []
    for _ in range(steps):
        out_full = net(context, hist)
        y_t = out_full[:, -1, :]
        preds_list.append(y_t)
        hist = torch.cat([hist, y_t.unsqueeze(1)], dim=1)
    preds = torch.stack(preds_list, dim=1).detach().cpu()
    return preds

def latent_to_frame_uint8(latent_1xD, decoder, dev):
    with torch.no_grad():
        z = latent_1xD.to(dev)
        recon = decoder(z)
        recon = (recon + 1) / 2
        img = recon.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        img = (img * 255.0 + 0.5).astype(np.uint8)
    return img

def pil_to_uint8_256(pil_img):
    pil256 = pil_img.convert("RGB").resize((256, 256), Image.BILINEAR)
    return np.array(pil256, dtype=np.uint8)

def validate_or_raise(x, y, vx, vy):
    w = cfg["w"]
    wall_thickness = cfg["wall_thickness"]
    ball_radius = cfg["ball_radius"]

    safe_bound = w - 2 * (2 * wall_thickness + ball_radius)
    if not (0 <= x <= safe_bound):
        raise ValueError(f"x={x} is out of bounds")
    if not (0 <= y <= safe_bound):
        raise ValueError(f"y={y} is out of bounds")
    if not (-MAX_VELOCITY <= vx <= MAX_VELOCITY):
        raise ValueError(f"vx={vx} is out of bounds")
    if not (-MAX_VELOCITY <= vy <= MAX_VELOCITY):
        raise ValueError(f"vy={vy} is out of bounds")

def parse_args():
    p = argparse.ArgumentParser(
        description="Simulate ball-in-box trajectory using trained Transformer and VAE models."
    )

    p.add_argument("-x", type=float, help="Initial x position of the ball.")
    p.add_argument("-y", type=float, help="Initial y position of the ball.")
    p.add_argument("-vx", type=float, help="Initial x velocity of the ball.")
    p.add_argument("-vy", type=float, help="Initial y velocity of the ball.")
    p.add_argument("--frames", type=int, default=100, help="Number of frames to simulate.")
    p.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--transformer", required=True, help="Path to the trained Transformer model weights.")
    p.add_argument("--vae", required=True, help="Path to the trained VAE model weights.")
    p.add_argument("--out", type=str, default="./output.mp4", help="Output video file path.")
    p.add_argument("--seed", type=int, help="Random seed for reproducibility.")

    return p.parse_args()

def main():
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    global cfg
    cfg = load_config(args.config)
    w = cfg["w"]
    h = cfg["h"]
    wall_thickness = cfg["wall_thickness"]
    ball_radius = cfg["ball_radius"]
    latent_dim = cfg["latent_dim"]

    validate_or_raise(
        args.x if args.x is not None else w / 2,
        args.y if args.y is not None else h / 2,
        args.vx if args.vx is not None else 0.0,
        args.vy if args.vy is not None else 0.0
    )

    safe = ball_radius + 2 * wall_thickness
    x = args.x + safe if args.x is not None else random.uniform(safe, w - safe)
    y = args.y + safe if args.y is not None else random.uniform(safe, h - safe)
    vx = args.vx if args.vx is not None else random.uniform(-MAX_VELOCITY, MAX_VELOCITY)
    vy = args.vy if args.vy is not None else random.uniform(-MAX_VELOCITY, MAX_VELOCITY)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    vae = VAE(latent_dim=cfg["latent_dim"]).to(dev)
    vae.load_state_dict(torch.load(args.vae, map_location=dev))
    vae.eval()
    
    transformer = BallTransformer(latent_dim=latent_dim).to(dev)
    transformer.load_state_dict(torch.load(args.transformer, map_location=dev))
    transformer.eval()
    print(f"[OK] Models loaded on device: {dev}")

    encoder = vae.encoder
    decoder = vae.decoder

    init_pil = construct_scene(x, y)
    init_latent = pil_to_latent(init_pil, encoder, dev)

    context_np = np.concatenate([init_latent, np.array([vx, vy], dtype=np.float32)]).astype(np.float32)
    context = torch.from_numpy(context_np).unsqueeze(0)

    preds = generate(context, transformer, dev, steps=args.frames, latnet_dim=latent_dim)

    writer = imageio.get_writer(
        args.out,
        fps=FPS,
        codec="libx264",
        format="FFMPEG",
        pixelformat="yuv420p"
    )

    init_frame = pil_to_uint8_256(init_pil)
    writer.append_data(init_frame)

    T = preds.size(1)
    for t in range(T):
        latent_t = preds[:, t, :]
        frame = latent_to_frame_uint8(latent_t, decoder, dev)
        writer.append_data(frame)

    writer.close()

    print(f"[OK] Video saved to {args.out}")
    print(f"Init pos=({x:.3f}, {y:.3f}), vel=({vx:.3f}, {vy:.3f}), frames={args.frames}")


if __name__ == "__main__":
    main()
