import os
import random
import argparse

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from tqdm import tqdm
from src.config import load_config
from src.render import build_walls_spec, sample_ball_position, render_scene

cfg = None

def generate_dataset(out_folder, num, seed):
    rng = random.Random(seed)

    pygame.init()
    try:
        ppm = cfg["ppm"]
        w = cfg["w"]
        h = cfg["h"]
        wall_thickness = cfg["wall_thickness"]
        ball_radius = cfg["ball_radius"]

        surf_w, surf_h = int(w * ppm), int(h * ppm)
        screen = pygame.Surface((surf_w, surf_h))

        walls_spec = build_walls_spec(w, h, wall_thickness)

        os.makedirs(out_folder, exist_ok=True)

        print(f"Generating {num} frames.")
        for i in tqdm(range(num), desc=f"Generating {out_folder}"):
            pos = sample_ball_position(rng, w, h, ppm, ball_radius, wall_thickness)
            render_scene(screen, pos, walls_spec, ppm, ball_radius)

            out_path = os.path.join(out_folder, f"frame_{i:03d}.png")
            pygame.image.save(screen, out_path)

        print(f"Saved {num} frames to: {out_folder}")
    finally:
        pygame.quit()


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate ball-in-box image dataset (pygame offscreen)."
    )
    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--out_folder", type=str, default="./vae_data", help="Output folder.")
    p.add_argument("--num", type=int, default=5000, help="Number of frames to generate.")
    p.add_argument("--seed", type=int, default=42, help="Random seed (for reproducibility).")

    return p.parse_args()

def main():
    args = parse_args()

    global cfg
    cfg = load_config(args.config)

    generate_dataset(
        out_folder=args.out_folder,
        num=args.num,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()
