import os, random
import json
import argparse

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame

from concurrent.futures import ProcessPoolExecutor, as_completed
from Box2D import b2World
from tqdm import tqdm
from src.config import load_config
from src.render import build_walls_spec, sample_ball_position, render_scene

cfg = None

MAX_WORKERS = 4
TIME_STEP   = 1 / 20
VEL_ITERS   = 6
POS_ITERS   = 2
WALL_DENSITY = 0
WALL_FRICTION = 0
WALL_RESTITUTION = 1
BALL_DENSITY = 1
BALL_FRICTION = 0
BALL_RESTITUTION = 1
MAX_IMPULSE = 10
NUM_STEPS = 100

def simulate_one_run(out_folder, run_id, seed):
    pygame.init()
    try:
        ppm = cfg["ppm"]
        w = cfg["w"]
        h = cfg["h"]
        wall_thickness = cfg["wall_thickness"]
        ball_radius = cfg["ball_radius"]

        surf_w, surf_h = int(w * ppm), int(h * ppm)
        screen = pygame.Surface((surf_w, surf_h))

        rng = random.Random(seed)

        world = b2World(gravity=(0, 0), doSleep=True)

        walls_spec = build_walls_spec(w, h, wall_thickness)

        for x, y, hw, hh in walls_spec:
            body = world.CreateStaticBody(position=(x, y))
            body.CreatePolygonFixture(box=(hw, hh), density=WALL_DENSITY, friction=WALL_FRICTION, restitution=WALL_RESTITUTION)

        x, y = sample_ball_position(rng, w, h, ppm, ball_radius, wall_thickness)

        ball = world.CreateDynamicBody(position=(x, y))
        ball.CreateCircleFixture(radius=ball_radius, density=BALL_DENSITY, friction=BALL_FRICTION, restitution=BALL_RESTITUTION)
        ball.bullet = True
        
        render_scene(screen, ball.position, walls_spec, ppm, ball_radius)
        context_path = os.path.join(out_folder, f'frame_{run_id:03d}_000.png')
        pygame.image.save(screen, context_path)

        impulse = (rng.uniform(-MAX_IMPULSE, MAX_IMPULSE), rng.uniform(-MAX_IMPULSE, MAX_IMPULSE))
        ball.ApplyLinearImpulse(impulse=impulse,
                                        point=ball.worldCenter,
                                        wake=True)

        vx0 = ball.linearVelocity.x * ppm
        vy0 = ball.linearVelocity.y * ppm

        traj = []

        for i in range(NUM_STEPS):
            world.Step(TIME_STEP, VEL_ITERS, POS_ITERS)
            render_scene(screen, ball.position, walls_spec, ppm, ball_radius)
            frame_path = os.path.join(out_folder, f'frame_{run_id:03d}_{i+1:03d}.png')
            pygame.image.save(screen, frame_path)
            traj.append(frame_path)

        sample = {
            'context': [context_path, vx0, vy0],
            'traj': traj
        }
        return sample
    finally:
        pygame.quit()


def generate_dataset(out_folder, out_json, num, seed):
    rng = random.Random(seed)
    
    jobs = [(run_id, rng.randint(0, 2**32-1)) for run_id in range(1, num+1)]

    samples = []
    os.makedirs(out_folder, exist_ok=True)
    for fname in os.listdir(out_folder):
        if fname.endswith('.png'):
            os.remove(os.path.join(out_folder, fname))

    print(f"Generating {num} runs in parallel.")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as exe:
        futures = {exe.submit(simulate_one_run, out_folder, rid, seed): rid for rid, seed in jobs}
        results_iter = as_completed(futures)
        results_iter = tqdm(results_iter, total=len(futures), desc=f'Generating {out_folder}')
        for fut in results_iter:
            rid = futures[fut]
            try:
                samples.append(fut.result())
            except Exception as e:
                print(f"Run {rid} failed: {e}")

    with open(out_json, 'w') as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(samples)} runs to: {out_json}")

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate ball-in-box image dataset with trajectories (pygame offscreen)."
    )
    p.add_argument("--config", type=str, default="../../configs/default.yaml", help="Path to YAML config.")
    p.add_argument("--out_folder", type=str, default="./tf_data", help="Output folder.")
    p.add_argument("--out_json", type=str, default="./tf_img_data.json", help="Output JSON file.")
    p.add_argument("--num", type=int, default=5000, help="Number of runs to generate.")
    p.add_argument("--seed", type=int, default=42, help="Random seed (for reproducibility).")

    return p.parse_args()

def main():
    args = parse_args()

    global cfg
    cfg = load_config(args.config)

    generate_dataset(
        out_folder=args.out_folder,
        out_json=args.out_json,
        num=args.num,
        seed=args.seed,
    )

if __name__ == "__main__":
    main()