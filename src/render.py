import pygame

def build_walls_spec(w, h, wall_thickness):
    t = wall_thickness
    return [
        (w / 2, t, w / 2, t),
        (w / 2, h - t, w / 2, t),
        (t, h / 2, t, h / 2),
        (w - t, h / 2, t, h / 2),
    ]

def sample_ball_position(rng, w, h, ppm, ball_radius, wall_thickness):
    safe = ball_radius + 2 * wall_thickness
    x = rng.uniform(safe, w - safe)
    y = rng.uniform(safe, h - safe)
    return int(x * ppm), int(y * ppm)

def render_scene(screen, pos, walls, ppm, radius):
    screen.fill((255,255,255))

    for wall in walls:
        x, y, hw, hh = wall
        rect = pygame.Rect(
            int((x - hw) * ppm), int((y - hh) * ppm),
            int(hw * 2 * ppm), int(hh * 2 * ppm)
        )
        pygame.draw.rect(screen, (0,0,0), rect)

    pygame.draw.circle(screen, (200,0,0), pos, int(radius * ppm))