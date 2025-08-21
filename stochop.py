'''stochastic optimization model
Basically what this does is it used a monte carlo simulation
to simulate dispersion of a golf shot, calculates strokes to hole out
at each landing spot and then uses a simple SPSA-like optimizer
to find the best aim point on the green. The SPSA optimizer uses pseudo-gradients 
and tests a couple spots to find the best starting spot.'''

import math, random
import numpy as np

# find pin in the grid (0 = pin)
def find_pin(grid):
    for r, row in enumerate(grid):
        for c, v in enumerate(row):
            if v == 0:
                return r, c
    raise ValueError("no pin found lol")

# keep coords inside the grid
def clamp(grid, r, c):
    r = int(max(0, min(len(grid)-1, round(r))))
    c = int(max(0, min(len(grid[0])-1, round(c))))
    return r, c

# distance in ft between two cells
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

# simple strokes-to-hole model
def putt_strokes(ft):
    make = 1 / (1 + math.exp(0.2*(ft-8)))  # prob of sinking
    three = 0.3 / (1 + math.exp(-0.15*(ft-35)))
    return make*1 + (1-make)*2 + three

def chip_strokes(ft, lie):
    base = 0.9 + 0.035*math.sqrt(ft) + 0.08*math.log(1+ft)
    add = {1:0,2:0.05,3:0.12,4:0.25}.get(lie,0)
    return base+add

def strokes_from(grid, rc):
    pin = find_pin(grid)
    cell = grid[rc[0]][rc[1]]
    d = dist(rc, pin)
    if cell==1 or cell==0: return putt_strokes(d)
    if cell in (2,3,4): return chip_strokes(d, cell)
    if cell==5: return 10
    return chip_strokes(d,3)

# dispersion model
class Dispersion:
    base = {
        "pro": (8,10),
        "scratch": (10,12),
        "+5hdcp": (7,9),
        "5hdcp": (13,16)
    }
    def __init__(self, dist_yd, ability):
        sx, sy = self.base.get(ability, (10,12))
        scale = dist_yd/150
        self.sx, self.sy = sx*scale, sy*scale
    def sample(self, rng):
        return rng.gauss(0,self.sx), rng.gauss(0,self.sy)

# monte carlo simulator
class Sim:
    def __init__(self, grid, ability, dist_yd, n=2000):
        self.grid=grid
        self.disp=Dispersion(dist_yd, ability)
        self.n=n
    def run(self, aim, seed=42):
        rng=random.Random(seed)
        tot=0
        for _ in range(self.n):
            dx,dy=self.disp.sample(rng)
            rr,cc=clamp(self.grid, aim[0]+dy, aim[1]+dx)
            cell=self.grid[rr][cc]
            if cell==5:
                tot+=1+strokes_from(self.grid, (rr,cc))
            else:
                tot+=strokes_from(self.grid, (rr,cc))
        return tot/self.n

# optimizer (SPSA-ish) with a quick coarse scan first
def optimize(cfg):
    grid, ability, dist_yd = cfg["green"], cfg["ability"], cfg["distance"]

    # fast scan: low samples; refine: high samples
    scan_samples = int(cfg.get("scan_samples", 80))    # 50–100 is fine
    refine_samples = int(cfg.get("refine_samples", 2000))
    iters = int(cfg.get("iters", 40))

    sim_scan = Sim(grid, ability, dist_yd, n=scan_samples)
    sim_ref  = Sim(grid, ability, dist_yd, n=refine_samples)

    pin = find_pin(grid)

    # coarse scan ~ every 5–6 squares (skip penalty)
    rows, cols = len(grid), len(grid[0])
    stride = max(1, round(min(rows, cols) / 6))
    candidates = []

    # always include the pin
    candidates.append((pin, sim_scan.run(pin, seed=7)))

    for r in range(0, rows, stride):
        for c in range(0, cols, stride):
            if grid[r][c] == 5:
                continue
            if (r, c) == pin:
                continue
            f = sim_scan.run((r, c), seed=11)
            candidates.append(((r, c), f))

    # best coarse point becomes start
    theta, _ = min(candidates, key=lambda x: x[1])
    theta = [float(theta[0]), float(theta[1])]

    # best tracker using high-fidelity sim
    best_rc = (int(round(theta[0])), int(round(theta[1])))
    best_val = sim_ref.run(best_rc, seed=21)

    for k in range(iters):
        # step sizes
        ck = 2 / (k + 10) ** 0.1
        ak = 1.2 / (k + 10) ** 0.6

        # random +/- per axis
        dr = [1, -1][random.randint(0, 1)]
        dc = [1, -1][random.randint(0, 1)]

        # make +/- points and clamp
        plus = clamp(grid, theta[0] + ck * dr, theta[1] + ck * dc)
        minus = clamp(grid, theta[0] - ck * dr, theta[1] - ck * dc)

        # common random numbers within iter; new seed each iter
        seed_iter = 1000 + k
        f_plus = sim_ref.run(plus, seed=seed_iter)
        f_minus = sim_ref.run(minus, seed=seed_iter)

        # gradient estimate (SPSA)
        g_r = (f_plus - f_minus) / (2 * ck * dr)
        g_c = (f_plus - f_minus) / (2 * ck * dc)

        # take a step
        theta[0] -= ak * g_r
        theta[1] -= ak * g_c
        theta = list(clamp(grid, *theta))

        # check current with a fresh-ish seed
        f_curr = sim_ref.run((theta[0], theta[1]), seed=seed_iter + 17)
        if f_curr < best_val:
            best_val = f_curr
            best_rc = (int(round(theta[0])), int(round(theta[1])))

    return {"aim": best_rc, "exp_strokes": best_val, "pin": pin}