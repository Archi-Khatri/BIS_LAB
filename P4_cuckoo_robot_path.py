import math

import numpy as np

# ---------- Problem: collision-free path for a robot from START to GOAL ----------
START = np.array([0.0, 0.0])
GOAL = np.array([10.0, 10.0])
WORKSPACE = (0.0, 10.0)                       # x and y limits (metres)
OBSTACLES = [                                 # (centre x, centre y, radius)
    (2.0, 4.0, 1.0),
    (4.5, 7.5, 1.3),
    (6.5, 4.5, 1.2),
    (8.0, 8.5, 0.9),
    (4.0, 2.0, 0.8),
]
SAFETY_MARGIN = 0.2                           # extra clearance around each obstacle (m)
N_WAYPOINTS = 4                               # intermediate points the robot must pass
SAMPLES_PER_SEGMENT = 20                      # points checked along each path segment

N_NESTS = 25                                  # number of nests (candidate paths)
PA = 0.25                                     # fraction of worst nests abandoned each step
MAX_ITER = 4000
STEP_SCALE = 0.1                              # step size for the Levy flight


def build_path(nest):
    """Full path = START + waypoints taken from the nest + GOAL."""
    waypoints = nest.reshape(N_WAYPOINTS, 2)
    return np.vstack([START, waypoints, GOAL])


def count_collisions(path):
    """Number of sampled points on the path that lie inside an obstacle (+ margin)."""
    hits = 0
    for p1, p2 in zip(path[:-1], path[1:]):
        for t in np.linspace(0.0, 1.0, SAMPLES_PER_SEGMENT):
            point = p1 + t * (p2 - p1)
            for ox, oy, r in OBSTACLES:
                if math.hypot(point[0] - ox, point[1] - oy) < r + SAFETY_MARGIN:
                    hits += 1
    return hits


def cost(nest):
    """Objective: path length + heavy penalty for every collision (lower is better)."""
    path = build_path(nest)
    length = sum(np.linalg.norm(p2 - p1) for p1, p2 in zip(path[:-1], path[1:]))
    return length + 100.0 * count_collisions(path)


def levy_flight(dim, beta=1.5):
    """Levy-distributed step (Mantegna's algorithm)."""
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = np.random.normal(0.0, sigma, dim)
    v = np.random.normal(0.0, 1.0, dim)
    return u / np.abs(v) ** (1 / beta)


def cuckoo_search(dim):
    lo, hi = WORKSPACE
    # Step 2: initialise a population of nests randomly
    nests = np.random.uniform(lo, hi, (N_NESTS, dim))
    # Step 3: calculate the fitness of each nest
    fitness = np.array([cost(n) for n in nests])
    best_idx = int(np.argmin(fitness))
    best_nest, best_fit = nests[best_idx].copy(), fitness[best_idx]

    for it in range(1, MAX_ITER + 1):
        # Step 4: select a cuckoo randomly and
        # Step 5: generate a new solution by Levy flight around the best nest
        i = np.random.randint(N_NESTS)
        new_nest = nests[i] + STEP_SCALE * levy_flight(dim) * (nests[i] - best_nest)
        new_nest = np.clip(new_nest, lo, hi)

        # Step 6: evaluate the new solution
        new_fit = cost(new_nest)

        # Step 7-8: compare with a randomly selected nest and replace it if better
        j = np.random.randint(N_NESTS)
        if new_fit < fitness[j]:
            nests[j], fitness[j] = new_nest, new_fit

        # Step 9: abandon the worst fraction of nests and build new ones
        n_abandon = int(PA * N_NESTS)
        for k in np.argsort(fitness)[-n_abandon:]:
            p, q = np.random.randint(N_NESTS, size=2)
            nests[k] = np.clip(nests[k] + np.random.rand() * (nests[p] - nests[q]), lo, hi)
            fitness[k] = cost(nests[k])

        # keep track of the best nest found so far
        if fitness.min() < best_fit:
            best_idx = int(np.argmin(fitness))
            best_nest, best_fit = nests[best_idx].copy(), fitness[best_idx]

        # Step 10: stopping condition (maximum iterations)
        if it % 1000 == 0:
            print(f"Iteration {it:04d}: best cost = {best_fit:.4f}")

    return best_nest, best_fit


if __name__ == "__main__":
    np.random.seed(42)

    print("CUCKOO SEARCH - ROBOT PATH PLANNING\n")
    print(f"Start: ({START[0]:.1f}, {START[1]:.1f}) | Goal: ({GOAL[0]:.1f}, {GOAL[1]:.1f})")
    print(f"Obstacles: {len(OBSTACLES)} | Waypoints: {N_WAYPOINTS} | Nests: {N_NESTS}\n")
    print("Running Cuckoo Search...\n")

    best_nest, best_cost = cuckoo_search(dim=N_WAYPOINTS * 2)
    path = build_path(best_nest)
    length = sum(np.linalg.norm(p2 - p1) for p1, p2 in zip(path[:-1], path[1:]))
    collisions = count_collisions(path)

    print("\n=== OPTIMAL PATH SOLUTION ===")
    print(f"Optimal path cost (length): {length:.4f}")
    print(f"Collision-free            : {'Yes' if collisions == 0 else 'No'}")
    print("\nWaypoint sequence:")
    for idx, (x, y) in enumerate(path):
        tag = "START" if idx == 0 else ("GOAL " if idx == len(path) - 1 else f"WP-{idx:02d}")
        print(f"  {tag}: (x = {x:7.4f}, y = {y:7.4f})")
