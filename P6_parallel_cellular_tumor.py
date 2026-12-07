import math
import os
import random
from multiprocessing import Pool

SIZE = 64              # the scan is SIZE x SIZE cells
MAX_STEPS = 20         # maximum number of parallel update steps
SEED_THRESHOLD = 0.80  # a cell this bright is a tumor seed
GROW_THRESHOLD = 0.55  # a neighbouring cell this bright can be absorbed into the tumor
MIN_TUMOR_NEIGHBOURS = 3


def generate_scan(size=SIZE, seed=7):
    """Synthetic scan: healthy tissue (~0.2), an organ (~0.45) and a tumor (~0.9) + noise."""
    random.seed(seed)
    cx = cy = size // 2
    tx, ty, tr = int(size * 0.68), int(size * 0.32), 5
    scan = []
    for y in range(size):
        row = []
        for x in range(size):
            value = 0.20
            if (x - cx) ** 2 + (y - cy) ** 2 <= (size * 0.38) ** 2:
                value = 0.45
            if (x - tx) ** 2 + (y - ty) ** 2 <= tr ** 2:
                value = 0.90
            value = min(1.0, max(0.0, value + random.gauss(0.0, 0.04)))
            row.append(value)
        scan.append(row)
    return scan


def update_rows(args):
    """Cell rule applied to one band of rows; run by a separate worker process."""
    row_start, row_end, states, scan = args
    n = len(states)
    new_rows = []
    for r in range(row_start, row_end):
        new_row = []
        for c in range(n):
            tumor_neighbours = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n and states[rr][cc] == 1:
                        tumor_neighbours += 1

            state = states[r][c]
            bright = scan[r][c] >= GROW_THRESHOLD
            if state == 0 and bright and tumor_neighbours >= MIN_TUMOR_NEIGHBOURS:
                state = 1                     # tumor grows into a bright neighbouring cell
            elif state == 1 and tumor_neighbours == 0 and scan[r][c] < GROW_THRESHOLD:
                state = 0                     # isolated weak cell is removed (noise)
            new_row.append(state)
        new_rows.append(new_row)
    return row_start, new_rows


def parallel_tumor_detection(scan, pool, workers):
    n = len(scan)
    # initial state: cells brighter than the seed threshold are tumor seeds
    states = [[1 if scan[r][c] >= SEED_THRESHOLD else 0 for c in range(n)] for r in range(n)]
    chunk = math.ceil(n / workers)

    steps_used = 0
    for step in range(1, MAX_STEPS + 1):
        tasks = [(start, min(start + chunk, n), states, scan) for start in range(0, n, chunk)]
        results = pool.map(update_rows, tasks)          # all bands updated in parallel

        next_states = [None] * n
        for start, rows in results:
            for offset, row in enumerate(rows):
                next_states[start + offset] = row

        steps_used = step
        changed = next_states != states
        states = next_states
        if not changed:                                 # stopping condition: no change
            break
    return states, steps_used


def summarise(mask):
    n = len(mask)
    tumor = [(r, c) for r in range(n) for c in range(n) if mask[r][c] == 1]
    count = len(tumor)
    stats = {"tumor_detected": count > 0, "tumor_cell_count": count,
             "area_percentage": round(count / (n * n) * 100, 3)}
    if count:
        cy = round(sum(r for r, _ in tumor) / count, 2)
        cx = round(sum(c for _, c in tumor) / count, 2)
        stats["centroid_(row,col)"] = (cy, cx)
        top = (min(r for r, _ in tumor), min(c for _, c in tumor))
        bottom = (max(r for r, _ in tumor), max(c for _, c in tumor))
        stats["bounding_box_(min,max)"] = (top, bottom)
    return stats


if __name__ == "__main__":
    workers = os.cpu_count() or 1
    scan = generate_scan()

    print("PARALLEL CELLULAR ALGORITHM - TUMOR DETECTION\n")
    print(f"Scan size: {SIZE} x {SIZE} cells | Max steps: {MAX_STEPS}")
    print(f"Seed threshold: {SEED_THRESHOLD} | Growth threshold: {GROW_THRESHOLD}\n")

    with Pool(processes=workers) as pool:
        mask, steps = parallel_tumor_detection(scan, pool, workers)

    stats = summarise(mask)
    print("--- Parallel Cellular Tumor Detection Report ---")
    print(f"cpu_cores_used: {workers}")
    print(f"steps_until_stable: {steps}")
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\nDetected region (downsampled 2x2, # = tumor):")
    for r in range(0, SIZE, 2):
        line = ""
        for c in range(0, SIZE, 2):
            block = mask[r][c] + mask[r][c + 1] + mask[r + 1][c] + mask[r + 1][c + 1]
            line += "#" if block >= 2 else "."
        print("  " + line)
