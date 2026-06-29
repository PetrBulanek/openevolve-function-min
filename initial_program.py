# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    A simple random search algorithm that often gets stuck in local minima.

    Args:
        iterations: Number of iterations to run
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    lo, hi = bounds
    # Phase 1: Multi-start global exploration to locate promising basins
    n_explore = max(1, iterations // 3)
    xs = np.random.uniform(lo, hi, n_explore)
    ys = np.random.uniform(lo, hi, n_explore)
    vals = evaluate_function(xs, ys)
    best_idx = int(np.argmin(vals))
    best_x, best_y, best_value = xs[best_idx], ys[best_idx], vals[best_idx]

    # Keep a few top candidates to refine (avoids committing to one basin)
    n_candidates = min(5, n_explore)
    top_idx = np.argsort(vals)[:n_candidates]
    candidates = [(xs[i], ys[i], vals[i]) for i in top_idx]

    # Phase 2: Simulated-annealing-style local refinement on each candidate
    refine_iters = max(1, (iterations - n_explore) // (2 * n_candidates))
    span = hi - lo
    for cx, cy, cv in candidates:
        x, y, v = cx, cy, cv
        step = span * 0.1
        for i in range(refine_iters):
            # Adaptive shrinking step size
            step = span * 0.1 * (1.0 - i / max(1, refine_iters)) + span * 0.001
            nx = np.clip(x + np.random.normal(0, step), lo, hi)
            ny = np.clip(y + np.random.normal(0, step), lo, hi)
            nv = evaluate_function(nx, ny)
            if nv < v:
                x, y, v = nx, ny, nv
        if v < best_value:
            best_x, best_y, best_value = x, y, v

    # Phase 3: Coordinate descent polish on the global best
    polish_iters = max(1, iterations - n_explore - refine_iters * n_candidates)
    step = span * 0.01
    for _ in range(polish_iters):
        improved = False
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
            nx = np.clip(best_x + dx, lo, hi)
            ny = np.clip(best_y + dy, lo, hi)
            nv = evaluate_function(nx, ny)
            if nv < best_value:
                best_x, best_y, best_value = nx, ny, nv
                improved = True
        if not improved:
            step *= 0.5  # refine resolution when stuck
            if step < span * 1e-6:
                break

    return best_x, best_y, float(best_value)


# EVOLVE-BLOCK-END


# This part remains fixed (not evolved)
def evaluate_function(x, y):
    """The complex function we're trying to minimize"""
    return np.sin(x) * np.cos(y) + np.sin(x * y) + (x**2 + y**2) / 20


def run_search():
    x, y, value = search_algorithm()
    return x, y, value


if __name__ == "__main__":
    x, y, value = run_search()
    print(f"Found minimum at ({x}, {y}) with value {value}")
