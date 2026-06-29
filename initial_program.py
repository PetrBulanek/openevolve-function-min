# EVOLVE-BLOCK-START
"""Function minimization example for OpenEvolve"""
import numpy as np


def search_algorithm(iterations=1000, bounds=(-5, 5)):
    """
    Hybrid multi-start optimizer: random restarts with local refinement
    (coordinate-descent style adaptive step search) to escape local minima.

    Args:
        iterations: Total evaluation budget
        bounds: Bounds for the search space (min, max)

    Returns:
        Tuple of (best_x, best_y, best_value)
    """
    lo, hi = bounds
    best_x = np.random.uniform(lo, hi)
    best_y = np.random.uniform(lo, hi)
    best_value = evaluate_function(best_x, best_y)

    n_restarts = max(8, iterations // 100)
    budget_per = max(20, iterations // n_restarts)

    for _ in range(n_restarts):
        # Random start point
        x = np.random.uniform(lo, hi)
        y = np.random.uniform(lo, hi)
        val = evaluate_function(x, y)

        # Adaptive local refinement (pattern/coordinate search)
        step = (hi - lo) * 0.25
        for _ in range(budget_per):
            improved = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step),
                           (step, step), (-step, -step),
                           (step, -step), (-step, step)):
                nx = min(max(x + dx, lo), hi)
                ny = min(max(y + dy, lo), hi)
                nv = evaluate_function(nx, ny)
                if nv < val:
                    x, y, val = nx, ny, nv
                    improved = True
            if not improved:
                step *= 0.5  # shrink step when stuck
                if step < 1e-6:
                    break

        if val < best_value:
            best_value = val
            best_x, best_y = x, y

    return best_x, best_y, best_value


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
