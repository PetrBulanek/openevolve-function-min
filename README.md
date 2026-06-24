# function-min

Minimize a non-convex function with many local minima:

    f(x, y) = sin(x)·cos(y) + sin(x·y) + (x² + y²) / 20

`search_algorithm()` in `initial_program.py` searches for the `(x, y)` that
makes `f` smallest. The current implementation is a naive random search — the
goal is to improve it so it finds lower values. The global minimum is about
**−1.52** near `(-1.70, 0.68)`.
