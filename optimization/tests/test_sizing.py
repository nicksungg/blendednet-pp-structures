"""Checks of the independent sizing search that need no trained model: the sizing set and the thinner neighbours of the thickness window.
library_search_sizing.py reads its bundle and output folder from the command line, so placeholders are set before it is imported."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.argv = [sys.argv[0], "BUNDLE", "OUT"]
import library_search_sizing as L  # noqa: E402
from library_search import K  # noqa: E402


def test_sizing_set_has_common_subset_and_sobol_points():
    z, nc = L.sizing_set()
    assert z.shape == (657, 5) and nc == 101 == len(K)
    assert (z[:nc] == np.arange(101)[:, None]).all() and (L.mult(z[:nc, 0]) == K).all()   # all five on one level
    sub = z[nc:nc + 300]; raised = sub > 0
    assert ((raised.sum(1) >= 1) & (raised.sum(1) <= 4)).all()                             # one to four dimensions raised, the rest at the lower bound
    assert all(len(set(r[r > 0])) == 1 and r.max() % 10 == 0 for r in sub)                 # to one common level: 1.2, 1.4, ... 3.0
    assert len({tuple(r) for r in sub}) == 300 and z.min() == 0 and z.max() <= 100
    assert L.mult([0, 50, 100]).tolist() == [1.0, 2.0, 3.0]


def test_thinner_neighbour_never_goes_below_the_lower_bound():
    assert L.thinner((7, 0, 1, 2, 3, 10), 1) == (7, 0, 0, 1, 2, 9)
    assert L.thinner((7, 0, 1, 2, 3, 10), 2) == (7, 0, 0, 0, 1, 8)
    assert L.thinner((3, 0, 0, 0, 0, 0), 2) == (3, 0, 0, 0, 0, 0)
