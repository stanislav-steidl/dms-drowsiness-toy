import numpy as np

from dms.eval_drowsiness import select_threshold


def test_select_threshold():
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    labels = np.array([0, 0, 1, 1])
    thr = select_threshold(scores, labels)
    assert 0 <= thr <= 1
