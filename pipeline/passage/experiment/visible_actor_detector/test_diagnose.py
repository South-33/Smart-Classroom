import numpy as np

from pipeline.passage.experiment.visible_actor_detector.diagnose import greedy_credit


def test_person_box_credit_one_to_one_with_duplicate_detection():
    truth = np.array([[0, 0, 100, 100]], np.float32)
    pred = np.array([[0, 0, 100, 100], [2, 2, 99, 99]], np.float32)
    assert greedy_credit(truth, pred) == (1, 1, 0)


def test_no_truth_never_gains_credit():
    empty = np.zeros((0, 4), np.float32)
    box = np.array([[0, 0, 10, 10]], np.float32)
    assert greedy_credit(empty, box) == (0, 1, 0)
    assert greedy_credit(empty, empty) == (0, 0, 0)
    assert greedy_credit(box, empty) == (0, 0, 1)
