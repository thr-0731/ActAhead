import numpy as np

from streamrua.selfwatch.watch import Capture, Reference, check_spot, cut_off, erase, find_blob, locate


def cap(depth, rgb):
    return Capture(rgb, depth, np.eye(3), np.eye(4), 0, 0.0)


def scene():
    depth, rgb = np.full((40, 40), 1.0), np.full((40, 40, 3), 200, np.uint8)
    depth[10:20, 10:20], rgb[10:20, 10:20] = 0.95, 20
    mask = np.zeros((40, 40), bool)
    mask[10:20, 10:20] = True
    return depth, rgb, mask


def test_unchanged():
    d, c, m = scene()
    assert check_spot(Reference.of(cap(d, c), m), cap(d, c))[0] == "same"


def test_object_gone_reads_empty():
    d, c, m = scene()
    ref = Reference.of(cap(d, c), m)
    assert check_spot(ref, cap(np.full_like(d, 1.0), np.full_like(c, 200)))[0] == "empty"


def test_arm_in_front_is_not_a_move():
    d, c, m = scene()
    ref = Reference.of(cap(d, c), m)
    d2, c2 = d.copy(), c.copy()
    d2[:, 8:15], c2[:, 8:15] = 0.5, 120
    assert check_spot(ref, cap(d2, c2))[0] == "blocked"


def test_flat_object_gone_seen_by_colour():
    d, c, m = scene()
    d[10:20, 10:20] = 0.998
    ref = Reference.of(cap(d, c), m)
    assert check_spot(ref, cap(np.full_like(d, 1.0), np.full_like(c, 200)))[0] == "empty"


def test_locate_ignores_the_other_identical_object():
    det = lambda x: dict(center_xyz=(x, 0.0, 0.9))
    assert locate((0.0, 0, 0.9), [det(0.09), det(0.3)], [(0.3, 0, 0.9)]) == ("moved", det(0.09))
    assert locate((0.0, 0, 0.9), [det(0.3)], [(0.3, 0, 0.9)]) == ("lost", None)
    assert locate((0.0, 0, 0.9), [det(0.01)], [])[0] == "still"


def test_depth_holes_are_not_evidence():
    d, c, m = scene()
    ref = Reference.of(cap(d, c), m)
    d2 = np.full_like(d, 1.0)
    d2[10:20, 10:16] = 0.0
    assert check_spot(ref, cap(d2, np.full_like(c, 200)))[0] == "blocked"


def test_noise_does_not_look_like_a_move():
    d, c, m = scene()
    rng = np.random.default_rng(0)
    ref = Reference.of(cap(d + rng.normal(0, 0.005, d.shape), c), m)
    assert all(check_spot(ref, cap(d + rng.normal(0, 0.005, d.shape), c))[0] == "same" for _ in range(200))


def test_blob_is_the_lost_object_not_the_arm_or_a_stranger():
    d, c, m = scene()
    ground = erase(d, m)
    ref = Reference.of(cap(d, c), m, ground)
    d2, c2 = np.full_like(d, 1.0), np.full_like(c, 200)
    d2[24:34, 24:34], c2[24:34, 24:34] = 0.95, 20  # the object, elsewhere
    d2[:9, :], c2[:9, :] = 0.6, 120  # the arm
    d2[24:34, 2:12], c2[24:34, 2:12] = 0.95, (250, 10, 10)  # same size, other colour
    got = find_blob(ground, cap(d2, c2), ref, 100)
    assert got is not None and got[24:34, 24:34].sum() == got.sum() >= 90


def test_blob_says_nothing_when_the_object_is_not_visible():
    d, c, m = scene()
    d2, c2 = np.full_like(d, 1.0), np.full_like(c, 200)
    assert find_blob(erase(d, m), cap(d2, c2), Reference.of(cap(d, c), m, erase(d, m)), 100) is None


def test_blob_survives_overlap_with_the_old_spot():
    d, c, m = scene()
    d2, c2 = np.full_like(d, 1.0), np.full_like(c, 200)
    d2[14:24, 14:24], c2[14:24, 14:24] = 0.95, 20
    got = find_blob(erase(d, m), cap(d2, c2), Reference.of(cap(d, c), m, erase(d, m)), 100)
    assert got is not None and got.sum() >= 90


def test_cut_off_only_when_something_nearer_touches():
    d, c, m = scene()
    assert not cut_off(cap(d, c), m)
    d[8:22, 8:14] = 0.5
    assert cut_off(cap(d, c), m & (d > 0.6))


def test_big_object_covering_its_own_old_spot_has_moved():
    d, c = np.full((40, 40), 1.0), np.full((40, 40, 3), 200, np.uint8)
    m = np.zeros((40, 40), bool)
    m[5:30, 5:30] = True
    d[m], c[m] = 0.95, (150, 90, 40)  # low middle of a basket
    d[5:30, 5:13] = 0.88  # its raised rim
    ref = Reference.of(cap(d, c), m, erase(d, m))
    d2, c2 = np.roll(d, 9, axis=1), np.roll(c, 9, axis=1)
    assert check_spot(ref, cap(d2, c2), hand_far=True)[0] == "empty"
    assert check_spot(ref, cap(d2, c2))[0] == "blocked"  # with the hand nearby it could be the hand
    d2, c2 = d.copy(), c.copy()
    d2[:, 10:25], c2[:, 10:25] = 0.90, 245  # same height, but the arm's colour
    assert check_spot(ref, cap(d2, c2), hand_far=True)[0] == "blocked"
