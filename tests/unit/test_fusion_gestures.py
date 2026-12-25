"""EP.006 gesture selection logic on synthetic hand landmarks (no camera, no model).

These check the decision rules (dwell, owner exclusion, ambiguity, cooldown, re-arm, open palm, mirroring)
on geometrically constructed hands. They say nothing about how well MediaPipe finds real hands: that needs
the physical test.
"""
import math

import numpy as np

from backend.fusion.gestures import GestureSelector, features


def make_hand(wrist, direction_deg, ext=(False, True, False, False, False), scale=55.0, fan=False):
    """21 landmarks in pixels, fingers pointing along direction_deg (image coords, 0 = +x, 90 = down)."""
    mcps = {1: (-0.3, 0.2), 5: (-0.2, 1.0), 9: (0.0, 1.05), 13: (0.2, 1.0), 17: (0.38, 0.9)}
    fan_deg = {1: -35, 5: -14, 9: 0, 13: 12, 17: 24} if fan else {k: 0 for k in mcps}
    pts = np.zeros((21, 2))
    for f, k in enumerate((1, 5, 9, 13, 17)):
        m = np.array(mcps[k])
        a = math.radians(fan_deg[k])
        u = np.array([math.sin(a), math.cos(a)])          # local "up" for this finger
        pts[k] = m
        if ext[f]:
            seg = 0.3 if k == 1 else 0.35
            for j in (1, 2, 3):
                pts[k + j] = m + u * seg * j
        else:
            pts[k + 1] = m + 0.35 * u
            pts[k + 2] = m + 0.15 * u + np.array([0.05, 0])
            pts[k + 3] = m + 0.08 * u
    # rotate local +y onto direction, scale, translate
    th = math.radians(direction_deg)
    d = np.array([math.cos(th), math.sin(th)])
    n = np.array([-d[1], d[0]])
    img = np.array([wrist]) + scale * (pts[:, :1] * n + pts[:, 1:2] * d)
    world = np.c_[pts * 0.02, np.zeros(21)]
    return {"lm": img.tolist(), "world": world.tolist(), "score": 0.95}


def face(i, cx, cy, w=100):
    return {"id": i, "status": "TRACKING", "box": [cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2]}


def aim(wrist, target):
    return math.degrees(math.atan2(target[1] - wrist[1], target[0] - wrist[0]))


def run(sel, hands_fn, faces, current=None, seconds=1.0, hz=12, t0=0.0):
    fired, last = [], None
    for k in range(int(seconds * hz)):
        last = sel.update(t0 + k / hz, hands_fn(), faces, current)
        if last["fire"] is not None:
            fired.append(last["fire"])
            current = last["fire"]
    return fired, last


A, B = (200, 200), (600, 200)


def test_features_classify_point_and_palm():
    p = features(np.array(make_hand((300, 330), 0)["lm"]), np.array(make_hand((300, 330), 0)["world"]))
    assert p["pointing"] and p["reach"] > 0.95 and not p["open"]
    h = make_hand((300, 330), -90, ext=(True,) * 5, fan=True)
    o = features(np.array(h["lm"]), np.array(h["world"]))
    assert o["open"] and not o["pointing"]


def test_point_dwell_selects_the_other_face_not_the_pointer():
    sel = GestureSelector()
    wrist = (300, 330)
    hand = make_hand(wrist, aim(wrist, B))
    fired, _ = run(sel, lambda: [hand], [face(1, *A), face(2, *B)], seconds=1.0)
    assert fired == [2]


def test_brief_point_does_nothing():
    sel = GestureSelector()
    wrist = (300, 330)
    hand = make_hand(wrist, aim(wrist, B))
    fired, last = run(sel, lambda: [hand], [face(1, *A), face(2, *B)], seconds=0.4)
    assert fired == [] and last["state"] == "DWELL" and 0 < last["progress"] < 1


def test_pointing_between_two_faces_is_ambiguous():
    sel = GestureSelector()
    wrist = (300, 330)
    hand = make_hand(wrist, aim(wrist, (600, 215)))
    fired, last = run(sel, lambda: [hand], [face(1, *A), face(2, 600, 170), face(3, 600, 260)], seconds=1.5)
    assert fired == [] and last["state"] == "AMBIGUOUS"


def test_cooldown_and_rearm():
    sel = GestureSelector()
    wrist = (300, 330)
    hand = make_hand(wrist, aim(wrist, B))
    fs = [face(1, *A), face(2, *B), face(3, 600, 420)]
    fired, last = run(sel, lambda: [hand], fs, seconds=2.0)
    assert fired == [2] and last["state"] in ("ALREADY_SELECTED", "RELEASE_TO_REARM", "COOLDOWN")
    # immediately point at face 3 while still in cooldown: nothing
    hand3 = make_hand(wrist, aim(wrist, (600, 420)))
    fired, last = run(sel, lambda: [hand3], fs, current=2, seconds=0.9, t0=2.0)
    assert fired == []
    # release (no hand), then point again after the cooldown: selects 3
    run(sel, lambda: [], fs, current=2, seconds=0.5, t0=3.0)
    fired, _ = run(sel, lambda: [hand3], fs, current=2, seconds=1.0, t0=3.6)
    assert fired == [3]


def test_open_palm_beside_own_face_selects_self():
    sel = GestureSelector()
    hand = make_hand((690, 330), -90, ext=(True,) * 5, fan=True)   # raised beside face 2
    fired, _ = run(sel, lambda: [hand], [face(1, *A), face(2, *B)], seconds=0.9)
    assert fired == []                                  # palm needs 1.0 s
    fired, _ = run(sel, lambda: [hand], [face(1, *A), face(2, *B)], seconds=0.5, t0=0.9)
    assert fired == [2]


def test_mirrored_scene_selects_the_same_person():
    """The selector works in sensor coordinates; a mirrored copy of the scene must pick the same id."""
    W = 800
    wrist = (300, 330)
    hand = make_hand(wrist, aim(wrist, B))
    mir = {**hand, "lm": [[W - x, y] for x, y in hand["lm"]]}
    fm = [face(1, W - A[0], A[1]), face(2, W - B[0], B[1])]
    fired, _ = run(GestureSelector(), lambda: [mir], fm, seconds=1.0)
    assert fired == [2]


def test_two_people_raising_palms_at_once_selects_nobody():
    """Two open palms beside two different faces: the selector must not pick whichever hand MediaPipe lists
    first (brief scenario 10). It reports AMBIGUOUS, in either hand order, and selects nobody."""
    left = make_hand((290, 330), -90, ext=(True,) * 5, fan=True)     # raised beside face 1
    right = make_hand((690, 330), -90, ext=(True,) * 5, fan=True)    # raised beside face 2
    for order in ([left, right], [right, left]):
        sel = GestureSelector()
        fired, last = run(sel, lambda: order, [face(1, *A), face(2, *B)], seconds=2.0)
        assert fired == [] and last["state"] == "AMBIGUOUS"
    # each palm alone still selects its own face (the single-person case shown in the EP.006 demo)
    for hand, want in ((left, 1), (right, 2)):
        fired, _ = run(GestureSelector(), lambda: [hand], [face(1, *A), face(2, *B)], seconds=1.5)
        assert fired == [want]


def test_point_and_palm_naming_the_same_person_still_selects_them():
    """Not a conflict: A points at B while B raises a palm beside their own face."""
    wrist = (300, 330)
    point = make_hand(wrist, aim(wrist, B))
    palm = make_hand((690, 330), -90, ext=(True,) * 5, fan=True)
    fired, _ = run(GestureSelector(), lambda: [point, palm], [face(1, *A), face(2, *B)], seconds=1.5)
    assert fired == [2]
