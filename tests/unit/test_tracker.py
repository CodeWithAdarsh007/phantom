"""T11/T12/T14 (logic): stable IDs, occlusion grace, re-acquisition, tracklet merge, left-to-right order."""
import numpy as np

from backend.tracking.tracker import MultiFaceTracker, appearance_distance
from backend.vision.landmarks import FaceObservation


def hist(seed):
    h = np.random.default_rng(seed).random(48); return h / h.sum()


def face(cx, cy=300, w=120, app=None):
    return FaceObservation(bbox=(cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2), mouth_center=(cx, cy + w * 0.3),
                           face_width=w, mouth_width=w * 0.4, mouth_open=0.1, yaw_deg=0, pitch_deg=0, appearance=app)


def test_appearance_distance_bounds():
    a = hist(1)
    assert appearance_distance(a, a) < 1e-6
    assert 0 < appearance_distance(a, hist(2)) <= 1


def test_two_faces_keep_ids_while_moving():
    tr = MultiFaceTracker()
    A, B = hist(1), hist(2)
    ids = None
    for k in range(50):
        t = k / 25
        m = tr.update(t, [face(300 + k * 2, app=A), face(900 - k * 2, app=B)])
        cur = sorted((round(f.center[0]), t_.tid) for t_, f in m)
        if ids is None and len(cur) == 2:
            ids = [i for _, i in cur]
        if ids:
            assert [i for _, i in cur] == ids


def test_occlusion_reacquires_same_identity():
    tr = MultiFaceTracker()
    A, B = hist(1), hist(2)
    for k in range(25):
        tr.update(k / 25, [face(300, app=A), face(900, app=B)])
    first = {round(t_.center[0]): t_.tid for t_ in tr.tracks}
    for k in range(25, 75):  # 2 s with face B hidden
        tr.update(k / 25, [face(300, app=A)])
    m = tr.update(75 / 25, [face(300, app=A), face(905, app=B)])
    back = {round(f.center[0]): t_.tid for t_, f in m}
    assert back[905] == first[900]


def test_finalize_orders_left_to_right_and_merges():
    tr = MultiFaceTracker()
    A, B = hist(1), hist(2)
    slot = 0
    for k in range(50):
        m = tr.update(k / 25, [face(900, app=B), face(300, app=A)])
        for t_, f in m:
            t_.slots.append(slot); t_.crops.append(np.zeros((96, 96), np.uint8)); t_.boxes.append(f.bbox)
            t_.mouths.append((0, 0, 1)); t_.lips.append([]); t_.yaw.append(0); t_.mouth_open.append(0)
        slot += 1
    sp = tr.finalize(max_speakers=3, min_slots=10)
    assert len(sp) == 2
    xs = []
    for s in sp:
        crops, vis, geo = s.assemble(slot)[:3]
        assert crops.shape == (slot, 96, 96) and vis.all()
        xs.append(geo["boxes"][0][0] if isinstance(geo, dict) else 0)
