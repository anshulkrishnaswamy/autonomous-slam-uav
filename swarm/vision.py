"""Feature-based visual odometry between overlapping frames.

This is the real computer-vision part of the pipeline, in miniature:

  * a shading image is rendered from the geometry each frame sees, with a procedural surface texture
    so a detector has something to lock onto;
  * corners are found with a Harris response and non-maximum suppression;
  * corners are matched between two frames by normalised cross-correlation of their patches, with a
    ratio test and a mutual-best check;
  * the relative rotation and translation direction between the two frames come from the eight-point
    algorithm on normalised image coordinates, inside RANSAC, scored by the Sampson distance.

Two limits are real and are stated in ASSUMPTIONS.md. The translation from two views is only known up
to scale, because this is a monocular camera; the scale is taken from the fused GNSS/IMU position over
the same interval. And there is no bundle adjustment: the relative poses are chained, they are not
jointly optimised over all frames.
"""
import numpy as np
from .camera import RENDER_W, RENDER_H, SENSOR_W, SENSOR_H, FOV_H, FOV_V

PATCH = 5                       # patch half-size, so a 11 x 11 descriptor
MAX_CORNERS = 220
MIN_MATCHES = 12


def intrinsics():
    f = (SENSOR_W / 2.0) / np.tan(FOV_H / 2.0)
    return dict(fx=f, fy=f, cx=SENSOR_W / 2.0, cy=SENSOR_H / 2.0,
                rx=RENDER_W / SENSOR_W, ry=RENDER_H / SENSOR_H)


def shading_image(depth, hit, pos, cam):
    """A grey image of what the camera sees: inverse depth, surface slope and a procedural texture
    evaluated at the world point each pixel hits. Stands in for the image a real camera records."""
    from .camera import _rays
    dirs = _rays(cam)
    d = np.where(hit, depth, 0.0)
    inv = np.where(hit, 1.0 / np.maximum(d, 0.1), 0.0)
    base = np.clip(inv * 12.0, 0.0, 1.0)
    gx = np.zeros_like(base); gy = np.zeros_like(base)
    gx[:, 1:-1] = np.abs(base[:, 2:] - base[:, :-2])
    gy[1:-1, :] = np.abs(base[2:, :] - base[:-2, :])
    slope = np.clip(1.0 - 6.0 * (gx + gy), 0.0, 1.0)
    # world point of each pixel, for the texture
    px = pos[0] + dirs[..., 0] * d
    py = pos[1] + dirs[..., 1] * d
    pz = pos[2] + dirs[..., 2] * d
    tex = 0.5 + 0.30 * (np.sin(px * 3.1 + pz * 1.7) * np.cos(py * 2.6 - pz * 1.1)
                        + np.sin((px + py) * 2.2) * 0.7)
    img = 0.45 * base + 0.25 * slope + 0.30 * tex
    img = np.where(hit, img, 0.0)
    return np.clip(img * 255.0, 0, 255).astype(np.float32)


def harris(img, max_corners=MAX_CORNERS, margin=PATCH + 1):
    """Harris corner response, then a greedy non-maximum suppression over the strongest responses."""
    ix = np.zeros_like(img); iy = np.zeros_like(img)
    ix[:, 1:-1] = img[:, 2:] - img[:, :-2]
    iy[1:-1, :] = img[2:, :] - img[:-2, :]
    w = 2
    k = np.ones(2 * w + 1) / (2 * w + 1)
    sxx = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, ix * ix)
    syy = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, iy * iy)
    sxy = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, ix * iy)
    sxx = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, sxx)
    syy = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, syy)
    sxy = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, sxy)
    det = sxx * syy - sxy * sxy
    tr = sxx + syy
    r = det - 0.06 * tr * tr
    r[:margin, :] = r[-margin:, :] = 0.0
    r[:, :margin] = r[:, -margin:] = 0.0
    flat = r.ravel()
    idx = np.argpartition(flat, -max_corners * 6)[-max_corners * 6:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    pts = []
    taken = np.zeros(img.shape, bool)
    for k2 in idx:
        i, j = divmod(int(k2), img.shape[1])
        if taken[max(0, i - 4):i + 5, max(0, j - 4):j + 5].any():
            continue
        taken[i, j] = True
        pts.append((i, j))
        if len(pts) >= max_corners:
            break
    return np.array(pts, int)


def describe(img, pts):
    p = np.pad(img, PATCH, mode="edge")
    d = np.empty((len(pts), (2 * PATCH + 1) ** 2), np.float32)
    for n, (i, j) in enumerate(pts):
        patch = p[i:i + 2 * PATCH + 1, j:j + 2 * PATCH + 1].ravel()
        patch = patch - patch.mean()
        d[n] = patch / (np.linalg.norm(patch) + 1e-6)
    return d


def match(da, db, max_dist=45.0):
    """Mutual-best NCC matches with a ratio test. Returns (n, 2) index pairs into (a, b)."""
    if len(da) < MIN_MATCHES or len(db) < MIN_MATCHES:
        return np.zeros((0, 2), int)
    sim = da @ db.T                                   # (na, nb) cosine similarity
    best_b = sim.argmax(axis=1)
    best_a = sim.argmax(axis=0)
    pairs = []
    for a, b in enumerate(best_b):
        if best_a[b] != a:
            continue
        row = sim[a].copy()
        top = row[b]
        row[b] = -2.0
        second = row.max()
        if top < 0.62 or top - second < 0.01:         # weak peak or ambiguous: drop it
            continue
        pairs.append((a, b))
    return np.array(pairs, int) if pairs else np.zeros((0, 2), int)


def _normalise(pts):
    K = intrinsics()
    f = K["fx"]
    u = (pts[:, 1] + 0.5) / RENDER_W * SENSOR_W
    v = (pts[:, 0] + 0.5) / RENDER_H * SENSOR_H
    return np.stack([(u - K["cx"]) / f, (v - K["cy"]) / f, np.ones(len(pts))], axis=1)


def _essential(x1, x2):
    """Eight-point algorithm: least-squares essential matrix from normalised correspondences."""
    A = np.einsum("ij,ik->ijk", x1, x2).reshape(len(x1), 9)
    _, _, vt = np.linalg.svd(A)
    E = vt[-1].reshape(3, 3)
    u, s, vt2 = np.linalg.svd(E)
    s = np.array([(s[0] + s[1]) / 2.0, (s[0] + s[1]) / 2.0, 0.0])
    return u @ np.diag(s) @ vt2


def _sampson(E, x1, x2):
    Ex1 = x1 @ E.T
    Etx2 = x2 @ E
    num = np.einsum("ij,ij->i", x2, Ex1) ** 2
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return num / np.maximum(den, 1e-12)


def _decompose(E, x1, x2):
    """Recover (R, t) from E, choosing the solution with the most points in front of both cameras."""
    u, _, vt = np.linalg.svd(E)
    if np.linalg.det(u) < 0:
        u = -u
    if np.linalg.det(vt) < 0:
        vt = -vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    cands = [(u @ W @ vt, u[:, 2]), (u @ W @ vt, -u[:, 2]),
             (u @ W.T @ vt, u[:, 2]), (u @ W.T @ vt, -u[:, 2])]
    best = None
    for R, t in cands:
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([R, t.reshape(3, 1)])
        pts = _triangulate(P1, P2, x1, x2)
        front = (pts[:, 2] > 0) & ((pts @ R.T)[:, 2] + t[2] > 0)
        score = int(front.sum())
        if best is None or score > best[0]:
            best = (score, R, t / (np.linalg.norm(t) + 1e-9))
    return best[1], best[2]


def _triangulate(P1, P2, x1, x2):
    out = np.empty((len(x1), 3))
    for n in range(len(x1)):
        A = np.stack([x1[n, 0] * P1[2] - P1[0], x1[n, 1] * P1[2] - P1[1],
                      x2[n, 0] * P2[2] - P2[0], x2[n, 1] * P2[2] - P2[1]])
        _, _, vt = np.linalg.svd(A)
        X = vt[-1]
        out[n] = X[:3] / X[3]
    return out


def relative_pose(pa, pb, iters=120, thresh=0.004, seed=0):
    """Robust relative pose between two frames from matched corner pairs.
    Returns dict with R, t direction, inlier count and match count."""
    if len(pa) < MIN_MATCHES:
        return None
    x1 = _normalise(pa)
    x2 = _normalise(pb)
    rng = np.random.default_rng(seed)
    best = (0, None)
    n = len(pa)
    for _ in range(iters):
        s = rng.choice(n, 8, replace=False)
        E = _essential(x1[s], x2[s])
        err = _sampson(E, x1, x2)
        inl = int((err < thresh).sum())
        if inl > best[0]:
            best = (inl, E)
    if best[1] is None or best[0] < 8:
        return None
    E = best[1]
    err = _sampson(E, x1, x2)
    inl = err < thresh
    # refit on the inliers
    if inl.sum() >= 8:
        E = _essential(x1[inl], x2[inl])
    R, t = _decompose(E, x1[inl], x2[inl])
    return dict(R=R, t=t, inliers=int(inl.sum()), matches=int(n),
                inlier_ratio=round(float(inl.mean()), 2))


def yaw_of(R):
    """Heading change about the vertical axis, from a rotation matrix."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


def vo_between(fa, fb):
    """Visual odometry between two captured frames: corners, matches, robust relative pose."""
    ia = shading_image(fa["depth"], fa["hit"], fa["pos_true"], fa["cam"])
    ib = shading_image(fb["depth"], fb["hit"], fb["pos_true"], fb["cam"])
    pa = harris(ia)
    pb = harris(ib)
    pairs = match(describe(ia, pa), describe(ib, pb))
    if len(pairs) < MIN_MATCHES:
        return dict(ok=False, matches=int(len(pairs)), corners=(len(pa), len(pb)))
    res = relative_pose(pa[pairs[:, 0]], pb[pairs[:, 1]])
    if res is None:
        return dict(ok=False, matches=int(len(pairs)), corners=(len(pa), len(pb)))
    # translation direction from A to B in world axes (camera looks down its -z), yaw about vertical
    cam = fa["cam"]
    right, down, fwd = cam.axes()
    t_world = res["t"][0] * right + res["t"][1] * down + res["t"][2] * fwd
    return dict(ok=True, matches=res["matches"], inliers=res["inliers"],
                inlier_ratio=res["inlier_ratio"], t_dir=t_world,
                yaw_rate=yaw_of(res["R"]), corners=(len(pa), len(pb)))
