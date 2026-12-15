"""Align overlapping ground seen on short or irregularly spaced passes."""

from functools import lru_cache

import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree

from .road_geometry import project
from .road_turn_overlap import GroundView, Overlap, patch_agreement


def sample_views(frames, poses):
    ids = []
    for i in sorted(poses):
        if not ids or frames[i].t-frames[ids[-1]].t >= .22:
            ids.append(i)
    return ids


def corroborated(frames, pairs, tolerance):
    """Require independent support near both acquisition times."""
    if not pairs:
        return []
    times = np.array([(frames[q.first].t, frames[q.second].t) for q in pairs])
    tree = cKDTree(times)
    return [q for q, t in zip(pairs, times) if any(
        q.first != pairs[k].first and q.second != pairs[k].second and
        np.linalg.norm(q.shift-pairs[k].shift) < tolerance
        for k in tree.query_ball_point(t, 1.5, p=np.inf))]


def collect_links(frames, poses, transforms, valid, step_tracks, verify_matches):
    """Query nearby projected fields of view, independent of walking segment length."""
    ids = sample_views(frames, poses)
    yaw = np.array([poses[i][2] for i in ids])
    if np.ptp(np.unwrap(yaw)) < np.pi/2:
        return []
    centres = np.array([poses[i][:2] for i in ids])
    centres += 1.55*np.exp([poses[i][3] for i in ids])[:, None]*np.c_[np.sin(yaw), -np.cos(yaw)]
    tree = cKDTree(centres)
    y, x = np.ogrid[:valid.shape[0], :valid.shape[1]]

    @lru_cache(maxsize=72)
    def view(i):
        H = transforms[i]
        depth = H[2, 0]*x+H[2, 1]*y+H[2, 2]
        mask = np.where(depth >= .325, valid, 0).astype(np.uint8)
        pixels = cv.findNonZero(mask)
        if pixels is None:
            return None
        return GroundView(frames[i].gray, H, mask, cv.convexHull(pixels).reshape(-1, 2))

    pairs = []
    for n, j in enumerate(ids):
        nearby = [k for k in tree.query_ball_point(centres[n], 2.9)
                  if k < n and frames[j].t-frames[ids[k]].t > 1.2 and np.cos(yaw[n]-yaw[k]) < .4]
        if not nearby or view(j) is None:
            continue
        candidates = []
        for k in sorted(nearby, key=lambda k: np.linalg.norm(centres[k]-centres[n]))[:24]:
            i = ids[k]
            if view(i) is None:
                continue
            region = view(i).intersection(view(j))
            if region is not None:
                candidates.append((region[0], i))
        tried = []
        for _, i in sorted(candidates, reverse=True):
            if len(tried) >= 8:
                break
            if any(abs(frames[i].t-frames[k].t) < .4 for k in tried):
                continue
            tried.append(i)
            first, second = view(i), view(j)
            _, low, a, b, mask = first.intersection(second)
            seeds = cv.goodFeaturesToTrack(a, 320, .016, 10, mask=mask, blockSize=5)
            if seeds is None or len(seeds) < 38:
                continue
            seeds = seeds.reshape(-1, 2)
            tracks = step_tracks(a, b, [(i, seeds, seeds)], mask)
            match = verify_matches(*tracks[0][1:], strict=True) if tracks else None
            if match is None:
                continue
            left, right, ha, hb, _ = match
            shift = np.median(left-right, axis=0)/first.scale
            if np.linalg.norm(shift) > .18 or not patch_agreement(a, b, ha, hb):
                continue
            pairs.append(Overlap(i, j, project(first.inverse, left+low-first.low),
                                 project(second.inverse, right+low-second.low),
                                 project(first.inverse, ha+low-first.low),
                                 project(second.inverse, hb+low-second.low), shift))
    return corroborated(frames, pairs, .06)


def opposite_links(frames, poses, transforms):
    """Search across reversals even if there is no long straight approach."""
    from .road_crossing import leg_view, verify_overlap
    ids = sample_views(frames, poses)
    yaw = np.array([poses[i][2] for i in ids])
    axes = np.c_[np.sin(yaw), -np.cos(yaw)]
    centres = np.array([poses[i][:2] for i in ids])+1.9*axes*np.exp([poses[i][3] for i in ids])[:, None]
    tree = cKDTree(centres)
    sift = cv.SIFT_create(900, contrastThreshold=.006)
    contrast = cv.createCLAHE(3., (10, 14))
    matcher = cv.BFMatcher()

    @lru_cache(maxsize=96)
    def patch(n, side, forward):
        i = ids[n]
        return leg_view(frames[i].gray, transforms[i], poses[i], axes[n] if forward else -axes[n],
                        side, forward, sift, contrast)

    pairs = []
    for n, j in enumerate(ids):
        nearby = [k for k in tree.query_ball_point(centres[n], 5.)
                  if k < n and frames[j].t-frames[ids[k]].t > 2. and axes[k]@axes[n] < -.86]
        for k in sorted(nearby, key=lambda k: np.linalg.norm(centres[k]-centres[n]))[:22]:
            i = ids[k]
            direction = axes[k]-axes[n]
            lateral = (poses[j][:2]-poses[i][:2])@[-direction[1], direction[0]]
            side = np.sign(lateral) if abs(lateral) > 1. else 0
            a, b = patch(k, side, True), patch(n, -side, False)
            if a is None or b is None:
                continue
            result = verify_overlap(a, b, matcher, max_angle=.38)
            if result is None:
                continue
            p, q, ha, hb = result
            delta = project(transforms[i], p)-project(transforms[j], q)
            shift = np.median(delta, axis=0)
            if .15 < np.linalg.norm(shift) < 2.:
                pairs.append(Overlap(i, j, p, q, ha, hb, shift))
    return corroborated(frames, pairs, .17)


def refine_passes(frames, K, poses, edges, valid):
    """Jointly optimize revisits, reserving whole query frames for validation."""
    from ..pipeline import plane_h, plane_basis, planar_projection, step_tracks, verify_matches, turn_bundle_links
    from .road_bundle import bundle_passes

    inverse = np.linalg.inv(K)

    def transforms(values):
        return {i: plane_h(p)@inverse for i, p in values.items()}

    initial = transforms(poses)
    fine = collect_links(frames, poses, initial, valid, step_tracks, verify_matches)
    coarse = opposite_links(frames, poses, initial)
    pairs = fine+coarse
    targets = sorted({q.second for q in pairs})
    reserve = set(targets[1::4])
    report = dict(applied=False, flow_pairs=len(fine), feature_pairs=len(coarse),
                  held_out_frames=[frames[j].number for j in sorted(reserve)])
    if len(reserve) < 4 or len({q.first for q in pairs}) < 5:
        return poses, report

    training = []
    temporal = [e for e in edges if e.kind == 'temporal']
    if not temporal:
        return poses, report
    for e in temporal:
        # Preserve the previous relative warp over measured local tracks.
        # Add the original measurements too when they agree with that warp.
        a = e.left[::2]
        b = project(np.linalg.solve(initial[e.j]@K, initial[e.i]@K), a)
        training.append((e.i, e.j, a, b, 2.))
        stable = np.linalg.norm((b-e.right[::2])*np.diag(K)[:2], axis=1) < 4.
        if stable.any():
            training.append((e.i, e.j, a[stable], e.right[::2][stable], 1.))
    # Keep the established loop graph connected, including stops and slow
    # pans where there may be no suitable cross-heading optical flow.
    closures = [e for e in edges if e.kind == 'loop_closure']
    for e in closures:
        warp = np.linalg.solve(initial[e.j]@K, initial[e.i]@K)
        xy = project(warp, e.left)
        stable = np.linalg.norm((xy-e.right)*np.diag(K)[:2], axis=1) < 5.
        if np.count_nonzero(stable) >= 6:
            training.append((e.i, e.j, e.left[stable], e.right[stable], 2.))
    for q in pairs:
        if q.second not in reserve:
            training.append((q.first, q.second, project(inverse, q.left[:24]),
                             project(inverse, q.right[:24]), 1.2))
    ids = sorted(poses)
    reference = np.array([poses[i] for i in ids])
    links, _ = turn_bundle_links(ids, training)
    empty, z = np.empty(0), np.empty(0, int)
    proposed, _, stats = bundle_passes(reference, reference, links,
        (z, np.empty((0, 3)), z, z, empty, empty), (z, z, empty),
        np.diag(K)[:2], planar_projection, plane_basis, pose_prior=(80., 220., 220.))
    report.update(stats)
    if not np.isfinite(proposed).all():
        return poses, report
    candidate = dict(zip(ids, proposed))
    final = transforms(candidate)

    def residual(h, q):
        return np.linalg.norm(project(h[q.first], q.held_left)-project(h[q.second], q.held_right), axis=1)

    def compare(records, error):
        return np.array([np.percentile(np.concatenate([error(h, r) for r in records]), [50, 90])
                         for h in (initial, final)])

    def reprojection(h, e):
        return np.linalg.norm(project(np.linalg.solve(h[e.j], h[e.i]), e.held_left)-e.held_right, axis=1)

    held = [q for q in pairs if q.second in reserve]
    cross = compare(held, residual)
    local = compare(temporal, reprojection)
    accepted = (np.all(cross[1] < cross[0]*[.98, .92]) and cross[1, 1] < .10
                and np.all(local[1] <= local[0]+[.25, .45]))
    # Validate each matching method separately, including sparse large shifts.
    for name, records, error in [('flow', fine, residual), ('features', coarse, residual),
                                 ('closures', closures, reprojection)]:
        if error is residual:
            held_records = [q for q in records if q.second in reserve]
            if records and not held_records:
                accepted = False
            records = held_records
        if records:
            metrics = compare(records, error)
            report[name] = metrics.tolist()
            allowance = [.004, .012] if error is residual else [1., 3.]
            accepted = accepted and np.all(metrics[1] <= metrics[0]+allowance)
    report.update(applied=bool(accepted), cross_median_p90_heights=cross.tolist(),
                  temporal_median_p90_px=local.tolist())
    return (candidate if accepted else poses), report
