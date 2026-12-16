"""Recover paired straight road boundaries from repeated source observations."""

import cv2 as cv
import numpy as np

from .road_geometry import project


def boundary_segments(colors, transforms, poses):
    detector = cv.createLineSegmentDetector()
    for i, image in colors:
        chroma = image.astype(np.float32) - 128
        strength = cv.magnitude(*cv.split(chroma))
        edge = cv.resize(
            np.minimum(255, strength * 6).astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA
        )
        edge = cv.morphologyEx(np.uint8(edge > 145) * 255, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lines = detector.detect(edge)[0]
        if lines is None:
            continue
        H = transforms[i]
        segments = lines.reshape(-1, 2, 2) * 2 + 0.5
        for pixels in segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) >= 66]:
            depth = pixels @ H[2, :2] + H[2, 2]
            if depth.max() < 0.34:
                continue
            if depth.min() < 0.34:
                pixels[depth.argmin()] = pixels[0] + (pixels[1] - pixels[0]) * (0.34 - depth[0]) / (
                    depth[1] - depth[0]
                )
            if np.linalg.norm(pixels[1] - pixels[0]) < 66:
                continue
            points = project(H, pixels)
            u = points[1] - points[0]
            length = np.linalg.norm(u)
            if length < 0.31 or length > 3.8:
                continue
            normal = np.array([-u[1], u[0]]) / length
            centre = points.mean(axis=0)
            if (centre - poses[i][:2]) @ normal < 0:
                normal *= -1
            if (centre - poses[i][:2]) @ normal < 0.18:
                continue
            sample = np.linspace(*points, 12)
            bands = sample[None] + np.array([-0.055, 0.045])[:, None, None] * normal
            xy = project(np.linalg.inv(H), bands.reshape(-1, 2)).reshape(2, 12, 2).astype(np.float32)
            inside, outside = cv.remap(strength, xy, None, cv.INTER_LINEAR)
            if np.median(outside - inside) < 13 or np.median(inside) > 18 or np.median(outside) < 24:
                continue
            yield i, pixels, points, normal


def candidate_pair(records):
    """Find two outward-facing clusters with common longitudinal coverage."""
    from .road_geometry import weighted_axis

    if len(records) < 24:
        return
    normals = np.array([r[3] for r in records])
    # Vote modulo pi so observations on either side vote for the same axis.
    bins = np.arange(36) * np.pi / 36
    votes = np.abs(normals @ np.array([np.cos(bins), np.sin(bins)])) > 0.981
    selected = votes[:, votes.sum(axis=0).argmax()]
    normal = weighted_axis(normals[selected], np.ones(selected.sum()))
    axis = np.array([normal[1], -normal[0]])
    centres = np.array([r[2].mean(axis=0) for r in records])
    across = centres @ normal
    sides = []
    for sign in (-1, 1):
        candidates = np.flatnonzero(sign * (normals @ normal) > 0.976)
        if len(candidates) < 10:
            return
        distance = across[candidates]
        ordered = np.sort(distance)
        count = np.searchsorted(ordered, distance + 0.45) - np.searchsorted(
            ordered, distance - 0.45, side='right'
        )
        group = candidates[abs(distance - distance[count.argmax()]) < 0.45]
        if len({records[k][0] for k in group}) < 8:
            return
        sides.append(group)
    offsets = np.array([np.median(across[g]) for g in sides])
    width = offsets[1] - offsets[0]
    if not 1.5 < width < 7:
        return
    stations = [centres[g] @ axis for g in sides]
    low, high = max(map(min, stations)), min(map(max, stations))
    if high - low < max(3.0, width * 0.95):
        return
    return normal, axis, offsets, low, high


def temporal_error(h, e):
    predicted = project(np.linalg.solve(h[e.j], h[e.i]), e.held_left)
    return np.linalg.norm(predicted - e.held_right, axis=1)


def cross_error(h, q):
    return np.linalg.norm(project(h[q.first], q.held_left) - project(h[q.second], q.held_right), axis=1)


def percentiles(transforms, group, residual):
    return np.array(
        [np.percentile(np.concatenate([residual(h, r) for r in group]), [50, 90]) for h in transforms]
    )


def corridor_links(poses, K, edges, pairs, reserve, preserve=False):
    from ..pipeline import plane_h, turn_bundle_links

    ids = sorted(poses)
    inv = np.linalg.inv(K)
    training = []
    H = {i: plane_h(p) for i, p in poses.items()}
    # Without a verified distant loop, distribute more constraints across
    # the return view while anchoring the existing local and revisit warps.
    reinforce = preserve and not any(e.kind == 'loop_closure' for e in edges)
    # Preserve the existing local warp and give extra weight to measured
    # matches that already agree, including distant loop closures.
    for e in edges:
        a = e.left[::3]
        b = project(np.linalg.solve(H[e.j], H[e.i]), a)
        if preserve and e.kind != 'temporal':
            training.append((e.i, e.j, a, b, 8.0 if reinforce else 2.0))
        if e.kind == 'temporal':
            training.append((e.i, e.j, a, b, 3.0 if reinforce else 1.9))
            stable = np.linalg.norm((b - e.right[::3]) * np.diag(K)[:2], axis=1) < 5.0
            if stable.sum() >= 4:
                training.append((e.i, e.j, a[stable], e.right[::3][stable], 1.6))
        else:
            stable = np.linalg.norm((b - e.right[::3]) * np.diag(K)[:2], axis=1) < 6.0
            if stable.sum() >= 4:
                training.append(
                    (e.i, e.j, a[stable], e.right[::3][stable], 3.5 if e.kind == "loop_closure" else 1.8)
                )
    # Recheck different headings in the corrected ground coordinates.
    for q in pairs:
        if q.second not in reserve:
            take = slice(16)
            if reinforce:
                take = np.linspace(0, len(q.left)-1, min(len(q.left), 24), dtype=int)
            a = project(inv, q.left[take])
            b = project(inv, q.right[take])
            training.append((q.first, q.second, a, b, 1.4 if reinforce else 0.85))
            predicted = project(np.linalg.solve(H[q.second], H[q.first]), a)
            stable = np.linalg.norm((predicted - b) * np.diag(K)[:2], axis=1) < 5.0
            if stable.sum() >= 5:
                training.append((q.first, q.second, a[stable], b[stable], 1.5))
    links, _ = turn_bundle_links(ids, training)
    return links


def corridor_fit(poses, K, edges, records, pairs, reserve):
    """Fit a shared normal with separate offsets and check unused observations."""
    from ..pipeline import plane_h, planar_projection, plane_basis
    from .road_bundle import bundle_passes

    pair = candidate_pair(records)
    report = dict(applied=False, segments=len(records))
    if pair is None or len(reserve) < 4:
        return poses, report
    normal, axis, offsets, low, high = pair
    ids = sorted(poses)
    reference = np.array([poses[i] for i in ids])
    index = {i: j for j, i in enumerate(ids)}
    inv = np.linalg.inv(K)
    samples = []
    for i, pixels, points, outward in records:
        group = int(outward @ normal > 0)
        centre = points.mean(axis=0)
        if (
            abs(outward @ normal) > 0.976
            and abs(centre @ normal - offsets[group]) < 0.45
            and low - 2 < centre @ axis < high + 2
        ):
            samples.append((i, group, centre @ axis, centre @ normal, pixels))
    hold = set(sorted({i for i, *_ in samples})[1::4])
    # A taper can be real. Require a compatible scale trend across both boundaries.
    gradients = []
    for group in (0, 1):
        data = np.array(
            [
                [station, across, poses[i][3]]
                for i, g, station, across, _ in samples
                if g == group and i not in hold
            ]
        )
        if len(data) < 8 or np.ptp(data[:, 0]) < 3.0:
            return poses, report
        gradients.append(np.polyfit(data[:, 0], data[:, 1:], 1)[0])
    width_rate = (gradients[1][0] - gradients[0][0]) / np.diff(offsets)[0]
    rate = np.mean(gradients, axis=0)[1]
    report.update(width_slope=float(width_rate), scale_slope=float(rate))
    if abs(width_rate) * (high - low) < 0.05 or not 0.35 < rate / width_rate < 3.0:
        return poses, report
    observations = [
        (index[i], g, project(inv, pt[None])[0])
        for i, g, _, _, px in samples
        if i not in hold
        for pt in np.linspace(*px, 6)
    ]
    ix, groups, rays = map(np.asarray, zip(*observations))
    lines = (
        ix,
        np.c_[rays, np.ones(len(ix))],
        groups,
        np.zeros_like(ix),
        np.array([np.arctan2(normal[1], normal[0])]),
        offsets,
    )
    links = corridor_links(poses, K, edges, pairs, reserve)
    empty, z = np.empty(0), np.empty(0, int)
    target = reference.copy()
    station = target[:, :2] @ axis
    target[:, 3] -= np.clip(
        rate * (np.clip(station, low, high) - np.clip(station[0], low, high)), -0.25, 0.25
    )
    # Keep the approach fixed. Subsequent views remain connected by temporal and loop edges.
    active = np.arange(len(ids)) >= max(0, min(index[i] for i, *_ in samples) - 10)
    candidate, params, stats = bundle_passes(
        reference,
        target,
        links,
        lines,
        (z, z, empty),
        np.diag(K)[:2],
        planar_projection,
        plane_basis,
        pose_prior=(80.0, 430.0, 430.0),
        line_weight=380.0,
        active_poses=active,
    )
    report.update(stats)
    if not np.isfinite(candidate).all() or not np.isfinite(params).all():
        return poses, report
    fitted = dict(zip(ids, candidate))

    def errors(values, angle, intercept):
        n = np.array([np.cos(angle), np.sin(angle)])
        return [
            np.percentile(
                np.abs(
                    np.concatenate(
                        [
                            project(plane_h(values[i]) @ inv, px) @ n - intercept[g]
                            for i, g, _, _, px in samples
                            if i in hold and g == group
                        ]
                    )
                ),
                [50, 90],
            ).tolist()
            for group in (0, 1)
        ]

    if not all(len({i for i, g, *_ in samples if i in hold and g == group}) >= 3 for group in (0, 1)):
        return poses, report
    report.update(
        before=errors(poses, lines[4][0], offsets),
        after=errors(fitted, params[0], params[1:]),
        width=params[2] - params[1],
    )
    accepted = (
        np.all(np.array(report['after']) < 0.85 * np.array(report['before']))
        and 0.85 < report['width'] / np.diff(offsets)[0] < 1.15
    )
    transforms = [{i: plane_h(v) @ inv for i, v in table.items()} for table in (poses, fitted)]

    def check(name, group, residual, allowance):
        if not group:
            return True
        metrics = percentiles(transforms, group, residual)
        report[name] = metrics.tolist()
        return np.all(metrics[1] <= metrics[0] + allowance)

    for kind, allowance in [
        ('temporal', [0.12, 0.35]),
        ('loop_closure', [0.35, 1.0]),
        ('revisit', [0.25, 0.6]),
    ]:
        group = [e for e in edges if e.kind == kind]
        accepted &= check(kind + '_px', group, temporal_error, allowance)
    held = [q for q in pairs if q.second in reserve]
    accepted &= check('cross_heights', held, cross_error, [0.0, 0.0])
    report.update(applied=bool(accepted), held_views=len(hold), held_pairs=len(held))
    return (fitted if accepted else poses), report


def contact_segments(pair, colors, transforms, poses, valid):
    """Measure the first sustained chroma transition from the pavement outward."""
    from .road_turn_curbs import Curb, contact_profile

    normal, axis, offsets, low, high = pair
    for i, image in colors:
        for side, sign in enumerate((-1, 1)):
            curb = Curb(axis, sign * normal, sign * offsets[side], 0.0, [], [])
            p = poses[i][:2]
            if not low - 3 < p @ axis < high + 3 or not 0.08 < curb.offset - p @ curb.outward < 3.2:
                continue
            H = transforms[i]
            pixels, rows, positions, _, inside = contact_profile(curb, image, valid, H, p)
            values = cv.remap(image, pixels, None, cv.INTER_LINEAR).astype(np.float32) - 128
            chroma = cv.GaussianBlur(cv.magnitude(*cv.split(values)), (3, 5), 1.0)
            strength = cv.erode(chroma, np.ones((1, 5), np.uint8))
            peaks = (strength[:, 5:] > 21) & (chroma[:, :-5] < 18) & inside[:, 5:] & inside[:, :-5]
            r = np.flatnonzero(peaks.any(axis=1))
            if len(r) < 22:
                continue
            k = np.argmax(peaks[r], axis=1) + 3
            x, y = rows[r], positions[k]
            A, _ = cv.estimateAffinePartial2D(
                np.c_[x, np.zeros(len(x))], np.c_[x, y], method=cv.RANSAC, ransacReprojThreshold=0.033
            )
            if A is None or abs(A[1, 0]) > 0.2:
                continue
            keep = abs(y - (A[1, 0] * x + A[1, 2])) < 0.035
            if keep.sum() < max(0.61 * len(x), 20) or np.ptp(x[keep]) < 0.58:
                continue
            selected = np.flatnonzero(keep)
            ends = selected[[0, -1]]
            px = pixels[r[ends], k[ends]]
            yield i, px, project(H, px), curb.outward


def refine_corridor(frames, K, poses, edges, valid, source_colors, evidence=None):
    from ..pipeline import plane_h, step_tracks, verify_matches
    from .road_passes import collect_links

    report = dict(applied=False)
    if source_colors is None or np.ptp(np.percentile([p[3] for p in poses.values()], [5, 95])) < 0.09:
        return poses, report
    ids = []
    for i in sorted(poses):
        if not ids or frames[i].t - frames[ids[-1]].t >= 0.155:
            ids.append(i)
    inv = np.linalg.inv(K)
    transforms = {i: plane_h(p) @ inv for i, p in poses.items()}
    records = list(boundary_segments(source_colors(ids), transforms, poses))
    report['segments'] = len(records)
    pair = candidate_pair(records)
    if pair is None:
        return poses, report
    # A second streaming pass keeps memory independent of the recording duration.
    records.extend(contact_segments(pair, source_colors(ids), transforms, poses, valid))
    pairs = collect_links(frames, poses, transforms, valid, step_tracks, verify_matches)
    reserve = set(sorted({q.second for q in pairs})[1::4])
    if len(reserve) < 4:
        return poses, report
    fitted, report = corridor_fit(poses, K, edges, records, pairs, reserve)
    if not report['applied']:
        return poses, report
    # A long recording can hide an isolated regression in global percentiles.
    # Compare short windows using only the withheld part of the measurements.
    final = {i: plane_h(p) @ inv for i, p in fitted.items()}
    windows = {}
    for e in edges:
        if e.kind == 'temporal':
            windows.setdefault(('local', int(frames[e.j].t // 5)), []).append(e)
    for q in pairs:
        if q.second in reserve:
            windows.setdefault(('cross', int(frames[q.second].t // 5)), []).append(q)
    for (kind, _), group in windows.items():
        if len(group) < 4:
            continue
        if kind == 'local':
            residual = temporal_error
            tolerance = [0.45, 1.0]
        else:
            residual = cross_error
            tolerance = [0.01, 0.02]
        before, after = percentiles((transforms, final), group, residual)
        if np.any(after > before + tolerance):
            report.update(applied=False, rejected_window=kind)
            return poses, report
    if evidence is not None:
        evidence.extend(records)
    return fitted, report
