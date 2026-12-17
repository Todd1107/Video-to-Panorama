"""Recheck paired boundary observations in the final ground coordinates."""

import numpy as np

from .road_corridor import (
    candidate_pair,
    contact_segments,
    corridor_links,
    cross_error,
    percentiles,
    temporal_error,
)
from .road_geometry import project
from .road_passes import collect_links
from .road_turn_curbs import find_turn_curbs


def parallel_sides(sections, transforms):
    """Require opposite travel along two long, nearly parallel, overlapping sides."""
    if len(sections) != 2:
        return None
    sides = [
        np.array(
            [
                project(transforms[i], pixel[None])[0]
                for i, pixel in zip(section['indices'], section['pixels'])
            ]
        )
        for section in sections
    ]
    axes = [np.linalg.svd(points - points.mean(axis=0), full_matrices=False)[2][0] for points in sides]
    if abs(axes[0] @ axes[1]) < 0.998:
        return None
    axis = axes[0] + np.sign(axes[0] @ axes[1]) * axes[1]
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    offsets = np.sort([np.median(q @ normal) for q in sides])
    along = [q @ axis for q in sides]
    if not 1.5 < np.diff(offsets)[0] < 7 or min(map(max, along)) - max(map(min, along)) < 5:
        return None
    if any(np.percentile(abs(q @ normal - np.median(q @ normal)), 90) > 0.17 for q in sides):
        return None
    return normal, axis, offsets, min(map(min, along)) - 2, max(map(max, along)) + 2


def refine_boundaries(frames, K, poses, edges, valid, source_colors, sections, evaluation, evidence):
    from ..pipeline import motion_events, plane_h, step_tracks, verify_matches

    if not evaluation['pass_alignment']['applied'] or source_colors is None:
        return poses
    inv = np.linalg.inv(K)
    transforms = {i: plane_h(p) @ inv for i, p in poses.items()}
    turns = [t for t in motion_events(frames, poses, [])['turns'] if t['kind'] != 'camera_rotation']
    records = []
    if evaluation['corridor']['applied']:
        # The first fit can recover the scale without aligning the two sides
        # precisely. Rediscover the boundary in the updated projection.
        pair = candidate_pair([(i, px, project(transforms[i], px), n) for i, px, _, n in evidence])
    elif len(turns) == 1 and turns[0]['kind'] == 'u_turn':
        pair = parallel_sides(sections, transforms)
        if pair is not None:
            tracks = find_turn_curbs(frames, poses, transforms, valid, sections, turns[0], source_colors)
            if len(tracks) == 2 and tracks[0].outward @ tracks[1].outward < -0.98:
                records = [
                    (t.frame, t.pixels, project(transforms[t.frame], t.pixels), c.outward)
                    for c in tracks
                    for t in c.anchor + c.approach
                ]
    else:
        return poses
    if pair is None:
        return poses
    if not records:
        records = list(contact_segments(pair, source_colors(sorted(poses)), transforms, poses, valid))
    if len(records) < 32:
        return poses
    pairs = collect_links(frames, poses, transforms, valid, step_tracks, verify_matches)
    fitted, report = fit_boundaries(poses, K, edges, pair[0], records, pairs)
    evaluation['boundary_alignment'] = report
    return fitted


def nearby_contacts(points, views, sides, normal):
    """Pair independent views of almost the same station on a common side."""
    from scipy.spatial import cKDTree

    along = points @ np.array([-normal[1], normal[0]])
    across = points @ normal
    tree = cKDTree(np.c_[along, sides])
    a, b = tree.query_pairs(.065, output_type='ndarray').T
    distance = abs(views[a] - views[b])
    keep = (distance >= 2) & (distance <= 16) & (abs(across[a] - across[b]) < .14)
    a, b = a[keep], b[keep]
    # Limit each observation's influence even where the camera pauses.
    order = np.argsort(abs(along[a] - along[b]), kind='stable')
    used = np.zeros(len(points), bool)
    chosen = []
    for k in order:
        if used[a[k]] or used[b[k]]:
            continue
        used[a[k]] = used[b[k]] = True
        chosen.append(k)
    if len(chosen) < 24:
        return None
    return a[chosen], b[chosen], 340.


def fit_boundaries(poses, K, edges, normal, records, pairs):
    from ..pipeline import plane_h, plane_basis, planar_projection
    from .road_bundle import bundle_passes

    reserve = set(sorted({q.second for q in pairs})[1::4])
    held = [q for q in pairs if q.second in reserve]
    hold = set(sorted({i for i, *_ in records})[1::4])
    report = dict(applied=False, held_views=len(hold), held_pairs=len(held))
    if len(reserve) < 4 or len(hold) < 6:
        return poses, report
    offsets = []
    for sign in (-1, 1):
        side = [(i, pts) for i, _, pts, n in records if n @ normal * sign > 0]
        if len({i for i, _ in side if i in hold}) < 3 or len({i for i, _ in side if i not in hold}) < 8:
            return poses, report
        offsets.append(np.median([np.median(pts @ normal) for i, pts in side if i not in hold]))
    offsets = np.array(offsets)
    ids = sorted(poses)
    index = {i: j for j, i in enumerate(ids)}
    inv = np.linalg.inv(K)
    links = corridor_links(poses, K, edges, pairs, reserve, preserve=True)
    ref = np.array([poses[i] for i in ids])
    obs = [
        (index[i], int(n @ normal > 0), project(inv, pt[None])[0])
        for i, px, _, n in records
        if i not in hold
        for pt in (np.linspace(*px, 8) if len(px) == 2 else px)
    ]
    ix, groups, rays = map(np.asarray, zip(*obs))
    angle = np.arctan2(normal[1], normal[0])
    lines = (ix, np.c_[rays, np.ones(len(ix))], groups, np.zeros_like(ix), np.array([angle]), offsets)
    z = np.empty(0, int)
    active = np.arange(len(ids)) >= max(0, min(ix) - 8)
    contacts = nearby_contacts(planar_projection(ref[ix], lines[1]), ix, groups, normal)
    report['contact_pairs'] = len(contacts[0]) if contacts else 0
    candidate, params, stats = bundle_passes(
        ref,
        ref,
        links,
        lines,
        (z, z, np.empty(0)),
        np.diag(K)[:2],
        planar_projection,
        plane_basis,
        active_poses=active,
        pose_prior=(110.0, 380.0, 380.0),
        line_weight=650.0,
        line_pairs=contacts,
    )
    report.update(stats)
    if not np.isfinite(candidate).all() or not np.isfinite(params).all():
        return poses, report

    def errors(h, axis, intercepts):
        return np.array(
            [
                np.percentile(
                    abs(
                        np.concatenate(
                            [
                                project(h[i], px) @ axis - intercepts[j]
                                for i, px, _, n in records
                                if i in hold and n @ normal * sign > 0
                            ]
                        )
                    ),
                    [50, 90],
                )
                for j, sign in enumerate([-1, 1])
            ]
        )

    original = {i: plane_h(p) @ inv for i, p in poses.items()}
    before = errors(original, normal, offsets)
    for fraction in (1.0, 0.65, 0.4):
        fitted = dict(zip(ids, ref + fraction * (candidate - ref)))
        h = {i: plane_h(p) @ inv for i, p in fitted.items()}
        theta = angle + fraction * (params[0] - angle)
        intercepts = offsets + fraction * (params[1:] - offsets)
        after = errors(h, np.array([np.cos(theta), np.sin(theta)]), intercepts)
        cross = percentiles((original, h), held, cross_error)
        # Small steps can still be useful when both sides and the independent
        # return observations improve together.
        consistent = np.all(after[:, 1] < before[:, 1]) and np.all(cross[1] < 0.95 * cross[0])
        accepted = (
            (after[:, 1].mean() < 0.92 * before[:, 1].mean() or consistent)
            and np.all(after <= before + [0.009, 0.006])
            and np.all(cross[1] <= cross[0] + [0.0005, 0.0015])
            and abs(np.diff(intercepts)[0] - np.diff(offsets)[0]) < 0.12
        )
        for kind, allowance in [
            ('temporal', [0.11, 0.35]),
            ('loop_closure', [0.2, 0.5]),
            ('revisit', [0.2, 0.7]),
        ]:
            group = [e for e in edges if e.kind == kind]
            if group:
                metrics = percentiles((original, h), group, temporal_error)
                report[kind + '_px'] = metrics.tolist()
                accepted &= np.all(metrics[1] <= metrics[0] + allowance)
        report.update(
            applied=bool(accepted),
            fraction=fraction,
            before=before.tolist(),
            after=after.tolist(),
            cross_heights=cross.tolist(),
        )
        if accepted:
            # Bound view selection to the extent actually supported by the
            # two measured ground contacts, in the corrected ground system.
            axis = np.array([-np.sin(theta), np.cos(theta)])
            report['contact_lines'] = []
            for j, sign in enumerate((-1, 1)):
                stations = np.concatenate([project(h[i], px) @ axis for i, px, _, n in records
                                           if n @ normal * sign > 0 and i not in hold])
                report['contact_lines'].append(dict(
                    normal=[float(np.cos(theta)), float(np.sin(theta))],
                    offset=float(intercepts[j]), extent=np.percentile(stations, [2, 98]).tolist()))
            return fitted, report
    return poses, report
