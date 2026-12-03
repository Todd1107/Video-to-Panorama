"""Refine slow planar pose drift using observed straight curb segments."""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


def line_targets(sections):
    families = sorted({section['family'] for section in sections})
    slots = {family: i for i, family in enumerate(families)}
    angles = []
    for family in families:
        tracks = [s['points'] for s in sections if s['family'] == family]
        direction = np.linalg.svd(np.vstack([p-p.mean(axis=0) for p in tracks]), full_matrices=False)[2][-1]
        angles.append(np.arctan2(direction[1], direction[0]))
    tracks = np.array([slots[section['family']] for section in sections])
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = np.array([np.median(s['points'] @ normal) for s, normal in zip(sections, normals[tracks])])
    return np.asarray(angles), offsets, tracks


def refine_straight_sections(frames, poses, sections, anchors, visual_check, crossings=()):
    """Move camera poses gently and reject edits unsupported by withheld observations."""
    if not sections:
        return poses, {'applied': False, 'reason': 'no_confident_straight_section'}
    # Keep all points from a frame together when holding out observations.
    fit_sections, validation = [], []
    for section in sections:
        indices = np.asarray(section['indices'], dtype=int)
        points = np.asarray(section['points'], dtype=float)
        unique = np.unique(indices)
        holdout = np.isin(indices, unique[2::5])
        if np.count_nonzero(holdout) < 4 or np.count_nonzero(~holdout) < 12:
            continue
        fit_sections.append({**section, 'indices': indices[~holdout], 'points': points[~holdout]})
        validation.append((indices[holdout], points[holdout]))
    if not fit_sections or not anchors:
        return poses, {'applied': False, 'reason': 'insufficient_independent_observations'}

    times = np.array([frame.t for frame in frames])
    camera = np.zeros((len(frames), 2))
    ids = np.array(sorted(poses))
    camera[ids] = [poses[i][:2] for i in ids]
    knots = np.linspace(times[ids[0]], times[ids[-1]], max(2, int(np.ceil(np.ptp(times[ids])/2.4))+1))
    lower = np.clip(np.searchsorted(knots, times, side='right')-1, 0, len(knots)-2)
    fraction = np.clip((times-knots[lower])/(knots[lower+1]-knots[lower]), 0, 1)
    blend = np.column_stack((1-fraction, fraction))
    pose_columns = 3*(lower[:, None]+np.array([0, 1]))[:, :, None]+np.arange(3)
    pose_columns = pose_columns.reshape(len(frames), 6)

    angle, offset, families = line_targets(fit_sections)
    fit_ids = np.concatenate([s['indices'] for s in fit_sections])
    fit_points = np.vstack([s['points'] for s in fit_sections])
    fit_lines = np.repeat(np.arange(len(fit_sections)), [len(s['points']) for s in fit_sections])
    pairs = [*anchors, *crossings]
    attached_left, attached_right, left_xy, right_xy, pair_w = map(np.concatenate, zip(*pairs))
    unchanged = np.concatenate([np.full(len(p[0]), i < len(anchors)) for i, p in enumerate(pairs)])
    desired_delta = np.where(unchanged[:, None], left_xy-right_xy, 0.)
    pair_count = len(left_xy)
    line_w = 2.4
    n_params = len(knots)*3
    n_angles = len(angle)
    prior = np.array([.04, .04, .17])
    smooth = np.array([.32, .32, .70])
    initial = np.r_[np.zeros(n_params), angle, offset]

    def corrections(values):
        move = values[:n_params].reshape(-1, 3)
        return move[lower]*blend[:, :1]+move[lower+1]*blend[:, 1:]

    def mapped(adjustment, i, points):
        d = points-camera[i]
        c, s = np.cos(adjustment[i, 2]), np.sin(adjustment[i, 2])
        return camera[i]+adjustment[i, :2]+np.column_stack((c*d[:, 0]-s*d[:, 1], s*d[:, 0]+c*d[:, 1]))

    def line_error(values, adjustment, i, points, lines):
        theta = values[n_params+families[lines]]
        normals = np.column_stack((np.cos(theta), np.sin(theta)))
        return np.sum(mapped(adjustment, i, points)*normals, axis=1)-values[n_params+n_angles+lines]

    def residual(free):
        values = np.r_[0., 0., 0., free]
        adjustment = corrections(values)
        left = mapped(adjustment, attached_left, left_xy)
        right = mapped(adjustment, attached_right, right_xy)
        # Preserve established matches while correcting distortions accumulated over many frames.
        delta = (left-right-desired_delta)*pair_w[:, None]
        curb = line_error(values, adjustment, fit_ids, fit_points, fit_lines)*line_w
        move = values[:n_params].reshape(-1, 3)
        return np.r_[delta.ravel(), curb, (move*prior).ravel(), (np.diff(move, n=2, axis=0)*smooth).ravel(),
                     (values[n_params:n_params+n_angles]-angle)*.18]

    point_rows = np.repeat(np.arange(2*pair_count), 6)
    line_rows = 2*pair_count+np.arange(len(fit_ids))
    prior_rows = 2*pair_count+len(fit_ids)+np.arange(n_params)
    smooth_ids = np.arange(3*(len(knots)-2))
    smooth_rows = prior_rows[-1]+1+smooth_ids
    angle_rows = prior_rows[-1]+1+len(smooth_ids)+np.arange(n_angles)
    rows = np.r_[point_rows, point_rows, np.repeat(line_rows, 6), line_rows, line_rows,
                 prior_rows, np.tile(smooth_rows, 3), angle_rows]
    cols = np.r_[np.repeat(pose_columns[attached_left], 2, axis=0).ravel(),
                 np.repeat(pose_columns[attached_right], 2, axis=0).ravel(), pose_columns[fit_ids].ravel(),
                 n_params+families[fit_lines], n_params+n_angles+fit_lines, np.arange(n_params),
                 smooth_ids, smooth_ids+3, smooth_ids+6, n_params+np.arange(n_angles)]
    sparse = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(int(angle_rows[-1])+1, len(initial))).tocsr()
    distance = 2.45 if crossings else .85
    low = np.r_[np.tile([-distance, -distance, -.19], len(knots)), angle-.15, offset-1.4]
    high = np.r_[np.tile([distance, distance, .19], len(knots)), angle+.15, offset+1.4]
    result = least_squares(residual, initial[3:], jac_sparsity=sparse[:, 3:], bounds=(low[3:], high[3:]),
                           loss='soft_l1', f_scale=.065, ftol=1e-4, max_nfev=45)
    candidate = np.r_[0., 0., 0., result.x]

    def held_rms(values, adjustment):
        errors = [line_error(values, adjustment, i, points, np.full(len(i), line, dtype=int))
                  for line, (i, points) in enumerate(validation)]
        return np.array([np.sqrt(np.mean(error**2)) for error in errors])

    before = held_rms(initial, np.zeros((len(frames), 3)))
    report = {'applied': False, 'sections': len(fit_sections), 'families': n_angles,
              'reason': 'line_holdout_did_not_improve'}
    for fraction in (1., .75, .50, .25):
        values = initial+fraction*(candidate-initial)
        adjustment = corrections(values)
        after = held_rms(values, adjustment)
        improves = np.mean(after) <= .85*np.mean(before) and np.all(after <= before*1.1+.01)
        if not improves:
            continue
        proposal = {int(i): np.r_[poses[i][:3]+adjustment[i], poses[i][3:]] for i in ids}
        visual_ok, visual = visual_check(proposal)
        report.update(applied=visual_ok, update_fraction=fraction,
                      held_out_line_rms_first_camera_heights=np.column_stack((before, after)).tolist(),
                      visual_holdout=visual,
                      max_position_change_first_camera_heights=float(np.linalg.norm(adjustment[ids, :2], axis=1).max()))
        if visual_ok:
            report.pop('reason')
            return proposal, report
        report['reason'] = 'image_holdout_rejected_correction'
    return poses, report
