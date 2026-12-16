"""Jointly refine calibrated camera poses when opposite passes share pavement."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve


def ground_to_ray(poses, points, plane_basis, derivatives=False):
    """Project fixed ground points onto the normalized camera plane."""
    basis = plane_basis(poses[:, 4], poses[:, 5])
    inv_height = np.exp(-poses[:, 3])
    c, s = np.cos(poses[:, 2])*inv_height, np.sin(poses[:, 2])*inv_height
    rotation = np.column_stack((c, s, -s, c)).reshape(-1, 2, 2)
    flat = np.einsum('nij,nj->ni', rotation, points-poses[:, :2])
    ray = np.einsum('nji,nj->ni', basis, np.column_stack((flat, np.ones(len(poses)))))
    depth = np.maximum(ray[:, 2], .12)
    xy = ray[:, :2]/depth[:, None]
    if not derivatives:
        return xy
    normalize = np.zeros((len(poses), 2, 3))
    normalize[:, 0, 0] = normalize[:, 1, 1] = 1/depth
    normalize[:, :, 2] = -xy/depth[:, None]*(ray[:, 2] > .12)[:, None]
    from_flat = normalize @ basis[:, :2, :].transpose(0, 2, 1)
    from_world = from_flat @ rotation
    jac = np.zeros((len(poses), 2, 6))
    jac[:, :, :2] = -from_world
    jac[:, :, 2] = np.einsum('nij,nj->ni', from_flat, np.column_stack((flat[:, 1], -flat[:, 0])))
    jac[:, :, 3] = -np.einsum('nij,nj->ni', from_flat, flat)
    pitch = flat[:, 1, None]*basis[:, 2, :] - basis[:, 1, :]
    roll_axis = np.column_stack((-np.cos(poses[:, 5]), -np.sin(poses[:, 5]), np.zeros(len(poses))))
    roll = flat[:, 0, None]*roll_axis-(flat[:, 1]*np.sin(poses[:, 4])+np.cos(poses[:, 4]))[:, None]*basis[:, 0, :]
    jac[:, :, 4] = np.einsum('nij,nj->ni', normalize, pitch)
    jac[:, :, 5] = np.einsum('nij,nj->ni', normalize, roll)
    return xy, from_world, jac


def bundle_passes(initial, reference, links, lines, headings, focal, planar_projection, plane_basis,
                  active_poses=None, pose_prior=(34., 125., 125.), line_weight=128., drift=0., line_pairs=None):
    """Fit local and cross-pass image observations together in a fixed world gauge."""
    left, right, a, b, weight = links
    # Each pair contributes both forward and backward image-plane error.
    src, dst = np.r_[left, right], np.r_[right, left]
    rays = np.vstack((a, b))
    targets = np.vstack((b[:, :2], a[:, :2]))
    weight = np.tile(weight, 2)[:, None]*np.asarray(focal)[None, :]
    line_i, line_rays, line_group, line_family, angles, offsets = lines
    heading_left, heading_right, heading_delta = headings
    n = len(initial)
    pose_size = 6*n
    point_count = len(src)*2
    line_rows = point_count+np.arange(len(line_i))
    prior_rows = point_count+len(line_i)+np.arange(3*n+2)
    heading_rows = point_count+len(line_i)+len(prior_rows)+np.arange(len(heading_left))
    row_count = point_count+len(line_i)+len(prior_rows)+len(heading_rows)
    point_rows = np.repeat(np.arange(point_count), 6)
    point_columns = lambda idx: np.tile(6*idx[:, None]+np.arange(6), (1, 2)).ravel()
    rows = np.r_[point_rows, point_rows, np.repeat(line_rows, 6), line_rows, line_rows,
                 prior_rows, heading_rows, heading_rows]
    cols = np.r_[point_columns(src), point_columns(dst), (6*line_i[:, None]+np.arange(6)).ravel(),
                 pose_size+line_family, pose_size+len(angles)+line_group,
                 (6*np.arange(n)[:, None]+[3, 4, 5]).ravel(), [4, 5],
                 6*heading_left+2, 6*heading_right+2]
    # The first camera鈥檚 position, heading and scale define the atlas.
    start = np.r_[initial.ravel(), angles, offsets]
    # A distant return can move both the camera and the fitted curb intercept.
    # Bound the extra freedom by the measured training mismatch.
    travel = max(3., drift)
    limits = np.array([travel, travel, .25, .37, .22, .22])
    angle_limit = min(.35, .12+.05*drift)
    offset_limit = max(1.6, drift)
    lower = np.r_[(reference-limits).ravel(), angles-angle_limit, offsets-offset_limit]
    upper = np.r_[(reference+limits).ravel(), angles+angle_limit, offsets+offset_limit]
    lower[3:pose_size:6] = np.maximum(lower[3:pose_size:6], -.82)
    upper[3:pose_size:6] = np.minimum(upper[3:pose_size:6], .82)
    prior_weights = np.tile(pose_prior, (n, 1))
    active = np.ones(len(start), dtype=bool)
    if active_poses is not None:
        active[:pose_size] = np.repeat(active_poses, 6)
    active[:4] = False
    start[active] = np.clip(start[active], lower[active], upper[active])
    first_tilt_weight = 100.
    heading_weight = 98.

    def evaluate(values, derivatives=False):
        poses = values[:pose_size].reshape(n, 6)
        projected = planar_projection(poses[src], rays, derivatives=derivatives)
        if derivatives:
            world, d_world = projected
            pixels, d_pixels_world, d_pixels_pose = ground_to_ray(poses[dst], world, plane_basis, True)
            line_points, d_line_world = planar_projection(poses[line_i], line_rays, derivatives=True)
        else:
            pixels = ground_to_ray(poses[dst], projected, plane_basis)
            line_points = planar_projection(poses[line_i], line_rays)
        theta = values[pose_size+line_family]
        normals = np.column_stack((np.cos(theta), np.sin(theta)))
        curve = np.sum(line_points*normals, axis=1)-values[pose_size+len(angles)+line_group]
        d_yaw = poses[heading_right, 2]-poses[heading_left, 2]-heading_delta
        priors = (poses[:, 3:]-reference[:, 3:])*prior_weights
        first_tilt = (poses[0, 4:]-reference[0, 4:])*first_tilt_weight
        r = np.r_[(weight*(pixels-targets)).ravel(), line_weight*curve, priors.ravel(), first_tilt,
                  2*heading_weight*np.sin(d_yaw/2)]
        if line_pairs is not None:
            # Same-side contacts constrain only the normal component. They
            # carry no evidence about displacement along a featureless curb.
            a_idx, b_idx, strength = line_pairs
            r = np.r_[r, strength*(curve[a_idx]-curve[b_idx])]
        if not derivatives:
            return r
        src_j = (d_pixels_world@d_world)*weight[:, :, None]
        dst_j = d_pixels_pose*weight[:, :, None]
        line_j = np.einsum('ni,nij->nj', normals, d_line_world)*line_weight
        theta_j = np.sum(line_points*np.column_stack((-normals[:, 1], normals[:, 0])), axis=1)*line_weight
        yaw_j = heading_weight*np.cos(d_yaw/2)
        data = np.r_[src_j.ravel(), dst_j.ravel(), line_j.ravel(), theta_j, np.full(len(line_i), -line_weight),
                     prior_weights.ravel(), [first_tilt_weight]*2, -yaw_j, yaw_j]
        jac = coo_matrix((data, (rows, cols)), shape=(row_count, len(start))).tocsr()[:, active]
        if line_pairs is not None:
            from scipy.sparse import vstack
            extra = jac[line_rows[a_idx]]-jac[line_rows[b_idx]]
            jac = vstack((jac, extra*(strength/line_weight)), format='csr')
        return r, jac

    def cost(r):
        return float(np.sum(np.hypot(1., r/3.)-1.))

    # The pose graph is sparse with a small band of local links and a few long links.
    # A damped sparse normal solve keeps long-wave corrections tractable.
    damp = .001
    values = start
    successful = 0
    for iteration in range(70):
        r, jac = evaluate(values, True)
        current = cost(r)
        weights = np.hypot(1., r/3.)**-.5
        jac = jac.multiply(weights[:, None]).tocsc()
        normal = (jac.T@jac).tocsc()
        rhs = -(jac.T@(weights*r))
        scale = np.maximum(normal.diagonal(), 1e-4)
        for _ in range(8):
            step = spsolve(normal+diags(damp*scale), rhs)
            trial = values.copy()
            trial[active] = np.clip(values[active]+step, lower[active], upper[active])
            trial_cost = cost(evaluate(trial))
            if np.isfinite(trial_cost) and trial_cost < current:
                values = trial
                damp = max(1e-8, damp*.55)
                successful += 1
                break
            damp *= 6.
        else:
            break
        if current-trial_cost < .000025*max(current, 1.):
            break
    return values[:pose_size].reshape(n, 6), values[pose_size:], dict(iterations=iteration+1, accepted_steps=successful)
