"""Offline checkerboard/IMU spatial and temporal calibration in the decoded camera axes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
LAG_BOUND = 0.30
G = 9.80665


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def rms(v):
    return float(np.sqrt(np.mean(np.sum(v * v, axis=-1))))


def camera_trajectory(path, center, quarter_turns=False):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [row for row in csv.DictReader(f) if float(row["rms_px"]) <= 2.0]
    if len(rows) < 40:
        raise ValueError("Insufficient checkerboard poses with reprojection RMS <= 2 px")
    ts = np.array([int(row["timestamp_ns"]) for row in rows])
    if np.any(np.diff(ts) <= 0):
        raise ValueError("Board poses must be in increasing, unique frame timestamp order")
    rv, tv = (np.array([[float(r[p + i]) for i in "xyz"] for r in rows]) for p in ("r", "t"))
    wc = Rotation.from_rotvec(rv).inv().as_matrix()
    pc = -np.einsum("nij,nj->ni", wc, tv)
    turns = [np.eye(3), np.diag([-1, -1, 1])]
    if quarter_turns:
        quarter = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        turns.extend([quarter, quarter.T])
    turns = np.asarray(turns)
    flipped = 0
    for i in range(1, len(wc)):
        # Equivalent corner orderings rotate about the physical board center.
        candidates = turns @ wc[i]
        best = np.argmax(np.trace(wc[i-1].T @ candidates, axis1=1, axis2=2))
        if best:
            wc[i] = candidates[best]
            pc[i] = center + turns[best] @ (pc[i] - center)
            flipped += 1
    return ts, wc, pc, flipped


def differentiate(times, rots, pos, radius):
    """Central cubic local-polynomial fits use actual timestamps and never span tracking gaps."""
    n = len(times)
    vi, rotations, omega, acceleration, lever = [], [], [], [], []
    sections = np.split(np.arange(n), np.flatnonzero(np.diff(times) > 0.15) + 1)
    for section in sections:
        tt = times[section]
        for j, i in enumerate(section):
            if tt[j] - tt[0] < radius * .85 or tt[-1] - tt[j] < radius * .85:
                continue
            ids = section[np.searchsorted(tt, tt[j] - radius):np.searchsorted(tt, tt[j] + radius, side="right")]
            if len(ids) < 5:
                continue
            u = (times[ids] - times[i]) / radius
            weight = np.exp(-1.5 * u**2)[:, None]
            vand = np.polynomial.polynomial.polyvander(u, 3)
            local_angles = Rotation.from_matrix(rots[i].T @ rots[ids]).as_rotvec()
            observations = np.column_stack((local_angles, pos[ids] - pos[i]))
            coeff = np.linalg.lstsq(vand * weight, observations * weight, rcond=None)[0]
            orient = rots[i] @ Rotation.from_rotvec(coeff[0, :3]).as_matrix()
            w = coeff[1, :3] / radius
            alpha = coeff[2, :3] * (2 / radius**2)
            vi.append(i)
            rotations.append(orient)
            omega.append(w)
            acceleration.append(coeff[2, 3:] * (2 / radius**2))
            lever.append(orient @ (skew(alpha) + skew(w) @ skew(w)))
    if len(vi) < 30:
        raise ValueError("Not enough contiguous checkerboard poses for time differentiation")
    return times[vi], np.array(rotations), np.array(omega), np.array(acceleration), np.array(lever)


def interp(t, times, values):
    hi = np.clip(np.searchsorted(times, t), 1, len(times)-1)
    u = ((t - times[hi-1]) / (times[hi] - times[hi-1])).reshape((-1,) + (1,)*(values.ndim-1))
    return values[hi-1] * (1-u) + values[hi] * u


def good_times(t, visual_t):
    keep = np.zeros(len(t), dtype=bool)
    for part in np.split(visual_t, np.flatnonzero(np.diff(visual_t) > .15) + 1):
        keep |= (t >= part[0] + LAG_BOUND) & (t <= part[-1] - LAG_BOUND)
    return keep


def gyro_fit(vt, w, t, gyro, train):
    def residual(p, mask):
        b, lag = p[3:6], p[6]
        observed = Rotation.from_rotvec(p[:3]).apply(gyro[mask] - b)
        return observed - interp(t[mask] + lag, vt, w)

    t0 = t[train]
    gm = gyro[train]
    seeds = []
    for lag in np.linspace(-LAG_BOUND, LAG_BOUND, 21):
        visual = interp(t0 + lag, vt, w)
        rot, _ = Rotation.align_vectors(visual - visual.mean(axis=0), gm - gm.mean(axis=0))
        p = np.r_[rot.as_rotvec(), gm.mean(axis=0) - rot.inv().apply(visual.mean(axis=0)), lag]
        seeds.append((np.median(np.linalg.norm(residual(p, train), axis=1)), p))
    x0 = min(seeds, key=lambda x:x[0])[1]
    fit = least_squares(lambda p:residual(p, train).ravel(), x0,
                        bounds=(np.r_[[-np.inf]*6, -LAG_BOUND], np.r_[[np.inf]*6, LAG_BOUND]),
                        loss="soft_l1", f_scale=.045)
    return fit.x, residual(fit.x, np.ones(len(t), dtype=bool))


def rotate_distance(a, b):
    return float(np.rad2deg((Rotation.from_rotvec(a[:3]).inv() * Rotation.from_rotvec(b[:3])).magnitude()))


def accel_fit(vt, wc, ac, lever_design, t, accel, gp, train, estimate_lever):
    # In fixed board coordinates: R_WI (f_meas-b) = p_WC'' + (R_WC r_CI)'' + up_W.
    tt = t + gp[6]
    rot = interp(tt, vt, wc)
    u, _, vh = np.linalg.svd(rot)
    rot = (u @ vh) @ Rotation.from_rotvec(gp[:3]).as_matrix()
    bmat = interp(tt, vt, lever_design)
    y = np.einsum("nij,nj->ni", rot, accel) - interp(tt, vt, ac)
    def residual(p):
        pred = p[:3] + np.einsum("nij,j->ni", rot, p[3:6])
        if estimate_lever:
            pred += np.einsum("nij,j->ni", bmat, p[6:9])
        return y - pred
    def cost(p):
        return np.r_[residual(p)[train].ravel(), (np.linalg.norm(p[:3]) - G) * np.sqrt(train.sum())]
    p0 = np.r_[np.median(y[train], axis=0), np.zeros(6 if estimate_lever else 3)]
    fit = least_squares(cost, p0, loss="soft_l1", f_scale=.30)
    return fit.x, residual(fit.x)


def check_gravity(vt, wc, t, gyro, acc, train_gp, train):
    rot = interp(t + train_gp[6], vt, wc)
    u, _, vh = np.linalg.svd(rot)
    wc_at_imu = u @ vh
    unit = acc / np.linalg.norm(acc, axis=1, keepdims=True)
    measured = np.einsum("nij,nj->ni", wc_at_imu, Rotation.from_rotvec(train_gp[:3]).apply(unit))
    quiet = ((np.abs(np.linalg.norm(acc, axis=1) - G) < .75)
             & (np.linalg.norm(gyro, axis=1) < .5))
    held = quiet & ~train
    summary = dict(training_samples=int((quiet & train).sum()), heldout_samples=int(held.sum()),
                   low_dynamic_rule="abs(norm(acc)-9.80665) < 0.75 m/s^2 and norm(gyro) < 0.5 rad/s")
    if min(summary["training_samples"], summary["heldout_samples"]) < 5:
        return False, summary
    up = np.median(measured[quiet & train], axis=0)
    up /= np.linalg.norm(up)
    angles = np.rad2deg(np.arccos(np.clip(measured[held] @ up, -1, 1)))
    summary.update(median_deg=float(np.median(angles)), p90_deg=float(np.percentile(angles,90)),
                   rms_deg=float(np.sqrt(np.mean(angles**2))), train_up_board_direction=up.tolist())
    return bool(summary["median_deg"] < 5 and summary["p90_deg"] < 10), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--poses", type=Path, default=ROOT/"camera-calibration"/"board_poses.csv")
    ap.add_argument("--intrinsics", type=Path, default=ROOT/"camera-calibration"/"intrinsics.json")
    ap.add_argument("--session", type=Path, default=ROOT/"toBeConverted"/"checkerboard")
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--radius-s", type=float, default=.23)
    args = ap.parse_args()
    intrinsics = json.loads(args.intrinsics.read_text(encoding="utf-8"))
    if not intrinsics["validated"]:
        raise ValueError("Intrinsics did not pass the checkerboard validation")
    cols, rows = intrinsics["checkerboard_inner_corners"]
    center = np.array([cols - 1, rows - 1, 0]) * intrinsics["square_size_m"] / 2
    # A square board with an odd number of squares per edge preserves color
    # parity under a quarter turn. Otherwise a light origin fixes that ambiguity.
    ts, wc, pc, flipped = camera_trajectory(args.poses, center, quarter_turns=cols == rows and cols % 2 == 0)
    raw = np.loadtxt(args.session/"gyro_accel.csv", delimiter=",", skiprows=1)
    if np.any(np.diff(raw[:,0]) <= 0):
        raise ValueError("IMU timestamps must increase")
    t = (raw[:,0]-ts[0])*1e-9
    vt, wc, w, ac, ld = differentiate((ts-ts[0])*1e-9, wc, pc, args.radius_s)
    keep = good_times(t, vt)
    t, gyro, acc = t[keep], raw[keep,1:4], raw[keep,4:7]
    if len(t) < 50:
        raise ValueError(f"Only {len(t)} overlapping, trackable IMU samples")
    all_rows = np.ones(len(t), dtype=bool)
    # Hold out complete time blocks. First/second half fits test sensitivity to motion.
    block = np.minimum(4, np.floor(5*(t-t[0])/(t[-1]-t[0])).astype(int))
    train = block % 2 == 0
    masks = [all_rows, train, t < np.median(t), t >= np.median(t)]
    gyro_fits = [gyro_fit(vt, w, t, gyro, m) for m in masks]
    gp = gyro_fits[0][0]
    train_gp, train_res = gyro_fits[1]
    hold = ~train
    val_gyro = rms(train_res[hold])
    ref_gyro = rms(interp(t[hold] + train_gp[6], vt, w))
    spread_rot = rotate_distance(gyro_fits[2][0], gyro_fits[3][0])
    spread_lag = abs(gyro_fits[2][0][6] - gyro_fits[3][0][6])
    gvals = np.linalg.eigvalsh(np.cov(gyro[train].T))
    rot_ok = bool(gvals[0] > .004 and spread_rot < 10 and val_gyro < .20 and val_gyro < .6*ref_gyro)
    lag_ok = bool(rot_ok and spread_lag < .0333 and abs(gp[6]) < .9*LAG_BOUND)
    gravity_test, gravity = check_gravity(vt,wc,t,gyro,acc,train_gp,train)
    gravity_ok = bool(rot_ok and gravity_test)
    af = [accel_fit(vt,wc,ac,ld,t,acc,fit[0],mask,True) for fit, mask in zip(gyro_fits,masks)]
    zero, zero_res = accel_fit(vt,wc,ac,ld,t,acc,train_gp,train,False)
    accel_error, zero_error = rms(af[1][1][hold]), rms(zero_res[hold])
    lever_spread = float(np.linalg.norm(af[2][0][6:] - af[3][0][6:]))
    lever = af[0][0][6:]
    trans_ok = bool(rot_ok and lag_ok and np.linalg.norm(lever) <= .20 and lever_spread < .025
                    and accel_error < .95 * zero_error)
    result = dict(method="Optical pose derivatives aligned to gyroscope samples; metric specific-force lever-arm fit",
                  camera_axes="decoded image x right, y down, z forward",
                  time_convention="t_camera_s = t_imu_s + time_offset_camera_minus_imu_s",
                  rotation_imu_to_camera=Rotation.from_rotvec(gp[:3]).as_matrix().tolist(),
                  rotation_validated=rot_ok, time_offset_camera_minus_imu_s=float(gp[6]),
                  gravity_direction_validated=gravity_ok, low_dynamic_gravity_validation=gravity,
                  input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [args.intrinsics,args.poses,args.session/"gyro_accel.csv"]},
                  time_offset_validated=lag_ok, lever_arm_camera_to_imu_m=lever.tolist(),
                  lever_convention="position of IMU origin in camera coordinates",
                  translation_validated=trans_ok, full_se3_time_validated=rot_ok and lag_ok and trans_ok,
                  gyro_bias_imu_rad_s=gp[3:6].tolist(), accel_bias_imu_m_s2=af[0][0][3:6].tolist(),
                  gravity_up_board_m_s2=af[0][0][:3].tolist(), board_poses=len(ts), flipped_poses=flipped,
                  imu_records_total=len(raw), imu_records_used=len(t), imu_records_train=int(train.sum()),
                  imu_records_heldout=int(hold.sum()), median_imu_hz=float(1/np.median(np.diff(raw[:,0])*1e-9)),
                  gyro_excitation_covariance_eigenvalues=gvals.tolist(), gyro_heldout_rmse_rad_s=val_gyro,
                  gyro_heldout_zero_motion_rmse_rad_s=ref_gyro, half_fit_rotation_difference_deg=spread_rot,
                  half_fit_time_difference_s=float(spread_lag), half_fit_lever_difference_m=lever_spread,
                  accel_heldout_rmse_m_s2=accel_error, accel_heldout_zero_lever_rmse_m_s2=zero_error,
                  accel_improvement_fraction=1-accel_error/zero_error, derivative_window_radius_s=args.radius_s,
                  half_fit_time_offsets_s=[float(f[0][6]) for f in gyro_fits[2:]],
                  half_fit_levers_m=[f[0][6:].tolist() for f in af[2:]],
                  quality_criteria=dict(rotation="weakest gyro covariance eigenvalue > .004 (rad/s)^2, split angle < 10 deg, heldout gyro vector RMS < .20 rad/s and < 60% of stationary predictor",
                                        time="rotation passes, split time difference < 33.3 ms, offset inside 90% of +/-300ms fit window",
                                        translation="rotation/time pass, lever magnitude <= .20 m, split lever difference < .025 m, heldout RMS improves >5% over zero lever"))
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/"joint.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    def status(b):
        return "通过" if b else "未通过"
    report = f"""# 相机与 IMU 联合标定

棋盘格为 {cols} × {rows} 个内角点，格边长 {intrinsics['square_size_m']*1000:g} mm。视频提供 {len(ts)} 个合格姿态。IMU 实测 {result['median_imu_hz']:.2f} Hz，共 {len(raw)} 条；为了避免边界外插、跨跟踪断点插值，实际参与估计 {len(t)} 条。角点方向连续化时重排 {flipped} 帧。

## 方法与时钟

以棋盘为固定世界系。由时间局部三次多项式估计相机角速度、角加速度及相机光心加速度，半窗口 {args.radius_s:.3f} s。用三轴陀螺仪读数联合拟合旋转、陀螺仪常偏及相机时间减 IMU 时间，再用刚体加速度、固定重力模长约束和加速度计常偏拟合相机到 IMU 杠杆臂。该离线实现使用 SciPy；没有调用 Kalibr。相机采用原始视频的 OpenCV 坐标，单位为秒、米及弧度。日志使用同一时钟，拟合的时间差是与图像运动对齐的有效延迟，可包含传感器滤波延迟及曝光取样影响。

## 验证

按时间划分五段，第 2、4 段的 {hold.sum()} 条记录整段留出，其余 {train.sum()} 条训练。独立比较记录前半和后半的拟合结果；保存的最终估计使用全部有效样本。

| 参数 | 结果 | 检查 |
| --- | --- | --- |
| IMU 到相机旋转 | {status(rot_ok)} | 留出集角速度向量 RMS {val_gyro:.3f} rad/s，零运动基线 {ref_gyro:.3f} rad/s。两半旋转相差 {spread_rot:.2f}°。 |
| 低动态重力方向 | {status(gravity_ok)} | 在留出的 {gravity['heldout_samples']} 个低动态样本中，估计竖直方向与训练段参考竖直方向夹角中位数 {gravity.get('median_deg',float('nan')):.2f}°、P90 {gravity.get('p90_deg',float('nan')):.2f}°、RMS {gravity.get('rms_deg',float('nan')):.2f}°。 |
| 时间偏移 | {status(lag_ok)} | 相机时间减 IMU 时间 {gp[6]*1000:.1f} ms。两半相差 {spread_lag*1000:.1f} ms。 |
| 相机到 IMU 平移 | {status(trans_ok)} | 杠杆臂模长 {np.linalg.norm(lever)*100:.1f} cm，两半相差 {lever_spread*100:.1f} cm。留出集加速度向量 RMS {accel_error:.3f} m/s²，零杠杆臂基线 {zero_error:.3f} m/s²。 |

旋转验收参考为三轴激励最小协方差特征值超过 0.004 (rad/s)²、两半相差小于 10°，留出误差小于 0.20 rad/s 且低于零运动基线的 60%。时间偏移要求旋转通过、两半相差小于一帧且结果远离搜索边界。平移要求旋转和时间均通过、杠杆臂模长不超过 20 cm、两半相差小于 2.5 cm，并使留出误差相比零杠杆臂下降超过 5%。这些是本项目的内部重复性检查，数值不代表外部真值精度。4.86 Hz 采样限制了对快速抖动的约束。

低动态指加速度模长偏离标准重力小于 0.75 m/s² 且角速度模长小于 0.5 rad/s。将该条件下的原始加速度方向用训练得到的旋转及同期棋盘姿态变换到棋盘系，再与训练段的参考方向比较。判据为旋转通过、中位数小于 5° 且 P90 小于 10°。此独立检查未使用拟合的杆臂或加速度计偏置。该方向在路面重建中可作近水平路面的先验。

各分量使用条件记录在 joint.json 的 rotation_validated、gravity_direction_validated、time_offset_validated、translation_validated 字段。未通过分量仅作为拟合诊断。[Kalibr 时空标定与运动激励说明](https://github.com/ethz-asl/kalibr/wiki/Camera-IMU-calibration)
"""
    (args.output/"report.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
