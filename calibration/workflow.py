"""Run checkerboard intrinsics and camera-IMU calibration for one recording."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
CAMERA = Path('camera-calibration')
IMU = Path('uni-calibration')
CACHE = CAMERA/'checkerboard_observations.npz'
PREVIEW = CAMERA/'board_preview.jpg'
INTRINSICS = CAMERA/'intrinsics.json'
POSES = CAMERA/'board_poses.csv'
JOINT = IMU/'joint.json'
SUMMARY = IMU/'calibration-summary.md'
REPORTS = (CAMERA/'report.md', IMU/'report.md')
JOINT_CHECKS = ('rotation_validated', 'gravity_direction_validated', 'time_offset_validated')


def run_step(script, *arguments):
    result = subprocess.run([sys.executable, str(ROOT/script), *map(str, arguments)],
                            stderr=subprocess.PIPE, encoding='utf-8', errors='replace',
                            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    if result.stderr:
        sys.stderr.write(result.stderr)
    if result.returncode:
        detail = result.stderr.strip().splitlines()
        raise RuntimeError(detail[-1] if detail else f'{script} returned {result.returncode}')


@contextmanager
def publication_lock(output):
    """Serialize the short replacement of the shared calibration files."""
    lock = output/IMU/'.calibration-publish.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a+b') as handle:
        if os.name == 'nt':
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def publish(stage, output, files):
    """Replace a validated pair together and restore previous files on a write error."""
    backup = stage/'previous'
    with publication_lock(output):
        for relative in files:
            destination = output/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file():
                prior = backup/relative
                prior.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, prior)
        replaced = []
        try:
            for relative in files:
                os.replace(stage/relative, output/relative)
                replaced.append(relative)
        except (OSError, KeyboardInterrupt):
            for relative in reversed(replaced):
                prior = backup/relative
                if prior.is_file():
                    os.replace(prior, output/relative)
                else:
                    (output/relative).unlink()
            raise


def write_summary(stage, session, status):
    lines = ['# 相机与 IMU 标定汇总', f'录制目录 `{session}`', f'本次结果 {status}']
    for report in REPORTS:
        path = stage/report
        if path.is_file():
            text = path.read_text(encoding='utf-8').strip()
            lines.append(re.sub(r'^(#{1,5})( )', r'#\1\2', text, flags=re.MULTILINE))
    (stage/SUMMARY).write_text('\n\n'.join(lines)+'\n', encoding='utf-8')


def calibrate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output, prefix='.calibration-') as temporary:
        stage = Path(temporary)
        (stage/CAMERA).mkdir()
        (stage/IMU).mkdir()
        camera_options = []
        if args.reuse_observations:
            camera_options.append('--reuse-observations')
        for name in ('cols', 'rows', 'square_size_mm'):
            value = getattr(args, name)
            if value is not None:
                camera_options.extend(('--'+name.replace('_', '-'), value))
        radius = [] if args.radius_s is None else ['--radius-s', args.radius_s]

        step = '相机内参标定'
        try:
            if args.reuse_observations:
                shutil.copy2(args.output/CACHE, stage/CACHE)
                if (args.output/PREVIEW).is_file():
                    shutil.copy2(args.output/PREVIEW, stage/PREVIEW)
            print(f'1/2 {step}', flush=True)
            run_step(CAMERA/'calibrate.py', '--session', args.session, '--out', stage/CAMERA, *camera_options)
            if json.loads((stage/INTRINSICS).read_text(encoding='utf-8')).get('validated') is not True:
                raise RuntimeError('相机内参未通过留出验证')

            step = '相机与 IMU 联合标定'
            print(f'2/2 {step}', flush=True)
            run_step(IMU/'calibrate_imu.py', '--session', args.session, '--poses', stage/POSES,
                     '--intrinsics', stage/INTRINSICS, '--output', stage/IMU, *radius)
            joint = json.loads((stage/JOINT).read_text(encoding='utf-8'))
            failed = [key for key in JOINT_CHECKS if joint.get(key) is not True]
            if failed:
                raise RuntimeError('联合标定未通过转换所需的检查，'+', '.join(failed))
            for path in (INTRINSICS, POSES):
                digest = hashlib.sha256((stage/path).read_bytes()).hexdigest()
                if joint.get('input_sha256', {}).get(path.name) != digest:
                    raise RuntimeError(f'联合标定记录的 {path.name} 与本次输出不一致')
        except (OSError, ValueError, RuntimeError) as error:
            write_summary(stage, args.session, f'{step}失败，{error}。本次参数未发布。')
            publish(stage, args.output, [SUMMARY])
            print(f'{step}失败。汇总报告 {args.output/SUMMARY}', file=sys.stderr)
            return 1

        write_summary(stage, args.session, '内参、旋转、重力方向和时差均通过验证。')
        files = [CACHE, POSES, *REPORTS, INTRINSICS, JOINT, SUMMARY]
        if (stage/PREVIEW).is_file():
            files.insert(1, PREVIEW)
        publish(stage, args.output, files)
    print(f'标定完成。汇总报告 {args.output/SUMMARY}', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, default=ROOT/'toBeConverted'/'checkerboard',
                        help='MarsLogger checkerboard recording directory.')
    parser.add_argument('--output', type=Path, default=ROOT,
                        help='Parent directory for camera-calibration and uni-calibration.')
    parser.add_argument('--reuse-observations', action='store_true',
                        help='Reuse the checkerboard observation cache under the output directory.')
    parser.add_argument('--cols', type=int, help='Checkerboard inner corner columns (default: 6).')
    parser.add_argument('--rows', type=int, help='Checkerboard inner corner rows (default: 9).')
    parser.add_argument('--square-size-mm', type=float, help='Square edge length in millimetres (default: 22.5).')
    parser.add_argument('--radius-s', type=float, help='Camera trajectory fitting half-window (default: 0.23 s).')
    args = parser.parse_args()
    args.session = args.session.resolve()
    args.output = args.output.resolve()
    try:
        return calibrate(args)
    except OSError as error:
        print(f'无法保存标定结果，{error}', file=sys.stderr)
        return 1
