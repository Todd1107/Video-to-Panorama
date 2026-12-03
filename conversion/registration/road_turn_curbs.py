"""Trace the road-side contact of a visually distinct curb through a turn."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .road_geometry import project


@dataclass
class Curb:
    axis: np.ndarray
    outward: np.ndarray
    offset: float
    turn_station: float
    anchor: list
    approach: list


@dataclass
class Trace:
    frame: int
    pixels: np.ndarray
    station: np.ndarray
    color: np.ndarray


def curb_reference(section, transforms, positions, turn_center):
    points = np.stack([project(transforms[i], pixel[None])[0]
                       for i, pixel in zip(section['indices'], section['pixels'])])
    axis = np.linalg.svd(points-points.mean(axis=0), full_matrices=False)[2][0]
    station = turn_center@axis
    if np.median(points@axis) < station:
        axis, station = -axis, -station
    if not -.8 <= np.min(points@axis)-station <= 5.8:
        return None
    outward = np.array([axis[1], -axis[0]])
    offset = np.median(points@outward)
    if offset < np.median(positions[section['indices']]@outward):
        outward, offset = -outward, -offset
    return Curb(axis, outward, float(offset), float(station), [], [])


def contact_profile(curb, image, valid, transform, camera):
    rows = camera@curb.axis+np.arange(-3., 3., .026)
    offsets = curb.offset+np.arange(-.64, .46, .012)
    ground = rows[:, None, None]*curb.axis+offsets[None, :, None]*curb.outward
    pixels = project(np.linalg.inv(transform), ground.reshape(-1, 2)).reshape(ground.shape).astype(np.float32)
    depth = pixels@transform[2, :2]+transform[2, 2]
    inside = (depth >= .32) & (cv.remap(valid, pixels, None, cv.INTER_NEAREST) != 0)
    chroma = cv.remap(image, pixels, None, cv.INTER_LINEAR).astype(np.float32)
    chroma = cv.GaussianBlur(chroma, (5, 5), 1.)
    # Compare material inside and outside. Weight the beginning of a transition
    # so a broad painted curb face contributes its road-side edge.
    gradient = chroma[:, 6:]-chroma[:, :-6]
    inside = inside[:, 6:] & inside[:, :-6]
    return pixels[:, 3:-3], rows, offsets[3:-3], gradient, inside


def trace_contact(frame, profile, color=None):
    pixels, rows, offsets, gradient, inside = profile
    magnitude = np.linalg.norm(gradient, axis=2)
    signal = magnitude if color is None else gradient@color
    valid = inside & (signal >= 5)
    if color is not None:
        valid &= signal >= .83*magnitude
    strength = np.where(valid, signal, 0.)
    peak = strength.max(axis=1, keepdims=True)
    leading = (strength >= .89*peak) & (strength >= 5)
    edge = np.argmax(leading, axis=1)
    keep = leading.any(axis=1) & (edge > 1) & (edge < len(offsets)-2)
    if keep.sum() < 26:
        return None
    row = np.flatnonzero(keep)
    along = rows[row]
    across = offsets[edge[row]]
    points = np.column_stack((along, across))
    # Reserve interleaved stations before fitting each source-view line.
    held = np.arange(len(row)) % 5 == 2
    fit, inlier = cv.estimateAffinePartial2D(np.column_stack((along[~held], np.zeros((~held).sum()))),
                                             points[~held], method=cv.RANSAC, ransacReprojThreshold=.035)
    if fit is None or abs(fit[1, 0]) > .24 or inlier.sum() < .63*(~held).sum():
        return None
    straight = abs(across-(fit[1, 0]*along+fit[1, 2])) <= .040
    if straight[held].sum() < .68*held.sum() or np.ptp(along[straight]) < .62:
        return None
    row, along = row[straight], along[straight]
    color_step = np.median(gradient[row, edge[row]], axis=0)
    length = np.linalg.norm(color_step)
    if length < 6:
        return None
    take = np.rint(np.linspace(0, len(row)-1, min(16, len(row)))).astype(int)
    return Trace(frame, pixels[row[take], edge[row[take]]], along[take], color_step/length)


def find_turn_curbs(frames, poses, transforms, valid, sections, turn, source_colors):
    """Extend a straight curb only when the same ground contact is visible in source frames."""
    start, end = turn['start_seconds'], turn['end_seconds']
    ids = []
    positions = np.full((len(frames), 2), np.nan)
    for i, pose in poses.items():
        positions[i] = pose[:2]
    center = np.median([positions[i] for i in poses if start <= frames[i].t <= end], axis=0)
    if center.shape != (2,) or not np.isfinite(center).all():
        return []
    curbs = [curb_reference(section, transforms, positions, center) for section in sections]
    curbs = [curb for curb in curbs if curb is not None]
    if not curbs:
        return []
    for i in sorted(poses):
        time = frames[i].t
        stride = .12 if start-.9 <= time <= end+.9 else .32
        if start-15. <= time <= end+15. and (not ids or time-frames[ids[-1]].t >= stride):
            ids.append(i)
    profiles = [[] for _ in curbs]
    for i, image in source_colors(ids):
        for curb, records in zip(curbs, profiles):
            station = positions[i]@curb.axis-curb.turn_station
            if -2.0 <= station <= 13. and abs(positions[i]@curb.outward-curb.offset) <= 3.8:
                records.append((i, contact_profile(curb, image, valid, transforms[i], positions[i])))
    verified = []
    for curb, records in zip(curbs, profiles):
        def anchor(trace):
            return 3.5 <= np.median(trace.station)-curb.turn_station <= 9.5

        seeds = [trace_contact(i, profile) for i, profile in records]
        colors = [trace.color for trace in seeds if trace is not None and anchor(trace)]
        if len(colors) < 6:
            continue
        direction = np.median(colors, axis=0)
        norm = np.linalg.norm(direction)
        if norm < .75:
            continue
        for i, profile in records:
            trace = trace_contact(i, profile, direction/norm)
            if trace is None:
                continue
            station = np.median(trace.station)-curb.turn_station
            if anchor(trace):
                curb.anchor.append(trace)
            elif -2.8 <= station < 3.5:
                curb.approach.append(trace)
        if len(curb.anchor) < 6 or len(curb.approach) < 9:
            continue
        supports = sorted((trace.station.min(), trace.station.max()) for trace in curb.approach+curb.anchor)
        reached = supports[0][1]
        for left, right in supports[1:]:
            if left > reached+.30:
                break
            reached = max(reached, right)
        if reached >= min(trace.station.max() for trace in curb.anchor):
            verified.append(curb)
    return verified


def common_station_error(curb, traces, frames, poses, transforms, withheld):
    """Compare the same longitudinal portion of the curb in two separated views."""
    records = []
    for trace in traces:
        points = project(transforms[trace.frame], trace.pixels)
        along = points@curb.axis
        if np.ptp(along) >= .4:
            order = np.argsort(along)
            records.append((trace.frame, along[order], (points@curb.outward)[order]))
    residual = []
    for k, (i, first, first_across) in enumerate(records):
        for j, second, second_across in records[k+1:]:
            low, high = max(first[0], second[0]), min(first[-1], second[-1])
            if ((i in withheld or j in withheld) and .22 <= abs(frames[j].t-frames[i].t) <= 1.8 and high-low >= .42
                    and np.linalg.norm(poses[i][:2]-poses[j][:2]) >= .20):
                sample = np.linspace(low, high, 5)
                a = np.searchsorted(first, sample).clip(1, len(first)-1)
                b = np.searchsorted(second, sample).clip(1, len(second)-1)
                close = ((first[a]-first[a-1] <= .30) & (second[b]-second[b-1] <= .30))
                actual = sample[close]
                residual.extend(abs(np.interp(actual, first, first_across)-np.interp(actual, second, second_across)))
    return np.percentile(residual, [50, 90]) if len(residual) >= 20 else None
