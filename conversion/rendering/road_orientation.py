"""Choose an output axis from the registered road trajectory."""

import cv2 as cv
import numpy as np


def travel_axis(positions, times):
    """Find a dominant, undirected course from locally straight travelled distance."""
    gaps = np.diff(times)
    if not len(gaps):
        return None
    boundaries = np.flatnonzero(gaps > max(.75, 3*np.median(gaps)))+1
    headings, weights = [], []
    for path in np.split(positions, boundaries):
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        stations, unique = np.unique(distance, return_index=True)
        length = stations[-1]
        if length < .50:
            continue
        span = min(length, 1.75)
        centres = np.linspace(0., length-span, max(1, int(np.ceil((length-span)/.35))+1))
        path = path[unique]
        chord = np.column_stack([np.interp(centres+span, stations, coordinate)-
                                 np.interp(centres, stations, coordinate) for coordinate in path.T])
        norms = np.linalg.norm(chord, axis=1)
        straight = norms >= .88*span
        headings.extend(np.arctan2(chord[straight, 1], chord[straight, 0]) % np.pi)
        weights.extend(norms[straight]*(length/(span*len(centres))))
    if not weights:
        return None
    headings, weights = np.asarray(headings), np.asarray(weights)
    # Modulo pi makes a second pass in the opposite direction support the same axis.
    votes, bins = np.histogram(headings, bins=90, range=(0., np.pi), weights=weights)
    consensus = np.convolve(np.r_[votes[-6:], votes, votes[:6]], np.ones(13), mode='valid')
    strongest = int(np.argmax(consensus))
    if consensus[strongest] < .30*weights.sum():
        return None
    angle = (bins[strongest]+bins[strongest+1])/2.
    nearby = abs((headings-angle+np.pi/2) % np.pi-np.pi/2) <= np.deg2rad(13)
    return float(.5*np.angle(np.dot(weights[nearby], np.exp(2j*headings[nearby]))))


def output_orientation(positions, times, footprint, mode, curb_parameters=None):
    """Rotate the dominant road direction onto the requested image axis."""
    angle = travel_axis(positions, times)
    evidence = 'registered travel direction'
    if angle is None:
        evidence = 'ground footprint'
        center = footprint.mean(axis=0)
        corners = cv.boxPoints(cv.minAreaRect((footprint-center).astype(np.float32)))
        sides = np.diff(np.vstack([corners, corners[:1]]), axis=0)
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.max() > 1.08*lengths.min():
            x, y = sides[np.argmax(lengths)]
            angle = np.arctan2(y, x)
        else:
            evidence, angle = 'ground axes', 0.
    elif curb_parameters is not None:
        # Where reviewed straight curbs exist, use the line closest to the main course.
        tangents = np.asarray(curb_parameters)[:, 0]+np.pi/2
        differences = abs((tangents-angle+np.pi/2) % np.pi-np.pi/2)
        nearest = int(np.argmin(differences))
        if differences[nearest] < np.deg2rad(15):
            evidence, angle = 'reviewed curb and registered travel direction', tangents[nearest]
    axis = mode if mode != 'auto' else ('horizontal' if abs(np.cos(angle)) >= abs(np.sin(angle)) else 'vertical')
    target = 0. if axis == 'horizontal' else np.pi/2
    delta = (target-angle+np.pi/2) % np.pi-np.pi/2
    c, s = np.cos(delta), np.sin(delta)
    rotation = np.array([[c, -s], [s, c]])
    rotation[abs(rotation) < 1e-12] = 0.
    return rotation, dict(mode=mode, axis=axis, reference=evidence,
                          reference_angle_ground_degrees=float(np.rad2deg(angle % np.pi)),
                          clockwise_rotation_degrees=float(np.rad2deg(delta)))
