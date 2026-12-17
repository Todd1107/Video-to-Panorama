"""Validate observed ground pixels without bringing the rectification border into comparisons."""

import cv2 as cv
import numpy as np

from .. import accelerator


TURN_SUPPORT_CONFIDENCE = np.float32(.48)


def _neighbours(i, frames, ids):
    chosen = []
    for direction in (-1, 1):
        side = [j for j in ids if 0 < direction*(frames[j].t-frames[i].t) < 1.5]
        for interval in (.22, .52, .88):
            if not side:
                break
            j = min(side, key=lambda k: abs(abs(frames[k].t-frames[i].t)-interval))
            if j not in chosen:
                chosen.append(j)
    return chosen


def _compare(current, current_mask, other, other_mask, warp, size, strict=False):
    """Measure local intensity disagreement using only the actual overlap of two views."""
    warped = cv.warpPerspective(other, warp, size, flags=cv.INTER_LINEAR)
    # Warp the weight with the same interpolation as the image, including the border rule.
    available = (cv.warpPerspective(other_mask, warp, size, flags=cv.INTER_LINEAR) >= 1.) & current_mask
    if not np.any(available):
        return available, available

    comparison = accelerator.dispatch('compare', current, warped, available, strict)
    if comparison is not None:
        return comparison
    joint = available.astype(np.float32)
    # Normalized convolution keeps black remap borders and rejected pixels out of both views.
    # Blur the signed difference rather than each image, using the identical pixel support.
    delta = (current-warped.astype(np.float32))*joint
    smooth_weight = cv.GaussianBlur(joint, (5, 5), 0)
    smooth_delta = cv.GaussianBlur(delta, (5, 5), 0)/np.maximum(smooth_weight, .01)
    exposure_weight = cv.GaussianBlur(joint, (0, 0), 7)
    exposure_change = cv.GaussianBlur(delta, (0, 0), 7)/np.maximum(exposure_weight, .01)
    residual = np.abs(smooth_delta-exposure_change)*joint
    window = (11, 11)
    overlap_fraction = cv.boxFilter(joint, -1, window)
    mean_residual = cv.boxFilter(residual, -1, window)/np.maximum(overlap_fraction, .01)
    testable = available & (overlap_fraction >= .35)
    residual_limit, exposure_limit = (6.5, 27) if strict else (9.5, 45)
    agrees = testable & (mean_residual < residual_limit) & (np.abs(exposure_change) < exposure_limit)
    return testable, agrees


def supported_ground(i, frames, homographies, ids, allowed_masks, ground_positions, turning=False,
                     supplemental=False, turn_references=()):
    """Return each source frame's validated pixels and the strength of its extra evidence."""
    current = frames[i].gray.astype(np.float32)
    allowed = allowed_masks[i] != 0
    size = current.shape[::-1]
    near_agree = np.zeros(current.shape, dtype=np.uint8)
    wide_agree = np.zeros_like(near_agree)
    wide_tested = np.zeros_like(near_agree)
    neighbours = [] if supplemental else _neighbours(i, frames, ids)
    for j in neighbours:
        transform = np.linalg.solve(homographies[i], homographies[j])
        mask_to_warp = (allowed_masks[j] != 0).astype(np.float32)
        available, agreement = _compare(current, allowed, frames[j].gray, mask_to_warp, transform, size)
        near_agree += agreement
        if np.linalg.norm(ground_positions[j]-ground_positions[i]) >= .14:
            wide_tested += available
            wide_agree += agreement

    # If there is a real translated view of a pixel, views at the same position cannot overrule it.
    # At a genuine field-of-view edge there may be one translated view, or only a close view.
    wide_confirmed = (wide_tested != 0) & (wide_agree >= np.minimum(2, wide_tested))
    near_confirmed = (wide_tested == 0) & (near_agree != 0)
    recovered = np.zeros_like(allowed)
    if turning:
        recovered_with_supplemental = np.zeros_like(allowed)
        # Rapid yaw leaves little overlap at the usual time offsets. Shorter, translated
        # views may corroborate geometry without comparing against a different shadow or angle.
        def close_views(candidates):
            close = [j for j in candidates if .055 <= abs(frames[j].t-frames[i].t) <= .42
                     and np.linalg.norm(ground_positions[j]-ground_positions[i]) >= .055]
            return sorted(close, key=lambda j: abs(frames[j].t-frames[i].t))[:6]

        def compare_view(j):
            warp = np.linalg.solve(homographies[i], homographies[j])
            return _compare(current, allowed, frames[j].gray, (allowed_masks[j] != 0).astype(np.float32),
                            warp, size, strict=True)

        close = close_views(ids)
        unchecked = allowed & ~(wide_confirmed | near_confirmed)
        if close and np.any(unchecked):
            confirmed_close = np.zeros(current.shape, dtype=np.uint8)
            available_close = np.zeros_like(confirmed_close)
            witnesses = []
            for j in close:
                testable, agreement = compare_view(j)
                confirmed_close += agreement
                available_close += testable
                witnesses.append((j, agreement))
            recovered = unchecked & (confirmed_close >= 2) & (2*confirmed_close >= available_close+1)
            if turn_references and np.any(unchecked & ~recovered & (confirmed_close != 0)):
                # A verified intermediate view can corroborate a keyframe's evidence where the
                # footprint boundary passes between two keyframes. Keep one keyframe witness.
                extra_pair = np.zeros_like(allowed)
                for j in close_views(turn_references):
                    testable, agreement = compare_view(j)
                    for k, original_agreement in witnesses:
                        if np.linalg.norm(ground_positions[j]-ground_positions[k]) >= .018:
                            extra_pair |= agreement & original_agreement
                    confirmed_close += agreement
                    available_close += testable
                recovered_with_supplemental = (unchecked & ~recovered & extra_pair &
                                               (2*confirmed_close >= available_close+1))
                recovered |= recovered_with_supplemental
    supported = wide_confirmed | near_confirmed | recovered
    mask = supported.astype(np.uint8)*255
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))
    # Opening is normally anti-extensive. intersect explicitly to keep that invariant at image borders.
    mask &= supported.astype(np.uint8)*255
    confidence = np.where(wide_agree >= 2, 1., np.where(wide_confirmed, .9, .72)).astype(np.float32)
    confidence[mask == 0] = 0
    confidence[recovered & (mask != 0)] = TURN_SUPPORT_CONFIDENCE
    stats = dict(supported=int(np.count_nonzero(mask)),
                 near_only=int(np.count_nonzero((mask != 0) & near_confirmed)),
                 contradicted_by_wide_view=int(np.count_nonzero((wide_tested != 0) & ~wide_confirmed)))
    if turning:
        stats['turn_recovered'] = int(np.count_nonzero((mask != 0) & recovered))
        stats['recovered_with_supplemental_witness'] = int(np.count_nonzero((mask != 0) & recovered_with_supplemental))
    return mask, confidence, stats


def warp_ground_samples(bgr, support, local_homography, size):
    """Render an output sample only if its full bilinear kernel lies on source support."""
    weight = cv.warpPerspective((support != 0).astype(np.float32), local_homography, size,
                                flags=cv.INTER_LINEAR)
    colour = cv.warpPerspective(bgr, local_homography, size, flags=cv.INTER_LINEAR)
    return colour, weight >= 1.
