"""Conservative CPU repair for separable objects on a visually uniform surface."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Foreground:
    labels: np.ndarray
    components: tuple[tuple[int, int, int, int, int, int], ...]


def foreground(rgb):
    """Find compact, chromatically distinct objects on a single-color background."""
    if rgb.shape != (1024, 1024, 3):
        return None
    half = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(half, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate((lab[:24].reshape(-1, 3), lab[-24:].reshape(-1, 3),
                             lab[24:-24, :24].reshape(-1, 3), lab[24:-24, -24:].reshape(-1, 3)))
    chroma = np.median(border[:, 1:], axis=0)
    spread = np.percentile(np.linalg.norm(border[:, 1:] - chroma, axis=1), 94)
    if spread > 16:
        return None
    distance = np.linalg.norm(lab[..., 1:] - chroma, axis=2)
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(np.uint8(distance > max(17, spread + 9)), cv2.MORPH_CLOSE, element)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = tuple((index, int(x), int(y), int(w), int(h), int(area))
                       for index, (x, y, w, h, area) in enumerate(stats[1:], 1)
                       if area >= 500)
    if not components or any(area > 39000 or min(x, y, 512 - x - w, 512 - y - h) < 7
                             for _, x, y, w, h, area in components):
        return None
    return Foreground(labels, components)


def background_donor(half, occupied, x, y, alpha, edge):
    """Match the patch edge to a nearby, foreground-free part of the same image."""
    image = np.asarray(half, dtype=np.float32) / 255
    height, width = alpha.shape
    scores = cv2.matchTemplate(image, image[y:y+height, x:x+width], cv2.TM_SQDIFF, mask=edge)
    required = np.float32((alpha > 0) | (edge != 0))
    blocked = cv2.matchTemplate(np.float32(occupied), required, cv2.TM_CCORR)
    if blocked.shape != scores.shape:
        raise RuntimeError("Donor mask and matching grid do not agree")
    ys, xs = np.ogrid[:scores.shape[0], :scores.shape[1]]
    scores = np.maximum(scores, 0) / (3 * edge.sum())
    distance = ((xs - x)**2 + (ys - y)**2) / (512**2)
    combined = np.where(blocked < 0.5, scores + 0.011 * distance, np.inf)
    iy, ix = map(int, np.unravel_index(combined.argmin(), combined.shape))
    if not np.isfinite(combined[iy, ix]) or scores[iy, ix] > 0.006:
        return None
    return ix, iy, float(combined[iy, ix])


def remove_one_round_instance(rgb, expected):
    """Remove one isolated round object when the input is a single visible object class."""
    observed = foreground(rgb)
    if observed is None or not 2 <= expected <= 12:
        return rgb, {"status": "unconfirmed_foreground"}
    count = len(observed.components)
    if count == expected:
        return rgb, {"status": "already_exact", "before": count, "after": count}
    if count != expected + 1:
        return rgb, {"status": "unsupported_count_error", "before": count}
    median_area = np.median([item[-1] for item in observed.components])
    if any(not 0.49 * median_area <= area <= 2.1 * median_area or
           not 0.65 <= w / h <= 1.85 or area / (w * h) < 0.57
           for _, _, _, w, h, area in observed.components):
        return rgb, {"status": "not_separable_round_instances", "before": count}
    half = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    obstacles = np.zeros((512, 512), dtype=np.uint8)
    for index, *_ in observed.components:
        obstacles[observed.labels == index] = 1
    dilation = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    occupied = cv2.dilate(obstacles, dilation)
    # Smaller objects are cheaper to replace and usually leave a more balanced composition.
    options = []
    for rank, (index, left, top, width, height, _) in enumerate(sorted(observed.components, key=lambda item: item[-1])):
        if rank >= 4 and options:
            break
        pad = max(14, round(0.23 * min(width, height)))
        x, y = left - pad, top - pad
        w, h = width + 2 * pad, height + 2 * pad
        if x < 0 or y < 0 or x+w > 512 or y+h > 512:
            continue
        patch = observed.labels[y:y+h, x:x+w]
        distance = cv2.distanceTransform(np.uint8(patch != index), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        alpha = np.clip((pad * 0.96 - distance) / (0.48 * pad), 0, 1)
        neighbors = (patch != 0) & (patch != index)
        if np.any(neighbors & (alpha > 0)):
            continue
        edge = np.uint8((distance >= pad) & (distance <= 1.35 * pad) & ~neighbors)
        if edge.sum() < 150:
            continue
        donor = background_donor(half, occupied, x, y, alpha, edge)
        if donor is not None:
            options.append((donor[2], x, y, w, h, donor[0], donor[1], alpha, edge))
    for _, x, y, w, h, dx, dy, alpha, edge in sorted(options, key=lambda option: option[0]):
        x, y, w, h, dx, dy = (2 * value for value in (x, y, w, h, dx, dy))
        target = rgb[y:y+h, x:x+w].astype(np.float32)
        source = rgb[dy:dy+h, dx:dx+w].astype(np.float32)
        rim = cv2.resize(edge, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        delta = np.median((target - source)[rim], axis=0)
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        candidate = rgb.copy()
        candidate[y:y+h, x:x+w] = np.uint8(np.clip(np.rint(target * (1 - alpha) + (source + delta) * alpha), 0, 255))
        verified = foreground(candidate)
        if verified is not None and len(verified.components) == expected:
            return candidate, {"status": "repaired", "before": count, "after": expected,
                               "modified_box": [x, y, x+w, y+h]}
    return rgb, {"status": "no_safe_donor", "before": count}


def repair_round_count(rgb, expected):
    """Commit only when up to two extra, isolated instances have both been removed."""
    observed = foreground(rgb)
    if observed is None or not 2 <= expected <= 12:
        return rgb, {"status": "unconfirmed_foreground"}
    count = len(observed.components)
    if count == expected:
        return rgb, {"status": "already_exact", "before": count, "after": count}
    if count - expected not in (1, 2):
        return rgb, {"status": "unsupported_count_error", "before": count}
    candidate = rgb
    edits = []
    for wanted in range(count - 1, expected - 1, -1):
        candidate, step = remove_one_round_instance(candidate, wanted)
        if step["status"] != "repaired":
            return rgb, {"status": step["status"], "before": count}
        edits.append(step["modified_box"])
    return candidate, {"status": "repaired", "before": count, "after": expected,
                       "modified_boxes": edits}


HUES = {"红色": 0, "橙色": 16, "黄色": 27, "绿色": 53, "青色": 89, "蓝色": 110, "紫色": 142, "粉色": 168}


def recolor_black(rgb, mask):
    """Map a verified black target's lightness while preserving local shading."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    distance = cv2.distanceTransform(np.uint8(mask), cv2.DIST_L2, 5)
    core = distance >= 5
    if np.count_nonzero(core) < 0.5 * np.count_nonzero(mask):
        return rgb, {"status": "uncertain_color_region"}
    values = lab[core].astype(np.float32)
    low, median, high = np.percentile(values[:, 0], (8, 50, 97))
    chroma = np.median(np.linalg.norm(values[:, 1:] - 128, axis=1))
    if median < 52 and chroma < 10:
        return rgb, {"status": "already_exact", "median_lightness": round(float(median * 100 / 255), 2)}
    if median - low < 3 or high - median < 3:
        return rgb, {"status": "low_lightness_support"}
    changed = lab.copy()
    changed[..., 0][mask] = np.rint(np.interp(lab[..., 0][mask], (0, low, median, high, 255),
                                             (4, 18, 38, 81, 149))).astype(np.uint8)
    changed[..., 1:][mask] = np.rint(128 + 0.035 * (lab[..., 1:][mask].astype(np.float32) - 128)).astype(np.uint8)
    rendered = cv2.cvtColor(changed, cv2.COLOR_LAB2RGB)
    strength = np.minimum(distance[mask] / 4, 1)[:, None]
    result = rgb.copy()
    result[mask] = np.rint(rgb[mask] * (1 - strength) + rendered[mask] * strength).astype(np.uint8)
    after = cv2.cvtColor(result, cv2.COLOR_RGB2LAB)[core].astype(np.float32)
    return result, {"status": "recolored_black", "median_lightness_before": round(float(median * 100 / 255), 2),
                    "median_lightness_after": round(float(np.median(after[:, 0]) * 100 / 255), 2),
                    "median_chroma_after": round(float(np.median(np.linalg.norm(after[:, 1:] - 128, axis=1))), 2)}


def recolor_instance(rgb, mask, target):
    """Shift a verified instance's hue without changing its shading or other pixels."""
    if (target not in HUES and target != "黑色") or mask.shape != rgb.shape[:2] or mask.dtype != np.bool_:
        return rgb, {"status": "invalid_color_region"}
    fraction = float(mask.mean())
    if not 0.002 <= fraction <= 0.22:
        return rgb, {"status": "uncertain_color_region"}
    if target == "黑色":
        return recolor_black(rgb, mask)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    chromatic = mask & (hsv[..., 1] >= 38) & (hsv[..., 2] >= 35)
    if chromatic.sum() < 0.55 * mask.sum():
        return rgb, {"status": "low_color_support"}
    distance = (hsv[..., 0].astype(np.int16) - HUES[target] + 90) % 180 - 90
    off_tone = chromatic & (np.abs(distance) > 19)
    if off_tone.sum() < 0.025 * mask.sum():
        return rgb, {"status": "already_exact", "hue_before": HUES[target]}
    phases = hsv[..., 0][off_tone] * np.pi / 90
    concentration = np.exp(1j * phases).mean()
    if abs(concentration) < 0.88:
        return rgb, {"status": "multicolor_region"}
    current = round(np.angle(concentration) * 90 / np.pi) % 180
    shift = (HUES[target] - current + 90) % 180 - 90
    if abs(shift) < 9:
        return rgb, {"status": "already_exact", "hue_before": current}
    shifted = hsv.copy()
    chromatic &= np.abs(distance) > 8
    shifted[..., 0][chromatic] = np.rint(HUES[target] + 6 * np.tanh(distance[chromatic] / 9)).astype(np.int16) % 180
    changed = cv2.cvtColor(shifted, cv2.COLOR_HSV2RGB)
    result = rgb.copy()
    margin = cv2.distanceTransform(np.uint8(chromatic), cv2.DIST_L2, 3)
    blend = np.minimum(margin[chromatic] / 2.25, 1)[:, None]
    result[chromatic] = np.rint(rgb[chromatic] * (1 - blend) + changed[chromatic] * blend).astype(np.uint8)
    return result, {"status": "recolored", "hue_before": current, "hue_after": HUES[target],
                    "changed_pixels": int(chromatic.sum())}
