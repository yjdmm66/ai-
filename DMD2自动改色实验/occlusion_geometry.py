"""Experimental geometric probes for cups and fruit against a plain backdrop."""

import cv2
import numpy as np


def ellipse(width):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))


def rim_openings(hue, saturation, value):
    """Use the dark interior as an anchor, then fit its full rim to local edges."""
    y, x = np.ogrid[:512, :512]
    blue_group = (x < 310) & (y < 263) & (hue >= 106) & (hue <= 178) & (saturation > 95)
    alternatives = []
    for threshold in (125, 143):
        dark = np.uint8(blue_group & (value < threshold))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(dark)
        rims = [(stats[i], centers[i]) for i in range(1, len(stats)) if
                320 < stats[i, 4] < 7600 and stats[i, 2] > 40 and stats[i, 2] / stats[i, 3] > 1.7]
        if 3 <= len(rims) <= 5:
            alternatives.append(rims)
    if not alternatives:
        return []
    seeds = max(alternatives, key=len)
    typical_width = np.median([shape[2] for shape, _ in seeds])
    edge = cv2.Canny(cv2.GaussianBlur(value, (3, 3), 0), 25, 69)
    evidence = np.exp(-0.5 * (cv2.distanceTransform(np.uint8(edge == 0), cv2.DIST_L2, 5) / 2.3)**2)
    theta = np.linspace(0, 2 * np.pi, 48, endpoint=False, dtype=np.float32)
    cosine, sine = np.cos(theta), np.sin(theta)
    fitted = []
    for shape, center in seeds:
        left, top, width, height, _ = shape
        cx, cy = center
        # Partially lit interiors can be much narrower than the opening.
        radius = max(width / 2 + 4, typical_width * 0.54)
        width_options = np.arange(max(42, radius - 10), min(76, radius + 15), 3)
        shifts_x = np.arange(-22 if width < typical_width * 0.74 else -9, 12, 3)
        shifts_y = np.arange(-7, 7, 2)
        gx, gy, rx, ry = np.meshgrid(cx + shifts_x, cy + shifts_y, width_options,
                                     np.arange(10, 23, 2), indexing="ij")
        trials = np.column_stack((gx.ravel(), gy.ravel(), rx.ravel(), ry.ravel()))
        if not len(trials):
            return []
        xx = np.rint(trials[:, 0, None] + trials[:, 2, None] * cosine).astype(int).clip(0, 511)
        yy = np.rint(trials[:, 1, None] + trials[:, 3, None] * sine).astype(int).clip(0, 511)
        scores = evidence[yy, xx].mean(axis=1)
        scores -= 0.003 * np.abs(trials[:, 1] - cy)
        scores -= 0.0015 * np.abs(trials[:, 2] - (radius + 2))
        center_x, center_y, radius_x, radius_y = trials[scores.argmax()]
        fitted.append([float(item) for item in (center_x, center_y, radius_x, radius_y)])
    return sorted(fitted, key=lambda rim: rim[1])


def apple_circles(frame, hue, saturation, value):
    """Use value-channel circles to refine grayscale anchors at occlusions."""
    crop_left, crop_top = 230, 186
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    red = ((hue <= 26) | (hue >= 164)) & (saturation >= 54)
    y, x = np.ogrid[:512, :512]
    stages = []
    for channel in (gray, value):
        blurred = cv2.GaussianBlur(channel, (7, 7), 1.5)
        found = cv2.HoughCircles(blurred[crop_top:400, crop_left:], cv2.HOUGH_GRADIENT, 1.2, 41,
                                param1=70, param2=22, minRadius=41, maxRadius=66)
        circles = []
        if found is not None:
            for cx, cy, radius in found[0]:
                cx, cy = float(cx + crop_left), float(cy + crop_top)
                inner = (x - cx)**2 + (y - cy)**2 < (0.69 * radius)**2
                if np.mean(red[inner]) >= 0.67:
                    circles.append([cx, cy, float(radius)])
        stages.append(circles)
    circles, candidates = stages
    if not circles:
        return candidates
    if candidates:
        distances = np.linalg.norm(np.asarray(circles)[:, None, :2] - np.asarray(candidates)[None, :, :2], axis=2)
        for _ in range(min(distances.shape)):
            i, j = np.unravel_index(distances.argmin(), distances.shape)
            if distances[i, j] > 23:
                break
            circles[i] = candidates[j]
            distances[i, :] = np.inf
            distances[:, j] = np.inf
    return sorted(circles, key=lambda apple: apple[1] + 0.5 * apple[2])


def cup_silhouette(rim):
    """Approximate an upright tapered cup below its fitted oval opening."""
    cx, cy, rx, ry = rim
    base = cy + 2.95 * rx
    shape = np.zeros((512, 512), dtype=np.uint8)
    outline = [(cx - rx, cy), (cx + rx, cy), (cx + 0.72 * rx, base - 6),
               (cx + 0.57 * rx, base + 1), (cx - 0.57 * rx, base + 1),
               (cx - 0.72 * rx, base - 6)]
    cv2.fillConvexPoly(shape, np.rint(outline).astype(np.int32), 1)
    cv2.ellipse(shape, (round(cx), round(cy)), (round(rx), round(ry)), 0, 0, 360, 1, cv2.FILLED)
    return shape


def visible_rim_highlights(rgb, rims):
    """Lock confirmed highlights on the exposed rear arcs of retained cup rims."""
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    theta = np.linspace(np.pi, 2 * np.pi, 170, dtype=np.float32)
    cos, sin = np.cos(theta), np.sin(theta)
    offsets = np.arange(-13, 14, dtype=np.float32)
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    for cx, cy, rx, ry in rims:
        anchor = 2 * np.column_stack((cx + rx * cos, cy + ry * sin))
        normal = np.column_stack((ry * cos, rx * sin))
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1)
        paths = anchor[:, None] + normal[:, None] * offsets[None, :, None]
        inner = paths - 3.0 * normal[:, None]
        outer = paths + 3.0 * normal[:, None]
        sampled = [cv2.remap(lum, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                             cv2.INTER_LINEAR) for points in (paths, inner, outer)]
        path_rgb = cv2.remap(rgb, paths[..., 0].astype(np.float32), paths[..., 1].astype(np.float32),
                             cv2.INTER_LINEAR).astype(np.float32)
        highlight, inner_luma, outer_luma = sampled
        contrast = highlight - np.maximum(inner_luma, outer_luma - 13)
        cool = (path_rgb[..., 2] + 4 >= path_rgb[..., 0]) & (highlight >= 103)
        evidence = np.where(cool, contrast - 0.85 * np.abs(offsets)[None, :], -200)
        chosen = np.argmax(evidence, axis=1)
        at = np.arange(len(theta))
        local = offsets[chosen]
        median = np.median(np.stack([np.roll(local, shift) for shift in range(-3, 4)]), axis=0)
        visible = (contrast[at, chosen] >= 17) & (evidence[at, chosen] >= 9) & (np.abs(local - median) < 4)
        visible = cv2.morphologyEx(np.uint8(visible)[None, :], cv2.MORPH_OPEN,
                                   np.ones((1, 5), dtype=np.uint8))[0] != 0
        if visible.sum() < 16:
            continue
        points = np.rint(paths[at[visible], chosen[visible]]).astype(int)
        for x, y in points:
            cv2.circle(mask, (x, y), 2, 1, cv2.FILLED)
    return mask != 0


def red_fruit_silhouette(apple):
    cx, cy, radius = apple
    shape = np.zeros((512, 512), dtype=np.uint8)
    cv2.ellipse(shape, (round(cx), round(cy)), (round(radius), round(0.99 * radius)), 0, 0, 360, 1, cv2.FILLED)
    return shape


def fit_visible_contour(frame, shape, search=9):
    """Follow input-image edges near the geometric silhouette with a smooth path."""
    contours, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return shape
    curve = max(contours, key=cv2.contourArea)[::4, 0].astype(np.float32)
    if len(curve) < 12:
        return shape
    tangent = np.roll(curve, -2, axis=0) - np.roll(curve, 2, axis=0)
    tangent /= np.maximum(1, np.linalg.norm(tangent, axis=1, keepdims=True))
    normal = tangent[:, ::-1] * np.array((1, -1), dtype=np.float32)
    offsets = np.arange(-search, search + 1, dtype=np.float32)
    sample = curve[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    outside = sample + 1.8 * normal[:, None, :]
    inside = sample - 1.8 * normal[:, None, :]
    measured = [cv2.remap(frame, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE) for points in (outside, inside)]
    contrast = np.linalg.norm(measured[0].astype(np.float32) - measured[1], axis=2)
    evidence = np.minimum(contrast, 68) - np.abs(offsets)[None, :] * 2.6
    anchor = np.argmax(evidence[:, search])
    evidence = np.roll(evidence, -anchor, axis=0)
    step = np.abs(offsets[:, None] - offsets[None, :])
    transition = 2.8 * step + np.where(step > 3, 1000, 0)
    cost = -evidence[0] + 0.9 * abs(offsets)
    previous = []
    for row in evidence[1:]:
        options = cost[:, None] + transition
        previous.append(np.argmin(options, axis=0))
        cost = options.min(axis=0) - row
    path = [int(np.argmin(cost + 3.5 * np.abs(offsets)))]
    for choices in reversed(previous):
        path.append(choices[path[-1]])
    shift = np.roll(offsets[path[::-1]], anchor)
    shift = (np.roll(shift, 1) + 2 * shift + np.roll(shift, -1)) / 4
    fitted = np.rint(curve + normal * shift[:, None]).astype(np.int32)
    region = np.zeros_like(shape)
    cv2.fillPoly(region, [fitted], 1)
    return region


def refine_shared_boundary(frame, target, protected):
    """Snap the uncertain ownership band to the nearest visible image edges."""
    around_target = cv2.dilate(target, ellipse(17)) != 0
    around_kept = cv2.dilate(protected, ellipse(17)) != 0
    seam = around_target & around_kept
    combined = (target != 0) | (protected != 0)
    if not seam.any():
        return target, protected
    markers = np.zeros(target.shape, dtype=np.int32)
    markers[(protected != 0) & ~seam] = 1
    markers[(target != 0) & ~seam] = 2
    markers[(cv2.dilate(np.uint8(combined), ellipse(7)) == 0)] = 3
    cv2.watershed(cv2.GaussianBlur(frame, (3, 3), 0), markers)
    movable = seam & combined
    remove = (target != 0) & (~movable | (markers != 1))
    remove |= movable & (markers == 2)
    keep = (protected != 0) & ~remove
    keep |= movable & (markers == 1)
    return np.uint8(remove), np.uint8(keep)


def occlusion_geometry(rgb):
    """Return scene detections and color-supported candidate regions for replay."""
    frame = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_RGB2HSV))
    rims = rim_openings(hue, saturation, value)
    apples = apple_circles(frame, hue, saturation, value)
    diagnostics = {"cups_detected": len(rims), "apples_detected": len(apples),
                   "rims_half_resolution": rims, "apples_half_resolution": apples}
    if not 3 <= len(rims) <= 5 or not 3 <= len(apples) <= 5:
        return None, None, diagnostics
    y, x = np.ogrid[:512, :512]
    blue_or_purple = (x < 305) & (hue >= 89) & (hue <= 179) & (saturation >= 40) & (value >= 27)
    red = (x >= 225) & ((hue <= 27) | (hue >= 166)) & (saturation >= 45) & (value >= 40)
    target = np.zeros((512, 512), dtype=np.uint8)
    protected = np.zeros_like(target)
    if len(rims) > 3:
        keep_cups = np.maximum.reduce([fit_visible_contour(frame, cup_silhouette(item), search=12)
                                       for item in rims[-3:]]) != 0
        remove_cups = np.maximum.reduce([cup_silhouette(item) for item in rims[:-3]])
        extra = cv2.dilate(remove_cups, ellipse(17)) != 0
        purple = (hue >= 132) & (hue <= 176) & (saturation >= 65)
        # Only clear violet pixels inside a removed, visibly violet opening's
        # column. A surviving cup with a violet interior needs recoloring.
        for cx, cy, rx, ry in rims[:-3]:
            core = ((x - cx) / max(3, 0.65 * rx))**2 + ((y - cy) / max(3, 0.65 * ry))**2 < 1
            if np.mean(purple[core]) > 0.55:
                silhouette = cup_silhouette((cx, cy, rx + 5, ry)) != 0
                keep_cups[purple & silhouette] = False
        target[(extra & blue_or_purple) & ~keep_cups] = 1
        protected[keep_cups & blue_or_purple] = 1
    if len(apples) > 3:
        keep_fruit = np.maximum.reduce([fit_visible_contour(frame, red_fruit_silhouette(item))
                                        for item in apples[-3:]]) != 0
        remove_fruit = np.maximum.reduce([red_fruit_silhouette(item) for item in apples[:-3]])
        extra = cv2.dilate(remove_fruit, ellipse(19)) != 0
        for cx, cy, radius in apples[-3:]:
            stem = (np.abs(x - cx) < 10) & (y > cy - radius - 12) & (y < cy - radius + 4)
            dark_stem = stem & (value < 155) & (hue >= 23) & (hue <= 86)
            protected[cv2.dilate(np.uint8(dark_stem), ellipse(5)) != 0] = 1
        target[(extra & red) & ~keep_fruit & (protected == 0)] = 1
        protected[keep_fruit & red] = 1
    target, protected = refine_shared_boundary(frame, target, protected)
    return target, protected, diagnostics
