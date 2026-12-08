"""Replay new dense-count and cup-color experiments on archived DMD2 outputs."""

import argparse
import base64
import io
import json
import time
from functools import partial
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from occlusion_geometry import occlusion_geometry, visible_rim_highlights
from repair_object_details import recolor_instance


def ellipse(width):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))


def tomato_instances(rgb):
    small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_RGB2HSV))
    red = ((hue < 24) | (hue > 168)) & (saturation > 105) & (value > 55)
    red = cv2.morphologyEx(red.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(9))
    distance = cv2.distanceTransform(red, cv2.DIST_L2, 5)
    for threshold in (22, 26, 18):
        _, cores, stats, centers = cv2.connectedComponentsWithStats(np.uint8(distance > threshold))
        major = stats[1:, -1] >= 450
        if major.sum() not in (5, 7) or np.max(stats[1:][major, -1]) > 5500:
            continue
        positions = centers[1:][major]
        markers = np.zeros_like(cores)
        markers[cv2.dilate(red, ellipse(15)) == 0] = 1
        for marker, core in enumerate(np.flatnonzero(major) + 1, 2):
            markers[cores == core] = marker
        cv2.watershed(cv2.GaussianBlur(small, (5, 5), 0), markers)
        masks = []
        for index in range(2, len(positions) + 2):
            component = np.uint8((markers == index) & (cv2.dilate(red, ellipse(5)) != 0))
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            solid = np.zeros_like(component)
            cv2.drawContours(solid, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
            masks.append(solid)
        return positions, masks
    return None


def clean_wood(rgb, left, width):
    """Continue the wood's horizontal grain using only a clear border strip."""
    strip = (rgb[:, :width] if left else rgb[:, -width:]).astype(np.float32)
    low = cv2.GaussianBlur(strip, (33, 1), 0)
    row_high = np.percentile(low, 87, axis=1)[:, None, :]
    # The geometric strip can still contain cast shadow. Flatten only the
    # slow horizontal variation before extending the wood texture.
    correction = np.maximum(row_high - low - 2, 0)
    strip = np.clip(strip + correction, 0, 255)
    coordinates = np.arange(rgb.shape[1]) % (2 * width)
    folded = np.minimum(coordinates, 2 * width - 1 - coordinates)
    if left:
        return np.uint8(strip[:, folded])
    return np.uint8(strip[:, width - 1 - folded[::-1]])


def retained_shadow(masks, selected):
    """Keep a soft contact shadow under retained objects when replacing the background."""
    y, x = np.ogrid[:512, :512]
    illumination = np.ones((512, 512), dtype=np.float32)
    for index, mask in enumerate(masks):
        if index in selected:
            continue
        left, top, width, height = cv2.boundingRect(mask)
        center_x = left + 0.37 * width
        center_y = top + 0.77 * height
        shadow = np.exp(-0.5 * (((x - center_x) / (0.42 * width))**2
                                + ((y - center_y) / (0.32 * height))**2))
        illumination = np.minimum(illumination, 1 - 0.47 * shadow)
    return cv2.resize(illumination, (1024, 1024), interpolation=cv2.INTER_LINEAR)


def repair_tomatoes(rgb):
    found = tomato_instances(rgb)
    if found is None:
        return rgb, {"status": "unconfirmed_instances"}
    positions, masks = found
    before = len(positions)
    if before != 7:
        return rgb, {"status": "no_supported_extra_count", "before": before}
    deltas = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    score = 0.48 * np.abs(positions[:, 0] - 256)
    touches = np.zeros_like(deltas)
    for index, mask in enumerate(masks):
        rim = cv2.dilate(mask, ellipse(15)) != 0
        touches[index] = [np.count_nonzero(rim & (other != 0)) for other in masks]
        touches[index, index] = 0
    for index, mask in enumerate(masks):
        score[index] -= touches[index].sum() / np.count_nonzero(mask) * 900
    selected = max(combinations(range(len(masks)), 2),
                   key=lambda pair: (score[pair[0]] + score[pair[1]]
                                     + 0.23 * deltas[pair]
                                     + 0.055 * (touches[pair] + touches[pair[::-1]])))
    kept = np.maximum.reduce([mask for index, mask in enumerate(masks) if index not in selected])
    kept = kept != 0
    red_near = np.maximum.reduce(masks)
    rgb_small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    luminance = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    output = rgb.copy()
    edit_regions = []
    illumination = retained_shadow(masks, selected)
    protected = cv2.resize(np.uint8(kept), (1024, 1024), interpolation=cv2.INTER_NEAREST) != 0
    from_protected = cv2.distanceTransform(np.uint8(~protected), cv2.DIST_L2, 5)
    border_blend = np.minimum(from_protected / 8, 1)
    for index in selected:
        cx, _ = positions[index]
        left = cx < 256
        red_columns = np.flatnonzero(np.any(red_near, axis=0))
        clear_width = red_columns[0] if left else (511 - red_columns[-1])
        donor_width = min(103, max(26, 2 * int(clear_width) - 24))
        source = clean_wood(rgb, left, donor_width)
        source_luma = cv2.cvtColor(cv2.resize(source, (512, 512), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        clear_rows = np.median(source_luma, axis=1, keepdims=True)
        edge_strip = red_near[:, :13] if left else red_near[:, -13:]
        if edge_strip.any():
            return rgb, {"status": "no_clear_wood_donor", "before": before}
        body = cv2.dilate(masks[index], ellipse(17)) != 0
        y, x = np.ogrid[:512, :512]
        shifted_x = np.minimum(x + 13, 511)
        shifted_y = np.maximum(y - 20, 0)
        shadow_search = cv2.dilate(masks[index][shifted_y, shifted_x], ellipse(99)) != 0
        shadow = shadow_search & (luminance < clear_rows - 7) & (red_near == 0)
        edit = np.uint8((body | shadow) & ~kept)
        alpha = cv2.GaussianBlur(cv2.dilate(edit, ellipse(17)).astype(np.float32), (0, 0), 6)
        alpha[shadow] = 1
        alpha[body] = 1
        alpha[kept] = 0
        alpha[alpha < 0.012] = 0
        alpha = cv2.resize(alpha, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        alpha *= border_blend
        changed = alpha > 0
        output[changed] = np.uint8(np.rint(output[changed] * (1 - alpha[changed, None])
                                          + source[changed] * (illumination[changed] * alpha[changed])[:, None]))
        edit_regions.append(cv2.boundingRect(np.uint8(changed)))
    verified = tomato_instances(output)
    changed_protected = np.count_nonzero(np.any(rgb != output, axis=2) & protected)
    return output, {"status": "candidate", "before": before,
                    "after_detector": len(verified[0]) if verified is not None else None,
                    "protected_pixels_changed": changed_protected,
                    "edits_xywh": edit_regions}


def cup_region(rgb):
    """Propose a warm-colored cup part in the upper part of a left cup group."""
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    y, x = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    blue_cups = (x < 610) & (hue >= 94) & (hue <= 125) & (saturation >= 95) & (value >= 35)
    if blue_cups.sum() < 13000:
        return None
    blue_rows = np.flatnonzero(np.count_nonzero(blue_cups, axis=1) >= 25)
    if not blue_rows.size:
        return None
    cutoff = blue_rows[0] + round(0.68 * (blue_rows[-1] - blue_rows[0]))
    warm = (x < 630) & (y < cutoff) & (hue >= 130) & (hue <= 176) & (saturation >= 48) & (value >= 27)
    joined = cv2.morphologyEx(np.uint8(warm), cv2.MORPH_CLOSE, ellipse(13))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    candidates = [i for i, (left, top, width, height, area) in enumerate(stats[1:], 1)
                  if 4000 <= area <= 65000 and 90 <= width <= 270 and height >= 35
                  and left > 35 and top < blue_rows[0] + 125]
    if len(candidates) != 1:
        return None
    candidate = candidates[0]
    left, top, width, height, _ = stats[candidate]
    body = height >= 0.60 * width
    distance = cv2.distanceTransform(np.uint8(labels != candidate), cv2.DIST_L2, 5)
    nearby = distance <= (35 if body else 20)
    same_part = (x >= left - 3) & (x < left + width + 3) & (y >= top - 2)
    if body:
        same_part &= (y < top + height - 30) | (x > left + 0.34 * width)
    region = nearby & same_part & (hue >= (122 if body else 120)) & (hue <= 177)
    region &= (saturation >= 38) & (value >= 27)
    return cv2.erode(np.uint8(region), ellipse(3)) != 0


def repair_cup_scene(rgb):
    region = cup_region(rgb)
    if region is None:
        return rgb, {"status": "no_confirmed_color_region", "count_stage": "unresolved"}
    output, result = recolor_instance(rgb, region, "蓝色")
    changes = np.any(output != rgb, axis=2)
    # This prototype has no safe instance edit for the overlapping cups and fruit.
    return output, {**result, "changed_pixels_measured": np.count_nonzero(changes),
                    "outside_proposed_region_pixels": np.count_nonzero(changes & ~region),
                    "count_stage": "unresolved_overlapping_groups"}


def replay_known_cup_occlusion(rgb):
    """Development control with hand-traced visible rear objects from seed 8129."""
    recolored, color = repair_cup_scene(rgb)
    if color["status"] != "recolored":
        return rgb, {"status": "no_confirmed_color_region"}
    rear_cup = [(200, 153), (448, 153), (448, 221), (398, 221), (360, 227),
                (333, 239), (320, 257), (322, 290), (327, 327), (338, 396),
                (348, 479), (357, 555), (295, 555), (300, 500), (310, 451),
                (319, 402), (328, 378), (333, 347), (332, 338), (317, 325),
                (295, 317), (298, 281), (298, 257), (289, 245), (272, 233),
                (249, 225), (224, 221), (202, 220)]
    rear_apples = [(548, 495), (554, 472), (586, 436), (634, 422), (648, 404),
                   (665, 403), (675, 414), (690, 399), (726, 388), (775, 399),
                   (804, 416), (825, 449), (817, 456), (800, 470), (789, 486),
                   (780, 504), (778, 521), (755, 527), (736, 539), (720, 558),
                   (711, 578), (705, 602), (698, 577), (688, 554), (677, 535),
                   (655, 515), (635, 505), (611, 499),
                   (589, 494), (567, 495)]
    target = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.fillPoly(target, [np.asarray(rear_cup), np.asarray(rear_apples)], 1)
    surface = studio_background(rgb, target, np.zeros(rgb.shape[:2], dtype=bool))
    if surface is None:
        return rgb, {"status": "no_neutral_background"}
    hue, saturation, value = cv2.split(cv2.cvtColor(recolored, cv2.COLOR_RGB2HSV))
    subject = (saturation >= 59) & (value > 34) & ((hue < 31) | (hue > 87))
    distance = cv2.distanceTransform(1 - target, cv2.DIST_L2, 5)
    blend = np.clip((30 - distance) / 21, 0, 1)
    blend[subject & (target == 0)] = 0
    # Keep a small amount of background contrast in the narrow gap between cups.
    y, x = np.ogrid[:1024, :1024]
    gap_shadow = np.exp(-0.5 * (((x - 338) / 25)**2 + ((y - 551) / 44)**2))
    surface *= (1 - 0.095 * gap_shadow[..., None]).astype(np.float32)
    edited = recolored.copy()
    changed = blend > 0
    alpha = blend[changed, None]
    edited[changed] = np.uint8(np.rint(edited[changed] * (1 - alpha) + surface[changed] * alpha))
    return edited, {"status": "candidate_with_manual_object_boundaries",
                    "color_status": color["status"], "manual_regions": 2,
                    "changed_pixels": int(np.count_nonzero(np.any(edited != rgb, axis=2)))}


def remove_occlusion_fringe(rgb, surface, target, protected):
    """Smooth thin colored remnants only along the newly exposed contours."""
    locations = (cv2.dilate(target, ellipse(19)) != 0) & ~protected
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    red = ((hue < 22) | (hue > 166)) & (saturation > 48) & (value > 36)
    blue = (hue >= 89) & (hue <= 163) & (saturation > 52) & (value > 34)
    fringe = np.zeros(target.shape, dtype=bool)
    for subject in (red, blue):
        closed = cv2.morphologyEx(np.uint8(subject), cv2.MORPH_CLOSE, ellipse(7))
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, ellipse(19))
        outside = cv2.distanceTransform(1 - opened, cv2.DIST_L2, 5)
        fringe |= (outside > 1.3) & (closed != 0) & locations
    if not fringe.any() or fringe.sum() > 0.30 * target.sum():
        return rgb, 0
    distance = cv2.distanceTransform(np.uint8(~fringe), cv2.DIST_L2, 5)
    alpha = np.clip((3 - distance) / 3, 0, 1)
    changed = (alpha > 0) & locations
    result = rgb.copy()
    strength = alpha[changed, None]
    result[changed] = np.uint8(np.rint(rgb[changed] * (1 - strength) + surface[changed] * strength))
    return result, int(np.count_nonzero(np.any(result != rgb, axis=2)))


def repair_automatic_cup_occlusion(rgb, *, lock_rim=False):
    """Test layered, automatically detected removal regions on the two archive cups."""
    target, protected, diagnostics = occlusion_geometry(rgb)
    if target is None or not 0.012 <= target.mean() <= 0.20:
        return rgb, {"status": "unconfirmed_automatic_regions", **diagnostics}
    target = cv2.resize(target, (1024, 1024), interpolation=cv2.INTER_NEAREST)
    support = cv2.resize(protected.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_LINEAR)
    keep = cv2.GaussianBlur(support, (0, 0), 1.7)
    rim_lock = np.zeros(rgb.shape[:2], dtype=bool)
    if lock_rim:
        rim_lock = visible_rim_highlights(rgb, diagnostics["rims_half_resolution"][-3:])
        rim_lock &= (cv2.dilate(target, ellipse(21)) != 0) & (cv2.dilate(np.uint8(support >= 0.50), ellipse(11)) != 0)
    protected = (keep >= 0.986) | rim_lock
    surface = studio_background(rgb, target, support > 0)
    if surface is None:
        return rgb, {"status": "no_neutral_background", **diagnostics}
    dist = cv2.distanceTransform(1 - target, cv2.DIST_L2, 5)
    alpha = np.clip((32 - dist) / 24, 0, 1)
    alpha *= 1 - keep
    alpha[protected] = 0
    changed = alpha > 0
    edited = rgb.copy()
    weight = alpha[changed, None]
    edited[changed] = np.uint8(np.rint(rgb[changed] * (1 - weight) + surface[changed] * weight))
    cleaned, fringe_pixels = remove_occlusion_fringe(edited, surface, target, protected)
    recolored, color = repair_cup_scene(cleaned)
    recolored[rim_lock] = rgb[rim_lock]
    _, _, after = occlusion_geometry(recolored)
    return recolored, {"status": "automatic_candidate", **diagnostics,
                       "count_after_detector": {key: after[key] for key in ("cups_detected", "apples_detected")},
                       "color_status": color["status"], "manual_regions": 0,
                       "fringe_pixels_changed": fringe_pixels, "rim_highlight_pixels_locked": int(rim_lock.sum()),
                       "rim_highlight_pixels_changed": int(np.count_nonzero(np.any(recolored != rgb, axis=2) & rim_lock)),
                       "protected_pixels_changed_by_removal": int(np.count_nonzero(np.any(cleaned != rgb, axis=2) & protected))}


def repair_poster_colon(rgb):
    """Find and fix a malformed colon in the printed time of the archive posters."""
    height, width = rgb.shape[:2]
    left, right = round(width * 0.37), round(width * 0.77)
    top, bottom = round(height * 0.18), round(height * 0.38)
    header = rgb[top:bottom, left:right]
    dark = np.uint8(header.max(axis=2) < 96)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(dark)
    ink = [i for i, (_, _, width, height, area) in enumerate(stats[1:], 1)
           if 45 <= area <= 270 and 6 <= width <= 19 and 6 <= height <= 24]
    tall = (stats[:, 3] >= 42) & (stats[:, 3] <= 86) & (stats[:, 2] >= 20) & (stats[:, 2] <= 61)
    candidates = []
    for triplet in combinations(ink, 3):
        upper, extra, lower = sorted(triplet, key=lambda part: centers[part, 1])
        ux, uy = centers[upper]
        lx, ly = centers[lower]
        ex, ey = centers[extra]
        midpoint = (ux + lx) / 2
        if abs(ux - lx) > 3 or not 20 <= ly - uy <= 34 or not 6 <= midpoint - ex <= 18:
            continue
        if not uy + 6 < ey < ly - 6:
            continue
        peer = tall & (abs(centers[:, 1] - ey) < 16)
        offset = centers[peer, 0] - midpoint
        if np.any((-67 < offset) & (offset < -19)) and np.any((19 < offset) & (offset < 68)):
            candidates.append((upper, extra, lower))
    if len(candidates) != 1:
        return rgb, {"status": "no_confirmed_extra_mark", "candidate_colons": len(candidates)}
    upper, extra, lower = candidates[0]
    points = stats[[upper, extra, lower], :4]
    x1, y1 = np.maximum(points[:, :2].min(axis=0) - 5, 0)
    x2, y2 = np.minimum((points[:, :2] + points[:, 2:]).max(axis=0) + 5, (header.shape[1], header.shape[0]))
    tile = header[y1:y2, x1:x2]
    region = labels[y1:y2, x1:x2]
    mark = cv2.dilate(np.uint8(region == extra), ellipse(7))
    keep = cv2.dilate(np.uint8((region == upper) | (region == lower)), ellipse(3))
    mark[keep != 0] = 0
    edited_tile = cv2.inpaint(tile, mark, 4, cv2.INPAINT_TELEA)
    _, _, after, _ = cv2.connectedComponentsWithStats(np.uint8(edited_tile.max(axis=2) < 96))
    visible = int(np.count_nonzero(after[1:, -1] >= 45))
    if visible != 2 or np.any(edited_tile[keep != 0] != tile[keep != 0]):
        return rgb, {"status": "punctuation_verification_failed", "ink_components_after": visible}
    result = rgb.copy()
    result[top + y1:top + y2, left + x1:left + x2] = edited_tile
    return result, {"status": "extra_colon_mark_removed", "ink_components_before": 3,
                    "ink_components_after": visible, "glyph_crop_manually_localized": False,
                    "changed_pixels": int(np.count_nonzero(np.any(result != rgb, axis=2)))}


def black_pen_instances(rgb):
    top = rgb.max(axis=2)
    dark = np.uint8((top < 105) & (top - rgb.min(axis=2) < 37))
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, ellipse(7))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(dark)
    instances = [index for index, (_, y, width, height, area) in enumerate(stats[1:], 1)
                 if 8000 < area < 25000 and 270 < height < 540 and width < 0.58 * height
                 and 130 < y < 540]
    return labels, stats, centers, instances


def srgb_to_linear(pixels):
    normalized = np.asarray(pixels, dtype=np.float32) / 255
    return np.where(normalized <= 0.04045, normalized / 12.92, ((normalized + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(pixels):
    bounded = np.clip(pixels, 0, 1)
    converted = np.where(bounded <= 0.0031308, 12.92 * bounded, 1.055 * np.power(bounded, 1 / 2.4) - 0.055)
    return np.uint8(np.rint(255 * converted))


def decontaminate_pen_matte(tile, matte):
    """Unmix donor fabric from fractional edge pixels in linear light."""
    source = srgb_to_linear(tile)
    alpha = matte[..., None]
    distance = cv2.distanceTransform(np.uint8(matte < 0.5), cv2.DIST_L2, 5)
    lower, upper = tile.min(axis=2), tile.max(axis=2)
    cloth = (distance >= 7) & (distance <= 17) & (lower >= 128) & (upper - lower <= 33)
    if cloth.sum() < 400:
        return source * alpha, {"matte_status": "insufficient_donor_cloth"}
    background = np.median(source[cloth], axis=0)
    unmixed = np.clip(source - (1 - alpha) * background, 0, alpha)
    partial = (alpha >= 0.08) & (alpha < 0.99)
    premultiplied = np.where(partial, unmixed, source * alpha)
    return premultiplied, {"matte_status": "fabric_edge_unmixed", "fabric_donor_pixels": int(cloth.sum())}


def repair_missing_black_pen(rgb, *, unmix_matte=False):
    """Replay one absent pen on the original overhead gloves-and-pens scene."""
    labels, stats, centers, instances = black_pen_instances(rgb)
    if len(instances) != 2:
        return rgb, {"status": "no_confirmed_single_missing_pen", "visible_pen_bodies": len(instances)}
    donor = max(instances, key=lambda index: stats[index, 3])
    x, y, width, height, _ = stats[donor]
    left, top = max(0, x - 18), max(0, y - 18)
    right, bottom = min(1024, x + width + 18), min(1024, y + height + 18)
    original = rgb[top:bottom, left:right]
    dark = np.uint8(labels[top:bottom, left:right] == donor)
    expanded = cv2.dilate(dark, ellipse(17)) != 0
    labels_gc = np.full(dark.shape, cv2.GC_BGD, dtype=np.uint8)
    labels_gc[expanded] = cv2.GC_PR_BGD
    labels_gc[cv2.dilate(dark, ellipse(5)) != 0] = cv2.GC_PR_FGD
    labels_gc[cv2.erode(dark, ellipse(3)) != 0] = cv2.GC_FGD
    cv2.grabCut(original, labels_gc, None, np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
    matte = np.uint8((labels_gc == cv2.GC_FGD) | (labels_gc == cv2.GC_PR_FGD))
    red, green, blue = cv2.split(original.astype(np.int16))
    glove_tone = (red - green > 5) & (green - blue > 2) & (red - blue > 10)
    glove_tone |= (red - blue >= 5) & (red - blue > 0.13 * np.maximum(red, 32)) & (red > green)
    matte[glove_tone] = 0
    matte = cv2.morphologyEx(matte, cv2.MORPH_CLOSE, ellipse(3))
    core_y, core_x = np.where((dark != 0) & ~glove_tone)
    if core_x.size < 4000:
        return rgb, {"status": "no_separable_pen_silhouette"}
    core = np.column_stack((core_x, core_y)).astype(np.float32)
    vx, vy, cx, cy = cv2.fitLine(core, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    radial_core = (core_x - cx) * vy - (core_y - cy) * vx
    low, high = np.percentile(radial_core, (2.5, 97.5))
    yy, xx = np.ogrid[:matte.shape[0], :matte.shape[1]]
    radial = (xx - cx) * vy - (yy - cy) * vx
    matte[(radial < low - 2) | (radial > high + 2)] = 0
    matte = cv2.morphologyEx(matte, cv2.MORPH_OPEN, ellipse(3))
    _, components, foreground, _ = cv2.connectedComponentsWithStats(matte)
    if len(foreground) < 2:
        return rgb, {"status": "no_separable_pen_silhouette"}
    matte = np.uint8(components == (foreground[1:, 4].argmax() + 1))
    _, _, _, verified_height = cv2.boundingRect(matte)
    if not 0.72 <= matte.sum() / dark.sum() <= 1.40 or verified_height < 0.91 * height:
        return rgb, {"status": "ambiguous_pen_silhouette"}
    matte = cv2.GaussianBlur(matte.astype(np.float32), (0, 0), 0.7)
    yx = centers[donor] - (left, top)
    matrix = cv2.getRotationMatrix2D(tuple(yx), -34, 0.89)
    if unmix_matte:
        source, matte_info = decontaminate_pen_matte(original, matte)
    else:
        source = original.astype(np.float32) * matte[..., None]
        matte_info = {}
    saturated = np.uint8(rgb.max(axis=2) - rgb.min(axis=2) >= 43)
    leather = cv2.morphologyEx(saturated, cv2.MORPH_OPEN, ellipse(7)) != 0
    dark_foreground = (labels != 0) & (stats[labels, 4] >= 65)
    occupied = cv2.dilate(np.uint8(leather | dark_foreground), ellipse(15)) != 0
    for center in ((137, 600), (150, 661), (130, 500), (866, 655)):
        transform = matrix.copy()
        transform[:, 2] += np.asarray(center) - yx
        placed = cv2.warpAffine(matte, transform, (1024, 1024))
        where = placed > 0.012
        if not np.any(where & occupied) and 0.72 <= placed.sum() / matte.sum() <= 0.84:
            break
    else:
        return rgb, {"status": "no_safe_empty_pen_position"}
    moved = cv2.warpAffine(source, transform, (1024, 1024))
    shadow_matrix = transform.copy()
    shadow_matrix[:, 2] += (-3, 4)
    shadow = cv2.GaussianBlur(cv2.warpAffine(matte, shadow_matrix, (1024, 1024)), (0, 0), 4.2)
    shadow[(shadow < 0.012) | occupied] = 0
    modified = where | (shadow > 0)
    dim = (1 - 0.16 * shadow[modified]) * (1 - placed[modified])
    result = rgb.copy()
    if unmix_matte:
        background = srgb_to_linear(rgb[modified])
        result[modified] = linear_to_srgb(background * dim[:, None] + moved[modified])
    else:
        result[modified] = np.uint8(np.clip(np.rint(rgb[modified] * dim[:, None] + moved[modified]), 0, 255))
    _, _, _, verified = black_pen_instances(result)
    if len(verified) != 3 or np.any(np.any(result != rgb, axis=2) & occupied):
        return rgb, {"status": "pen_count_or_protection_check_failed", "observed_after": len(verified)}
    return result, {"status": "missing_pen_candidate", "visible_pen_bodies_before": 2, **matte_info,
                    "visible_pen_bodies_after": len(verified), "changed_pixels": int(modified.sum())}


def scissors_dishes(rgb):
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    y, x = np.ogrid[:1024, :1024]
    white = (x > 665) & (value >= 207) & (saturation < 43)
    white = cv2.morphologyEx(np.uint8(white), cv2.MORPH_CLOSE, ellipse(15))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dishes = [item for item in contours if 18000 < cv2.contourArea(item) < 76000]
    gold = (y > 503) & (hue >= 10) & (hue <= 40) & (saturation > 62) & (value > 51)
    columns = np.uint8(np.count_nonzero(gold, axis=0) >= 9)[None, :]
    solid = cv2.morphologyEx(columns, cv2.MORPH_CLOSE, np.ones((1, 34), dtype=np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(solid)
    spans = [(int(left), int(left + width)) for left, _, width, _, _ in stats[1:] if 75 <= width <= 376]
    return dishes, gold, spans


def isolated_scissors(rgb, gold, span, dishes):
    x1, x2 = span
    y_gold, _ = np.where(gold[:, x1:x2])
    left, right = max(0, x1 - 25), min(1024, x2 + 27)
    top, bottom = max(408, int(y_gold.min()) - 176), min(1024, int(y_gold.max()) + 26)
    tile = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype(np.float32)
    backdrop = np.median(cv2.cvtColor(rgb[top:bottom, 135:345], cv2.COLOR_RGB2GRAY), axis=1, keepdims=True)
    chroma = tile.max(axis=2) - tile.min(axis=2)
    local_gold = gold[top:bottom, left:right]
    hinge = y_gold.max() - 0.84 * (x2 - x1)
    y, x = np.ogrid[top:bottom, left:right]
    corridor = (y > hinge + 34) | (np.abs(x - 0.5 * (x2 + x1)) < 0.206 * (x2 - x1))
    exclusion = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.drawContours(exclusion, dishes, -1, 1, cv2.FILLED)
    dish_band = cv2.dilate(exclusion, ellipse(65))[top:bottom, left:right] != 0
    anchors = local_gold | (gray < backdrop - 48) | ((gray > backdrop + 31) & (chroma < 45))
    anchors &= corridor & (~dish_band | local_gold)
    if anchors.sum() < 10500:
        return None
    shape = cv2.morphologyEx(np.uint8(anchors), cv2.MORPH_CLOSE, ellipse(9))
    possible = cv2.dilate(shape, ellipse(21)) != 0
    fg = cv2.erode(np.uint8(anchors), ellipse(3)) != 0
    labels = np.full(shape.shape, cv2.GC_BGD, dtype=np.uint8)
    labels[possible] = cv2.GC_PR_BGD
    labels[shape != 0] = cv2.GC_PR_FGD
    labels[fg] = cv2.GC_FGD
    cv2.grabCut(tile, labels, None, np.zeros((1, 65), np.float64),
                np.zeros((1, 65), np.float64), 2, cv2.GC_INIT_WITH_MASK)
    matte = np.uint8((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD))
    _, components, stats, _ = cv2.connectedComponentsWithStats(matte)
    if len(stats) < 2:
        return None
    silhouette = np.uint8(components == (1 + stats[1:, 4].argmax()))
    red, _, blue = cv2.split(tile.astype(np.int16))
    # Do not transfer the warm shadow of the object or its neighbors as metal.
    neutral_metal = red - blue <= 14
    silhouette[(~neutral_metal & ~local_gold) | ~corridor | (dish_band & ~local_gold)] = 0
    end = int(np.clip(hinge + 18 - top, 1, tile.shape[0]))
    blade_edges = cv2.Canny(gray[:end].astype(np.uint8), 27, 69)
    lines = cv2.HoughLinesP(blade_edges, 1, np.pi / 180, 32, minLineLength=67, maxLineGap=15)
    blade_sides = []
    middle = hinge - 57
    expected_side = (x1 + x2) / 2 - 0.105 * (x2 - x1)
    if lines is not None:
        for sx, sy, ex, ey in lines.reshape(-1, 4):
            if abs(ey - sy) < 70:
                continue
            slope = (ex - sx) / (ey - sy)
            cross = sx + left + slope * (middle - top - sy)
            if 0.045 <= slope <= 0.145 and abs(cross - expected_side) < 15:
                blade_sides.append((slope, cross))
    if blade_sides:
        slope, cross = np.median(blade_sides, axis=0)
        left_edge = cross + (y - middle) * slope
        silhouette[(y < hinge + 8) & (x < left_edge - 2.5)] = 0
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_CLOSE, ellipse(5))
    silhouette = cv2.morphologyEx(silhouette, cv2.MORPH_OPEN, ellipse(3))
    _, parts, verified, _ = cv2.connectedComponentsWithStats(silhouette)
    if len(verified) < 2:
        return None
    silhouette = np.uint8(parts == (1 + verified[1:, 4].argmax()))
    if not 23000 <= silhouette.sum() <= 68000:
        return None
    return tile, silhouette, (left, top, right, bottom)


def count_scissors_pivots(rgb):
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    y = np.arange(rgb.shape[0])[:, None]
    pivot = (y > 440) & (y < 625) & (hue > 11) & (hue < 37) & (saturation > 102) & (value > 137)
    pivot = cv2.morphologyEx(np.uint8(pivot), cv2.MORPH_CLOSE, ellipse(5))
    _, _, stats, _ = cv2.connectedComponentsWithStats(pivot)
    return sum(95 < area < 590 and 12 <= width <= 38 and 12 <= height <= 35
               for _, _, width, height, area in stats[1:])


def fit_scissors_contact_shadow(tile, silhouette, matte, matrix):
    """Estimate the donor's illumination and render it in the destination coordinates."""
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY).astype(np.float32)
    chroma = tile.max(axis=2) - tile.min(axis=2)
    outside = cv2.distanceTransform(1 - silhouette, cv2.DIST_L2, 5)
    comparable = (chroma <= 36) & (gray > 123) & (gray < 213)
    clear = comparable & (outside >= 24) & (outside <= 48)
    if clear.sum() < 500:
        return None, {}

    y, x = np.indices(gray.shape, dtype=np.float32)
    xy = np.stack((np.ones_like(x), x / gray.shape[1], y / gray.shape[0]), axis=2)
    fit = np.linalg.lstsq(xy[clear], gray[clear], rcond=None)[0]
    backdrop = xy @ fit
    deficit = (backdrop - gray) / np.maximum(backdrop, 1)
    nearby = comparable & (outside >= 3) & (outside <= 21)
    support = nearby & (deficit >= 0.045) & (deficit < 0.30)
    if support.sum() < 140:
        return None, {}

    dx = cv2.Sobel(outside, cv2.CV_32F, 1, 0, ksize=3)[support]
    dy = cv2.Sobel(outside, cv2.CV_32F, 0, 1, ksize=3)[support]
    vectors = np.column_stack((dx, dy))
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1)
    direction = np.average(vectors, weights=deficit[support] ** 2, axis=0)
    offset = direction * 7.5
    strength = float(np.clip(np.percentile(deficit[support], 72), 0.08, 0.20))
    # Let the apparent tabletop show through mixed boundary pixels.
    inner_distance = cv2.distanceTransform(silhouette, cv2.DIST_L2, 5)
    ambiguous = (inner_distance < 2.5) & (chroma < 35) & (np.abs(gray - backdrop) < 9)
    clean_matte = matte.copy()
    clean_matte[ambiguous] *= 0.45
    clean_matte = cv2.GaussianBlur(clean_matte, (3, 3), 0.42)
    placed = cv2.warpAffine(clean_matte, matrix, (1024, 1024))
    moved = cv2.warpAffine(tile.astype(np.float32) * clean_matte[..., None], matrix, (1024, 1024))
    shifted = cv2.warpAffine(placed, np.float32(((1, 0, offset[0]), (0, 1, offset[1]))), (1024, 1024))
    contact = cv2.GaussianBlur(placed, (0, 0), 1.5)
    penumbra = cv2.GaussianBlur(shifted, (0, 0), 4.2)
    shadow = 0.25 * contact + 0.75 * penumbra
    info = {"shadow_source_pixels": int(support.sum()),
            "shadow_offset_px": [round(float(value), 2) for value in offset],
            "shadow_max_opacity": round(strength, 3)}
    return (placed, moved, shadow, strength), info


def repair_scissors_and_dish(rgb, *, refine_contact_shadow=False):
    """Replay simultaneous undercount and overcount on the mixed archive scene."""
    dishes, gold, spans = scissors_dishes(rgb)
    before = [len(spans), len(dishes)]
    if before != [1, 2]:
        return rgb, {"status": "unconfirmed_scissors_or_dishes", "before": before}
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb[172:445, 62:244], cv2.COLOR_RGB2HSV))
    extra_bronze = np.uint8((hue > 2) & (hue < 42) & (saturation > 48) & (value < 145))
    extra_bronze = cv2.morphologyEx(extra_bronze, cv2.MORPH_OPEN, ellipse(7))
    _, _, possible, _ = cv2.connectedComponentsWithStats(extra_bronze)
    if np.any(possible[1:, 4] > 1750):
        return rgb, {"status": "unresolved_bronze_object", "before": before}
    source = isolated_scissors(rgb, gold, spans[0], dishes)
    if source is None:
        return rgb, {"status": "unconfirmed_scissors_silhouette", "before": before}
    tile, silhouette, (left, top, right, bottom) = source
    matte = cv2.GaussianBlur(silhouette.astype(np.float32), (0, 0), 0.68)
    donor_center = cv2.moments(silhouette)
    center = np.array((donor_center["m10"], donor_center["m01"])) / donor_center["m00"]
    matrix = cv2.getRotationMatrix2D(tuple(center), 19, 0.85)
    matrix[:, 2] += (301, 666) - center
    placed = cv2.warpAffine(matte, matrix, (1024, 1024))
    moved = cv2.warpAffine(tile.astype(np.float32) * matte[..., None], matrix, (1024, 1024))
    fitted_shadow = None
    contact_info = {}
    if refine_contact_shadow:
        fitted_shadow, contact_info = fit_scissors_contact_shadow(tile, silhouette, matte, matrix)
        if fitted_shadow is not None:
            placed, moved, shadow, shadow_strength = fitted_shadow
        else:
            contact_info = {"shadow_status": "insufficient_donor_evidence"}
    subject = np.zeros((1024, 1024), dtype=np.uint8)
    subject[top:bottom, left:right] = silhouette
    extra, kept = sorted(dishes, key=lambda item: cv2.boundingRect(item)[1])
    cv2.drawContours(subject, [kept], -1, 1, cv2.FILLED)
    y, x = np.ogrid[:1024, :1024]
    stamps = (x >= 248) & (x <= 657) & (y >= 166) & (y <= 402)
    occupied = stamps | (cv2.dilate(subject, ellipse(27)) != 0)
    present = placed > 0.018
    if np.any(present & occupied) or not 0.66 <= placed.sum() / matte.sum() <= 0.77:
        return rgb, {"status": "no_safe_second_scissors_position", "before": before}
    active = np.zeros_like(subject)
    cv2.drawContours(active, [extra], -1, 1, cv2.FILLED)
    if np.any((active != 0) & occupied):
        return rgb, {"status": "dish_touches_protected_object", "before": before}
    shadow_seed = np.zeros_like(active)
    shadow_seed[19:, :-19] = active[:-19, 19:]
    distance = cv2.distanceTransform(1 - shadow_seed, cv2.DIST_L2, 5)
    direct = cv2.distanceTransform(1 - active, cv2.DIST_L2, 5)
    alpha = np.maximum(np.clip((107 - distance) / 69, 0, 1), np.clip((33 - direct) / 19, 0, 1))
    alpha *= np.clip(cv2.distanceTransform(np.uint8(~occupied), cv2.DIST_L2, 5) / 16, 0, 1)
    remove = alpha > 0
    edit_y, edit_x = np.nonzero(remove)
    grid = np.zeros(active.shape, dtype=bool)
    grid[::5, ::5] = True
    near = grid & ~occupied & (direct > 37) & (direct < 177) & (distance > 108)
    near &= ((rgb.max(axis=2) - rgb.min(axis=2)) < 32) & (rgb[..., 1] > 137) & (rgb[..., 1] < 214)
    fit_y, fit_x = np.nonzero(near)
    if fit_x.size < 430:
        return rgb, {"status": "insufficient_local_worktop_samples", "before": before}
    fit_xy = np.column_stack((np.ones(len(fit_x)), (fit_x - fit_x.mean()) / 240, (fit_y - fit_y.mean()) / 240))
    observed = rgb[near].astype(np.float32)
    fit = np.linalg.lstsq(fit_xy, observed, rcond=None)[0]
    stable = np.abs(observed - fit_xy @ fit).mean(axis=1) < 10
    if stable.sum() < 120:
        return rgb, {"status": "unstable_local_worktop_samples", "before": before}
    fit = np.linalg.lstsq(fit_xy[stable], observed[stable], rcond=None)[0]
    edit_xy = np.column_stack((np.ones(len(edit_x)), (edit_x - fit_x.mean()) / 240, (edit_y - fit_y.mean()) / 240))
    available = (x < 410) & (y > 428) & (y < 940) & ~occupied & (direct > 135)
    grain, (gx, gy) = sample_board_grain(rgb, available, remove)
    out = rgb.copy()
    stone = np.clip(edit_xy @ fit + grain[edit_y - gy, edit_x - gx], 0, 255)
    out[remove] = np.uint8(np.rint(rgb[remove] * (1 - alpha[remove, None]) + stone * alpha[remove, None]))
    if fitted_shadow is None:
        shadow = cv2.GaussianBlur(cv2.warpAffine(placed, np.float32(((1, 0, -4), (0, 1, 5))),
                                                 (1024, 1024)), (0, 0), 4)
        shadow_strength = 0.19
    shadow[(shadow < 0.013) | occupied] = 0
    altered = present | (shadow > 0)
    attenuation = (1 - shadow_strength * shadow[altered]) * (1 - placed[altered])
    out[altered] = np.uint8(np.clip(np.rint(out[altered] * attenuation[:, None] + moved[altered]), 0, 255))
    remaining_dishes, _, _ = scissors_dishes(out)
    after = [count_scissors_pivots(out), len(remaining_dishes)]
    return out, {"status": "simultaneous_count_candidate", "before": before, "after_detector": after, **contact_info,
                 "kept_object_pixels_changed": int(np.count_nonzero(np.any(out != rgb, axis=2) & occupied))}


def board_fruit_instances(rgb):
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    groups = (((hue < 14) | (hue > 165)) & (saturation > 91) & (value > 48),
              (hue > 29) & (hue < 81) & (saturation > 80) & (value > 46))
    result = []
    for group, width in zip(groups, (19, 7)):
        closed = cv2.morphologyEx(np.uint8(group), cv2.MORPH_CLOSE, ellipse(width))
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        masks = []
        for contour in contours:
            if 17000 < cv2.contourArea(contour) < 95000:
                mask = np.zeros(group.shape, dtype=np.uint8)
                cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
                masks.append(mask)
        result.append(masks)
    return result


def replay_black_pear_tone(rgb):
    """Isolate black tone mapping on a fixed, existing green fruit mask."""
    _, pears = board_fruit_instances(rgb)
    if len(pears) != 3:
        return rgb, {"status": "no_verified_green_mask"}
    source = max(pears, key=lambda mask: cv2.boundingRect(mask)[0])
    distance = cv2.distanceTransform(1 - source, cv2.DIST_L2, 5)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    green_edge = (lab[..., 1] <= 124) & (lab[..., 2] >= 140) & (distance < 26)
    selected = (source != 0) | green_edge
    other = np.maximum.reduce([mask for mask in pears if mask is not source])
    selected &= other == 0
    recolored, info = recolor_instance(rgb, selected, "黑色")
    return recolored, {**info, "fixed_tone_probe": True,
                       "outside_mask_changed": int(np.count_nonzero(np.any(recolored != rgb, axis=2) & ~selected))}


def replay_already_black_pen(rgb):
    labels, stats, _, pens = black_pen_instances(rgb)
    if not pens:
        return rgb, {"status": "no_verified_black_mask"}
    selected = labels == max(pens, key=lambda index: stats[index, 4])
    return recolor_instance(rgb, selected, "黑色")


def sample_board_grain(rgb, available, edit):
    """Synthesize the local grain from overlapping clean, unmirrored board crops."""
    size = 76
    score = cv2.boxFilter(available.astype(np.float32), -1, (size, size))
    score[:82] = score[-82:] = 0
    score[:, :82] = score[:, -82:] = 0
    candidates = np.argwhere(score[::12, ::12] >= 0.985) * 12
    left, top, width, height = cv2.boundingRect(np.uint8(edit))
    if not len(candidates):
        return np.zeros((height, width, 3), dtype=np.float32), (left, top)
    rng = np.random.default_rng(41073)
    patches = []
    for index in rng.choice(len(candidates), min(18, len(candidates)), replace=False):
        cy, cx = candidates[index]
        patch = rgb[cy - size // 2:cy + size // 2, cx - size // 2:cx + size // 2].astype(np.float32)
        patches.append(patch - cv2.GaussianBlur(patch, (0, 0), 5.2))
    ramp = np.hanning(size + 2)[1:-1].astype(np.float32)
    weight = (ramp[:, None] * ramp[None, :])[..., None]
    merged = np.zeros((height + 2 * size, width + 2 * size, 3), dtype=np.float32)
    norm = np.zeros((height + 2 * size, width + 2 * size, 1), dtype=np.float32)
    stride = size // 2
    for y in range(0, height + stride, stride):
        for x in range(0, width + stride, stride):
            patch = patches[rng.integers(len(patches))]
            merged[y:y + size, x:x + size] += patch * weight
            norm[y:y + size, x:x + size] += weight
    band = np.s_[stride:stride + height, stride:stride + width]
    return merged[band] / np.maximum(norm[band], 1e-5), (left, top)


def retained_board_shadows(rgb, all_objects, removed, valid, ambient):
    """Fit the visible shade of each fruit, then omit the removed fruit's contribution."""
    parts = []
    for mask in all_objects:
        small = cv2.resize(mask.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
        near = cv2.warpAffine(small, np.float32(((1, 0, -3), (0, 1, 9))), (256, 256))
        far = cv2.warpAffine(small, np.float32(((1, 0, -9), (0, 1, 18))), (256, 256))
        parts.extend((cv2.GaussianBlur(near, (0, 0), 7), cv2.GaussianBlur(far, (0, 0), 14)))
    y, x = np.nonzero(valid)
    features = np.column_stack([part[y // 4, x // 4] for part in parts])
    dark = np.clip(ambient - rgb[valid].mean(axis=1), 0, 78)
    if len(y) < 500 or np.max(features) < 0.04:
        return np.zeros((256, 256), dtype=np.float32)
    shrinkage = np.eye(features.shape[1], dtype=np.float32) * 1.8
    coeff = np.maximum(np.linalg.solve(features.T @ features + shrinkage, features.T @ dark), 0)
    coeff[2 * removed:2 * removed + 2] = 0
    shade = np.tensordot(coeff, np.asarray(parts), axes=1)
    return np.clip(shade, 0, 61).astype(np.float32)


def repair_board_apple(rgb):
    """Remove one excess red apple while retaining the green pear group."""
    apples, pears = board_fruit_instances(rgb)
    before = [len(apples), len(pears)]
    if before != [3, 3]:
        return rgb, {"status": "unconfirmed_color_group_counts", "before": before}
    y, x = np.ogrid[:1024, :1024]
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    border = (x < 10) | (x > 998) | (y < 75) | (y > 931)
    slot = (x < 154) & (y > 300) & (y < 700) & (chroma < 34) & (rgb.max(axis=2) < 195)
    slot = cv2.morphologyEx(np.uint8(slot), cv2.MORPH_CLOSE, ellipse(17))
    slots, _ = cv2.findContours(slot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    slots = [item for item in slots if 5000 < cv2.contourArea(item) < 22000
             and cv2.boundingRect(item)[3] > 2.3 * cv2.boundingRect(item)[2]]
    if len(slots) != 1:
        return rgb, {"status": "unconfirmed_board_handle", "before": before}
    core_handle = np.zeros((1024, 1024), dtype=np.uint8)
    cv2.drawContours(core_handle, slots, -1, 1, cv2.FILLED)
    bevel = cv2.dilate(core_handle, ellipse(29)) != 0
    apple_union = np.maximum.reduce(apples)
    hue = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 0]
    reddish = (cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1] >= 132) & ((hue <= 13) | (hue >= 162))
    apple_edge = (cv2.dilate(apple_union, ellipse(27)) != 0) & reddish
    handle = (core_handle != 0) | (bevel & (np.maximum.reduce(apples + pears) == 0) & ~apple_edge)
    cutouts = []
    for index, fruit in enumerate(apples):
        others = np.maximum.reduce(pears + [apple for i, apple in enumerate(apples) if i != index])
        clear = cv2.distanceTransform(1 - others, cv2.DIST_L2, 5)
        inside = fruit != 0
        if np.any((border | handle) & inside):
            continue
        cutouts.append((np.min(clear[inside]), index, others))
    if not cutouts:
        return rgb, {"status": "no_apple_clear_of_board_boundary", "before": before}
    _, chosen, other = max(cutouts, key=lambda item: item[0])
    active = apples[chosen]
    distance = cv2.distanceTransform(1 - active, cv2.DIST_L2, 5)
    shadow_source = np.zeros_like(active)
    shadow_source[41:, 14:] = active[:-41, :-14]
    shadow_dist = cv2.distanceTransform(1 - shadow_source, cv2.DIST_L2, 5)
    protected = border | handle | (cv2.dilate(other, ellipse(29)) != 0)
    alpha = np.maximum(np.clip((47 - distance) / 35, 0, 1), np.clip((89 - shadow_dist) / 68, 0, 1))
    if np.count_nonzero(protected & (active != 0)) > 0:
        return rgb, {"status": "target_touches_protected_boundary", "before": before}
    from_protected = cv2.distanceTransform(np.uint8(~protected), cv2.DIST_L2, 5)
    alpha *= np.clip(from_protected / 13, 0, 1)
    red_fringe = (distance < 13) & reddish
    alpha[((active != 0) | red_fringe) & ~protected] = 1
    # Fit the board color from a narrow ring beyond the cast shadow.
    grid = np.zeros(active.shape, dtype=bool)
    grid[::6, ::6] = True
    good = grid & ~protected & (distance < 204) & (shadow_dist > 95) & (distance > 52)
    good &= (chroma < 88) & (rgb[..., 0] > 174) & (rgb[..., 1] > 138)
    iy, ix = np.nonzero(good)
    if len(ix) < 400:
        return rgb, {"status": "insufficient_board_samples", "before": before}
    def terms(xx, yy):
        xx = (xx - ix.mean()) / 250
        yy = (yy - iy.mean()) / 250
        return np.column_stack((np.ones_like(xx), xx, yy))
    design = terms(ix, iy)
    sampled = rgb[good].astype(np.float32)
    fit = np.linalg.lstsq(design, sampled, rcond=None)[0]
    residual = np.abs(sampled - design @ fit).mean(axis=1)
    stable = residual < np.percentile(residual, 85)
    fit = np.linalg.lstsq(design[stable], sampled[stable], rcond=None)[0]
    center_color = np.median(sampled[stable], axis=0)
    shadow_band = (~protected) & (shadow_dist < 166) & (distance < 188) & (chroma < 101)
    sy, sx = np.nonzero(shadow_band)
    background_luma = np.mean(terms(sx, sy) @ fit, axis=1)
    observed_luma = cv2.GaussianBlur(rgb.mean(axis=2).astype(np.float32), (0, 0), 3.3)[shadow_band]
    samples = grid & ~protected & (chroma < 92) & (rgb[..., 1] > 109) & (distance < 470)
    fit_y, fit_x = np.nonzero(samples)
    fit_luma = (terms(fit_x, fit_y) @ fit).mean(axis=1)
    small_shade = retained_board_shadows(rgb, apples + pears, chosen, samples, fit_luma)
    shade = cv2.resize(small_shade, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    depth = np.clip((background_luma - shade[shadow_band] - observed_luma - 3) / 21, 0, 1)
    edge_fade = np.clip((166 - shadow_dist[shadow_band]) / 78, 0, 1)
    near_kept = np.clip(from_protected[shadow_band] / 29, 0, 1)
    alpha[shadow_band] = np.maximum(alpha[shadow_band], depth * edge_fade * near_kept)
    changed = alpha > 0
    ry, rx = np.nonzero(changed)
    blend = alpha[changed, None]
    restored = np.clip(terms(rx, ry) @ fit, center_color - 15, center_color + 15)
    restored *= 1 - shade[changed, None] / np.maximum(restored.mean(axis=1, keepdims=True), 1)
    valid_texture = (~protected & (distance > 146) & (shadow_dist > 174)
                     & (chroma < 74) & (rgb[..., 0] > 180) & (rgb[..., 1] > 150))
    grain, (left, top) = sample_board_grain(rgb, valid_texture, changed)
    restored += grain[ry - top, rx - left]
    restored = np.clip(restored, 0, 255)
    result = rgb.copy()
    result[changed] = np.uint8(np.rint(rgb[changed] * (1 - blend) + restored * blend))
    after = [len(group) for group in board_fruit_instances(result)]
    if after != [2, 3]:
        return rgb, {"status": "mixed_fruit_count_verification_failed", "before": before, "after": after}
    return result, {"status": "repaired_mixed_fruit_candidate", "before": before, "after": after,
                    "protected_pixels_changed": int(np.count_nonzero(np.any(rgb != result, axis=2) & protected))}


def printed_card_mask(rgb):
    """Protect the visible left edge and face of an upright printed card."""
    small = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    y, x = np.ogrid[:512, :512]
    ink = (small.max(axis=2) < 78) & (small.max(axis=2) - small.min(axis=2) < 37)
    ink &= (x > 132) & (x < 334) & (y > 155) & (y < 318)
    ix, iy, iw, ih = cv2.boundingRect(np.uint8(ink))
    if iw < 78 or ih < 30 or ink.sum() < 600:
        return None
    edges = cv2.Canny(gray, 12, 40)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 38, minLineLength=57, maxLineGap=12)
    if lines is None:
        return None
    verticals, upper, lower = [], [], []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        line_left, line_right = sorted((int(x1), int(x2)))
        line_top, line_bottom = sorted((int(y1), int(y2)))
        if 24 < ix - line_left < 99 and line_right - line_left < 13:
            if line_top <= iy + 13 and line_bottom > iy + min(16, ih // 5):
                verticals.append((line_bottom - line_top, (x1, y1, x2, y2)))
        if line_right - line_left < 60 or line_bottom - line_top > 6:
            continue
        if line_left > ix + iw // 2 or line_right < ix + min(32, iw // 4):
            continue
        if 23 <= iy - line_top <= 90:
            upper.append((line_right - line_left, (x1, y1, x2, y2)))
        if 9 <= line_bottom - (iy + ih) <= 78 and 12 <= ix - line_left <= 100:
            lower.append((line_right - line_left, (x1, y1, x2, y2)))
    if not upper or not lower:
        return None
    _, (tx1, ty1, tx2, ty2) = max(upper, key=lambda item: min(item[1][1], item[1][3]))
    _, (bx1, by1, bx2, by2) = max(lower, key=lambda item: item[0])
    top, bottom = (ty1 + ty2) / 2, (by1 + by2) / 2
    upper_x = lower_x = min(bx1, bx2)
    nearby = [item for item in verticals if abs(min(item[1][0], item[1][2]) - lower_x) < 11]
    if nearby:
        _, (vx1, vy1, vx2, vy2) = max(nearby, key=lambda item: item[0])
        line_at_top = vx1 + (top - vy1) * (vx2 - vx1) / (vy2 - vy1)
        line_at_bottom = vx1 + (bottom - vy1) * (vx2 - vx1) / (vy2 - vy1)
        if abs(line_at_bottom - lower_x) < 6 and abs(line_at_top - lower_x) < 8:
            upper_x, lower_x = line_at_top, line_at_bottom
    if min(upper_x, lower_x) < 35 or max(upper_x, lower_x) > ix - 9:
        return None
    if abs(tx2 - tx1) > 0 and abs(ty2 - ty1) <= 3:
        top = ty1 + (upper_x - tx1) * (ty2 - ty1) / (tx2 - tx1)
    quad = 2 * np.array(((upper_x, top), (511, top),
                         (511, bottom), (lower_x, bottom)))
    mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 1)
    # Refine the two visible paper edges directly on the source. The fitted
    # polygon gives the search range, while the paper color resolves its edge.
    yy, xx = np.ogrid[:1024, :1024]
    predicted_left = 2 * (upper_x + (lower_x - upper_x) * (yy / 2 - top) / (bottom - top))
    predicted_left = np.rint(predicted_left).astype(np.int32).clip(20, 980)
    row_ref = np.median(rgb[yy, predicted_left + np.arange(14, 29)], axis=1)[:, None, :]
    col_ref = np.median(rgb[round(2 * top) + 14:round(2 * top) + 24], axis=0)
    rgb_float = rgb.astype(np.float32)
    left_delta = np.abs(rgb_float - row_ref).mean(axis=2)
    top_delta = np.abs(rgb_float - col_ref).mean(axis=2)
    near_left = (np.abs(xx - predicted_left) <= 13) & (yy >= 2 * top) & (yy <= 2 * bottom)
    near_top = (np.abs(yy - 2 * top) <= 8) & (xx >= predicted_left)
    mask[near_left] = left_delta[near_left] < 5
    mask[near_top] = top_delta[near_top] < 5
    outside_face = (yy < 2 * top - 8) | (yy > 2 * bottom + 2) | (xx < predicted_left - 13)
    mask[outside_face] = 0
    return mask != 0


def studio_background(rgb, active, card):
    """Fit the neutral tabletop from clear pixels around the erased foreground."""
    y, x = np.ogrid[:1024, :1024]
    bx, by, bw, bh = cv2.boundingRect(active)
    grid_x = x[:, ::8] / 1024
    grid_y = y[::8] / 1024
    values = rgb[::8, ::8].astype(np.float32)
    neutral = values.max(axis=2) - values.min(axis=2) < 26
    clear = neutral & (grid_x < 0.57) & ~card[::8, ::8]
    clear &= ((grid_y < (by - 35) / 1024) | (grid_y > (by + bh + 158) / 1024))
    if clear.sum() < 850:
        return None
    rows, cols = np.nonzero(clear)
    xx, yy = cols / 128, rows / 128
    terms = np.column_stack((np.ones_like(xx), xx, yy, xx * yy, xx**2, yy**2, yy**3))
    observed = values[clear]
    weights = np.ones(len(observed))
    for _ in range(3):
        fit = np.linalg.lstsq(terms * weights[:, None], observed * weights[:, None], rcond=None)[0]
        deviation = np.abs(observed - terms @ fit).mean(axis=1)
        weights = np.minimum(1, 10 / np.maximum(deviation, 1))
    xx, yy = x / 1024, y / 1024
    color = (fit[0] + xx[..., None] * fit[1] + yy[..., None] * fit[2]
             + (xx * yy)[..., None] * fit[3] + (xx**2)[..., None] * fit[4]
             + (yy**2)[..., None] * fit[5] + (yy**3)[..., None] * fit[6])
    return np.clip(color, 0, 255).astype(np.float32)


def remove_left_of_printed_card(rgb, requested_color):
    """Test removal of a detached wrong-side duplicate under a fixed card prompt."""
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    tone = ((hue < 13) | (hue > 165)) if requested_color == "red" else ((hue >= 87) & (hue < 145))
    color = np.uint8(tone & (saturation > (100 if requested_color == "red" else 80)) & (value > 40))
    color = cv2.morphologyEx(color, cv2.MORPH_CLOSE, ellipse(9))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(color)
    targets = [i for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
               if 20000 <= area <= 98000 and 25 < x < 300 and x + w < 480 and 95 <= y <= 300]
    if len(targets) != 1:
        return rgb, {"status": "no_safe_detached_wrong_side_object"}
    chosen = targets[0]
    active = np.uint8(labels == chosen)
    contours, _ = cv2.findContours(active, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(active, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    card = printed_card_mask(rgb)
    if card is None or np.count_nonzero(card & (active != 0)) > 0.06 * np.count_nonzero(active):
        return rgb, {"status": "unconfirmed_card_boundary"}
    card &= labels != chosen
    surface = studio_background(rgb, active, card)
    if surface is None:
        return rgb, {"status": "no_neutral_background"}
    other = (labels != 0) & (labels != chosen)
    protect = card | other
    distance = cv2.distanceTransform(1 - active, cv2.DIST_L2, 5)
    shadow_source = np.zeros_like(active)
    shadow_source[48:, :-20] = active[:-48, 20:]
    shadow_distance = cv2.distanceTransform(1 - shadow_source, cv2.DIST_L2, 5)
    blend = np.maximum(np.clip((85 - distance) / 46, 0, 1),
                       np.clip((133 - shadow_distance) / 72, 0, 1))
    distance_other = cv2.distanceTransform(np.uint8(~other), cv2.DIST_L2, 5)
    blend *= np.clip((distance_other - 2) / 14, 0, 1)
    blend[protect] = 0
    changed = blend > 0
    edited = rgb.copy()
    strength = blend[changed, None]
    edited[changed] = np.uint8(np.rint(rgb[changed] * (1 - strength) + surface[changed] * strength))
    return edited, {"status": "candidate_removed_wrong_side_object",
                    "changed_pixels": int(changed.sum()),
                    "protected_pixels_changed": int(np.count_nonzero(np.any(rgb != edited, axis=2) & protect))}


def measure(data, action, budget_ms):
    start = time.perf_counter()
    with Image.open(io.BytesIO(data)) as original:
        rgb = np.asarray(original.convert("RGB"))
    output, info = action(rgb)
    encoded = None
    if output is not rgb:
        with io.BytesIO() as buffer:
            Image.fromarray(output).save(buffer, "PNG", compress_level=1)
            encoded = buffer.getvalue()
            base64.b64encode(encoded)
    spent = (time.perf_counter() - start) * 1000
    return encoded, {**info, "added_ms": round(spent, 2),
                     "over_budget": spent > budget_ms if budget_ms is not None else None}


def json_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected JSON value {type(value)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=("tomatoes", "cups", "mixed", "cup-overlap", "auto-overlap", "rim-lock",
                                           "poster-colon", "pen-gap", "board-fruit", "black-color", "scissors-dish"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).parent
    old = root / "results-2026-12-05-object-repair"
    counts = json.loads((root / "results-2026-12-04/count-holdout/dmd2/holdout-count-rows.json").read_text(encoding="utf-8"))
    cups = json.loads((old / "object-repair-summary.json").read_text(encoding="utf-8"))["host_95"]
    cases = []
    if args.only in (None, "tomatoes"):
        cases += [(old / "independent-count-cohort" / row["first"]["image"], row["first"]["latency_ms"], repair_tomatoes)
                  for row in counts if row["case"] == "single-05"]
    if args.only in (None, "cups"):
        cases += [(old / "color-inputs" / row["file"], row["baseline_ms"], repair_cup_scene)
                  for row in cups if row["category"] == "cup-color"]
    if args.only in (None, "mixed"):
        archive = root / "results-2026-12-05-duplicate-print/fullsize/r0-result"
        for item, color in (("text-57", "red"), ("text-58", "blue")):
            action = partial(remove_left_of_printed_card, requested_color=color)
            cases += [(path, None, action) for path in sorted(archive.glob(f"r0-{item}-*.png"))]
    if args.only == "cup-overlap":
        cases += [(old / "color-inputs" / row["file"], row["baseline_ms"], replay_known_cup_occlusion)
                  for row in cups if row["category"] == "cup-color" and row["seed"] == 8129]
    if args.only in ("auto-overlap", "rim-lock"):
        action = partial(repair_automatic_cup_occlusion, lock_rim=args.only == "rim-lock")
        cases += [(old / "color-inputs" / row["file"], row["baseline_ms"], action)
                  for row in cups if row["category"] == "cup-color"]
    if args.only == "poster-colon":
        archive = root / "results-2026-12-05-prompt-preservation"
        pairs = json.loads((archive / "review-pairs.json").read_text(encoding="utf-8"))
        cases += [(archive / "eager" / arm["image"], arm["generation_and_render_ms"], repair_poster_colon)
                  for row in pairs for arm in row["arms"].values()
                  if arm["image"] in {"r0-004.png", "r0-007.png", "r0-029.png", "r0-030.png"}]
    if args.only == "pen-gap":
        archive = root / "results-2026-12-05-prompt-preservation"
        pairs = json.loads((archive / "review-pairs.json").read_text(encoding="utf-8"))
        cases += [(archive / "eager" / arm["image"], arm["generation_and_render_ms"], repair_missing_black_pen)
                  for row in pairs for arm in row["arms"].values()
                  if arm["image"] in {"r0-012.png", "r0-014.png"}]
    if args.only == "board-fruit":
        cases += [(old / "count-inputs" / row["first"]["image"], row["first"]["latency_ms"], repair_board_apple)
                  for row in counts if row["first"]["image"] == "mixed-21-8129-first.png"]
    if args.only == "black-color":
        fruit = old / "count-inputs" / "mixed-21-8129-first.png"
        pen = root / "results-2026-12-05-prompt-preservation/eager/r0-012.png"
        cases += [(fruit, None, replay_black_pear_tone), (pen, None, replay_already_black_pen)]
    if args.only == "scissors-dish":
        archive = root / "results-2026-12-05-prompt-preservation"
        pairs = json.loads((archive / "review-pairs.json").read_text(encoding="utf-8"))
        cases += [(archive / "eager" / arm["image"], arm["generation_and_render_ms"], repair_scissors_and_dish)
                  for row in pairs for arm in row["arms"].values()
                  if arm["image"] in {"r0-011.png", "r0-028.png", "r0-034.png", "r0-047.png"}]
    rows = []
    sheet = Image.new("RGB", (760, 220 * len(cases)), "white")
    captions = ImageDraw.Draw(sheet)
    for index, (path, baseline, action) in enumerate(cases):
        source = path.read_bytes()
        budget = 0.5 * baseline if baseline is not None else None
        attempts = [measure(source, action, budget) for _ in range(3)]
        encoded, info = attempts[0]
        samples = [metrics["added_ms"] for _, metrics in attempts]
        row = {"file": path.name, "baseline_historical_ms": baseline, **info,
               "added_samples_ms": samples,
               "peak_replay_ratio": round(1 + max(samples) / baseline, 4) if baseline else None,
               "over_budget_repeats": sum(metrics["over_budget"] for _, metrics in attempts) if baseline else None}
        rows.append(row)
        with Image.open(io.BytesIO(source)) as image:
            sheet.paste(ImageOps.contain(image, (210, 210)), (0, 220 * index))
        if encoded is not None:
            (args.output / path.name).write_bytes(encoded)
            with Image.open(io.BytesIO(encoded)) as image:
                sheet.paste(ImageOps.contain(image, (210, 210)), (220, 220 * index))
        else:
            with Image.open(io.BytesIO(source)) as image:
                sheet.paste(ImageOps.contain(image, (210, 210)), (220, 220 * index))
        captions.text((445, 220 * index + 30), path.name, fill="black")
        captions.text((445, 220 * index + 54), str(info["status"]), fill="black")
        captions.text((445, 220 * index + 78), f"Peak local added ms: {max(samples):.2f}", fill="black")
    (args.output / "report.json").write_text(json.dumps(rows, indent=2, default=json_scalar) + "\n", encoding="utf-8")
    sheet.save(args.output / "comparison.jpg", quality=92)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
