"""Locate a near-rectangular blank label and render text without painting over its surface."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Label:
    quad: np.ndarray
    score: float


def ordered(points):
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).ravel()
    return points[[sums.argmin(), differences.argmin(), sums.argmax(), differences.argmax()]]


def rectified_dimensions(quad):
    top, right, bottom, left = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    return (round(min(top, bottom)), round(min(left, right)))


def convex_mask(shape, quad):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    return mask


def rect_points(width, height):
    return np.float32(((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)))


def polygon_candidates(edges, light):
    kernel = np.ones((5, 5), dtype=np.uint8)
    masks = [cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)]
    for level in (148, 176, 199, 217, 234):
        mask = cv2.inRange(light, level, 255)
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel))
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            if not 0.045 * mask.size <= cv2.contourArea(contour) <= 0.64 * mask.size:
                continue
            perimeter = cv2.arcLength(contour, True)
            for tolerance in (0.012, 0.025):
                points = cv2.approxPolyDP(contour, tolerance * perimeter, True)
                if len(points) == 4 and cv2.isContourConvex(points):
                    yield ordered(points)


def edge_support(quad, edges):
    height, width = edges.shape
    sample = np.linspace(0.09, 0.91, 36, dtype=np.float32).reshape(-1, 1)
    sides = []
    for start, stop in zip(quad, np.roll(quad, -1, axis=0)):
        p = np.rint(start + sample * (stop - start)).astype(np.int32)
        sides.append(np.mean(edges[p[:, 1].clip(0, height - 1), p[:, 0].clip(0, width - 1)] != 0))
    return np.asarray(sides)


def evaluate_geometry(quad, lab, near_edge):
    height, width = near_edge.shape
    if np.unique(quad, axis=0).shape[0] != 4:
        return None
    if np.any(quad < 8) or np.any(quad >= np.array((width - 8, height - 8))):
        return None
    label_w, label_h = rectified_dimensions(quad)
    if label_w < 0.24 * width or label_h < 0.17 * height:
        return None
    if not 0.58 <= label_w / label_h <= 3.5:
        return None
    edge_vectors = quad - np.roll(quad, -1, axis=0)
    unit = edge_vectors / np.linalg.norm(edge_vectors, axis=1, keepdims=True)
    if abs((unit * np.roll(unit, -1, axis=0)).sum(axis=1)).max() > 0.46:
        return None
    shift = np.linalg.norm((quad.mean(axis=0) - (width / 2, height / 2)) / (width, height))
    if shift > 0.23:
        return None
    side = edge_support(quad, near_edge)
    if side.min() < 0.39 or side.mean() < 0.66:
        return None
    transform = cv2.getPerspectiveTransform(quad, rect_points(112, 88))
    surface = cv2.warpPerspective(lab, transform, (112, 88))[9:-9, 11:-11]
    luminance = surface[..., 0]
    color = np.median(surface.reshape(-1, 3), axis=0)
    # Reject a textured or already printed face, as well as dark or highly saturated panels.
    range_l = np.percentile(luminance, 90) - np.percentile(luminance, 10)
    texture = cv2.absdiff(luminance, cv2.GaussianBlur(luminance, (9, 9), 0))
    chroma = np.linalg.norm(color[1:] - 128)
    if color[0] < 145 or chroma > 44 or range_l > 29 or np.mean(texture > 9) > 0.035:
        return None
    area = cv2.contourArea(quad) / (width * height)
    return float(side.mean() + 0.45 * side.min() + color[0] / 290
                 - 2.8 * shift - abs(area - 0.18) - chroma / 160 - range_l / 135)


def locate_label(rgb):
    height, width = rgb.shape[:2]
    scale = min(1, 512 / max(height, width))
    working = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(working, cv2.COLOR_RGB2LAB)
    gray = cv2.GaussianBlur(cv2.cvtColor(working, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    for low, high in ((20, 56), (6, 18)):
        edges = cv2.Canny(gray, low, high)
        near_edge = cv2.dilate(edges, np.ones((7, 7), dtype=np.uint8))
        candidates = []
        seen = set()
        for quad in polygon_candidates(edges, lab[..., 0]):
            signature = tuple(np.rint(quad).astype(np.int32).flat)
            if signature in seen:
                continue
            seen.add(signature)
            score = evaluate_geometry(quad, lab, near_edge)
            if score is not None:
                candidates.append(Label(quad, score))
        if candidates:
            break
    if not candidates:
        return None
    best = max(candidates, key=lambda candidate: candidate.score)
    best_area = cv2.contourArea(best.quad)
    for candidate in candidates:
        if candidate.score < best.score - 0.08:
            continue
        overlap, _ = cv2.intersectConvexConvex(best.quad, candidate.quad)
        if overlap < 0.45 * min(best_area, cv2.contourArea(candidate.quad)):
            return None
    return Label(best.quad / scale, best.score)


def glyph_image(lines, size, font_file):
    width, height = size
    border_x, border_y = round(width * 0.095), round(height * 0.12)
    available_w, available_h = width - 2 * border_x, height - 2 * border_y
    if len(lines) not in range(2, 7) or any(not line.strip() or "\n" in line for line in lines):
        raise ValueError("Expected 2 to 6 nonempty single-line text strings")
    tile = Image.new("L", size)
    draw = ImageDraw.Draw(tile)
    spacing = round(available_h / (len(lines) * 6))
    cap = min(80, round(available_h / len(lines)))
    for base in range(cap, 20, -1):
        fonts = [ImageFont.truetype(font_file, base if i == 0 else round(base * 0.77))
                 for i in range(len(lines))]
        bounds = [draw.textbbox((0, 0), line, font=font) for line, font in zip(lines, fonts)]
        widths = [r - l for l, _, r, _ in bounds]
        heights = [b - t for _, t, _, b in bounds]
        total = sum(heights) + (len(lines) - 1) * spacing
        if max(widths) > available_w or total > available_h:
            continue
        y = (height - total) // 2
        for line, font, (left, top, _, _), w, h in zip(lines, fonts, bounds, widths, heights):
            draw.text(((width - w) // 2 - left, y - top), line, font=font, fill=255)
            y += h + spacing
        return np.asarray(tile), tuple(font.size for font in fonts)
    return None, ()


def render_in_label(rgb, label, lines, font_file):
    """Return PNG-ready RGB pixels and a geometric verification record, or reject."""
    if label is None:
        return None, {"status": "no_reliable_label"}
    width, height = rectified_dimensions(label.quad)
    glyphs, font_sizes = glyph_image(lines, (width, height), font_file)
    details = {"quad": np.round(label.quad, 2).tolist(), "score": label.score}
    if glyphs is None:
        return None, {"status": "text_too_small", **details}
    transform = cv2.getPerspectiveTransform(rect_points(width, height), label.quad)
    alpha = cv2.warpPerspective(glyphs, transform, (rgb.shape[1], rgb.shape[0]),
                                flags=cv2.INTER_LINEAR)
    allowed = convex_mask(rgb.shape, label.quad)
    radius = max(5, round(min(width, height) * 0.035))
    safe = cv2.distanceTransform(allowed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > radius
    changed = alpha > 0
    outside = int(np.count_nonzero(changed & ~safe))
    if outside or not changed.any():
        return None, {"status": "unsafe_projection", "outside_safe_pixels": outside, **details}
    output = rgb.copy()
    weight = alpha[changed, None].astype(np.float32) / 255
    output[changed] = np.rint(rgb[changed] * (1 - weight) + np.array((24, 31, 29)) * weight).astype(np.uint8)
    return output, {"status": "rendered", "outside_safe_pixels": outside,
                    "glyph_pixels": int(changed.sum()), "font_sizes": font_sizes, **details}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--font", required=True)
    parser.add_argument("--line", action="append", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    with Image.open(args.input) as image:
        rgb = np.asarray(image.convert("RGB"))
    output, info = render_in_label(rgb, locate_label(rgb), args.line, args.font)
    if output is not None:
        Image.fromarray(output).save(args.output, format="PNG", compress_level=1)
    print(json.dumps(info, ensure_ascii=False))
    raise SystemExit(0 if output is not None else 2)
