"""Refine only uncertain pixels around a frozen part mask."""

import cv2
import numpy as np

from cup_parts import locate_parts


def refine(rgb, part_mask, old_candidates, protected, *, radius=5):
    """Return the accepted mask and three-state diagnostics. Unresolved pixels stay unchanged."""
    if radius < 1 or any(mask.shape != rgb.shape[:2] or mask.dtype != np.bool_
                         for mask in (part_mask, old_candidates, protected)):
        raise ValueError("Expected aligned boolean masks and a positive boundary radius")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    valid = part_mask & ~protected
    core = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)
    outer = cv2.dilate(valid.astype(np.uint8), kernel).astype(bool)
    uncertain = outer & (valid | old_candidates) & ~protected & ~core
    accepted = core.copy()
    if core.any() and uncertain.any():
        x, y, w, h = cv2.boundingRect((core | uncertain).astype(np.uint8))
        margin = 2 * radius
        region = np.s_[max(0, y - margin):y + h + margin,
                       max(0, x - margin):x + w + margin]
        labels = np.full(core[region].shape, cv2.GC_BGD, dtype=np.uint8)
        labels[uncertain[region]] = cv2.GC_PR_BGD
        labels[(uncertain & valid)[region]] = cv2.GC_PR_FGD
        labels[core[region]] = cv2.GC_FGD
        if np.any(labels == cv2.GC_BGD):
            bg = np.zeros((1, 65), dtype=np.float64)
            fg = np.zeros_like(bg)
            cv2.grabCut(rgb[region].copy(), labels, None, bg, fg, 1, cv2.GC_INIT_WITH_MASK)
            proposed = core.copy()
            proposed[region] |= uncertain[region] & (labels == cv2.GC_PR_FGD)
            _, connected = cv2.connectedComponents(proposed.astype(np.uint8), connectivity=8)
            accepted = proposed & np.isin(connected, np.unique(connected[core]))
    return accepted, {
        "core": core, "uncertain": uncertain, "protected": protected,
        "recovered": accepted & ~part_mask,
        "unresolved": uncertain & ~accepted,
    }


def locate_refined(rgb, part, *, protected=None):
    found, status = locate_parts(rgb)
    if found is None:
        return None, None, status
    if part not in ("body", "mouth", "rim", "handle") or not found[part].any():
        return None, None, "part_not_localized"
    locked = np.logical_or.reduce([found[name] for name in ("body", "mouth", "rim", "handle")
                                   if name != part])
    if protected is not None:
        locked |= protected
    mask, diagnostics = refine(rgb, found[part] & found["candidate"], found["candidate"], locked)
    if not mask.any():
        return None, diagnostics, "no_reliable_core"
    return mask, diagnostics, "refined"
