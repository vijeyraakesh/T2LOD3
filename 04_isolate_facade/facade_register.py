"""
facade_register.py -- GENERIC 1-DOF horizontal registration of the model-guided
facade outline to the image, with a safety gate.

Shared by register_outline.py (standalone diagnostic) and
extract_target_facade_sam3.py (--register). Both already run SAM3, so they pass
the instance masks in; this module only does the geometry.

Assumption: LoD2 gives a RELIABLE facade WIDTH/HEIGHT but an UNRELIABLE
horizontal POSITION. We keep the width fixed and estimate one horizontal shift
dx that lands BOTH outline edges on real image boundaries.

    E(x)   = norm( sum_inst |d/dx SAM3_mask| over z-band ) + w_img*norm(vgrad)
    dx*    = argmax over VALID dx of [ Emax(lx+dx)+Emax(rx+dx) - lambda*dx_m^2 ]
    VALID  = both corrected edges lie within max_res of a boundary peak.

Gate rationale: a fixed-width box is correctly placed only if BOTH edges
coincide with boundaries. If no dx satisfies that (LoD2 width wrong, e.g. a
standalone building whose base-polyline wraps its depth; or a fully-embedded
uniform terrace with no seam), we DO NOT shift -- we keep the raw outline, which
is the safe/validated fallback in exactly those cases.
"""
import numpy as np
import cv2
from scipy.ndimage import maximum_filter, gaussian_filter1d


def boundary_energy(instance_masks, img_np, y_top, y_bot, w_img=0.3, smooth=4.0):
    """1-D per-column boundary energy over the facade z-band.

    instance_masks : list of HxW bool/uint8 SAM3 instance masks.
    Returns (E, Emax) length-W float arrays (E smoothed & summed-normalized).
    """
    H, W = img_np.shape[:2]
    y_top = max(0, int(y_top)); y_bot = min(H, int(y_bot))
    E_sam = np.zeros(W, np.float64)
    for bm in instance_masks:
        m = (np.asarray(bm) > 0).astype(np.float64)
        gx = cv2.Sobel(m, cv2.CV_64F, 1, 0, ksize=3)
        E_sam += np.abs(gx)[y_top:y_bot, :].sum(axis=0)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gxi = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    E_img = np.abs(gxi)[y_top:y_bot, :].sum(axis=0)

    def norm(v):
        v = gaussian_filter1d(v, sigma=smooth)
        return v / (v.max() + 1e-9)

    E = norm(E_sam) + w_img * norm(E_img)
    return E, E  # Emax computed by caller via edge_win


def estimate_shift(E, lx, rx, ppm=40.0, range_m=10.0, lam=0.008,
                   max_res_m=2.5, edge_win=9, peak_thresh=0.4):
    """Estimate the gated horizontal shift. Returns a dict:
        dx_px, dx_m, applied(bool), confidence('high'/'low'),
        res_l_m, res_r_m, left_boundary, right_boundary, reason
    dx is applied only if BOTH corrected edges lie within max_res_m of a
    boundary peak; otherwise dx=0 (keep raw), confidence='low'.
    """
    W = len(E)
    Emax = maximum_filter(E, size=edge_win)
    R = int(round(range_m * ppm))
    max_res = int(round(max_res_m * ppm))

    # boundary peak columns: local maxima >= threshold
    peaks = np.where((E >= peak_thresh) & (E == maximum_filter(E, size=edge_win)))[0]

    def nearest(x):
        if len(peaks) == 0:
            return None, None
        j = int(np.argmin(np.abs(peaks - x)))
        return int(peaks[j]), int(peaks[j] - x)

    best_valid = None      # (score, dx)
    best_any = None
    for dx in range(-R, R + 1):
        li, ri = lx + dx, rx + dx
        if li < 0 or ri >= W:
            continue
        dx_m = dx / ppm
        score = Emax[li] + Emax[ri] - lam * dx_m * dx_m
        if best_any is None or score > best_any[0]:
            best_any = (score, dx)
        _, dl = nearest(li)
        _, dr = nearest(ri)
        if dl is not None and abs(dl) <= max_res and abs(dr) <= max_res:
            if best_valid is None or score > best_valid[0]:
                best_valid = (score, dx)

    if best_valid is not None:
        dx = best_valid[1]
        applied, conf = True, "high"
        reason = "both edges anchored to boundaries"
    else:
        dx = 0
        applied, conf = False, "low"
        reason = ("no shift lands both edges on boundaries "
                  "(width mismatch / cue-less terrace) -> kept raw outline")

    lp, dl = nearest(lx + dx)
    rp, dr = nearest(rx + dx)
    return {
        "dx_px": int(dx), "dx_m": dx / ppm,
        "applied": applied, "confidence": conf, "reason": reason,
        "res_l_m": None if dl is None else dl / ppm,
        "res_r_m": None if dr is None else dr / ppm,
        "left_boundary": lp, "right_boundary": rp,
        "best_any_dx_m": None if best_any is None else best_any[1] / ppm,
    }
