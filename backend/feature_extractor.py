"""Task 03: Palm Feature Identification & Neon Keypoint Visualization using YOLOv11-Pose & OpenCV."""

import math
import cv2
import numpy as np
from ultralytics import YOLO
from backend.config import MODEL_PATH
from backend.image_processor import encode_image_base64

# Singleton YOLO Pose model instance
_YOLO_MODEL: YOLO | None = None

# BGR Colors matching the user's reference screenshots:
# Life Line: Glowing Emerald Green
# Head Line: Glowing Electric Cyan/Blue
# Heart Line: Glowing Coral/Pink-Orange
# Fate Line: Glowing Violet/Gold
LINE_STYLES = {
    "life": {
        "name_en": "Life Line",
        "name_si": "ජීවන රේඛාව (Life Line)",
        "color_bgr": (130, 245, 40),       # Bright Emerald Green in BGR
        "glow_bgr": (90, 200, 20),
        "hex": "#28F582",
        "traditional_domain_en": "Vitality, physical resilience, life energy, and grounded stability",
        "traditional_domain_si": "ජීව ශක්තිය, ශාරීරික යෝග්‍යතාවය සහ ජීවන ගමනේ ස්ථාවරත්වය",
    },
    "head": {
        "name_en": "Head Line",
        "name_si": "ශීර්ෂ රේඛාව (Head Line)",
        "color_bgr": (250, 210, 45),       # Electric Cyan-Blue in BGR
        "glow_bgr": (220, 150, 20),
        "hex": "#2DD2FA",
        "traditional_domain_en": "Intellectual style, analytical focus, decision-making, and imagination",
        "traditional_domain_si": "බුද්ධිමය හැකියාව, සිතීමේ රටාව, තීරණ ගැනීම සහ නිර්මාණශීලීත්වය",
    },
    "heart": {
        "name_en": "Heart Line",
        "name_si": "හෘද රේඛාව (Heart Line)",
        "color_bgr": (125, 130, 255),      # Coral Pink-Salmon in BGR
        "glow_bgr": (95, 95, 225),
        "hex": "#FF827D",
        "traditional_domain_en": "Emotional expression, empathy, interpersonal bonds, and affection",
        "traditional_domain_si": "හැඟීම් ප්‍රකාශනය, ආදරය, සබඳතා සහ සංවේදී බව",
    },
    "fate": {
        "name_en": "Fate Line",
        "name_si": "දෛව රේඛාව (Fate Line)",
        "color_bgr": (255, 130, 195),      # Glowing Violet-Gold in BGR
        "glow_bgr": (210, 85, 155),
        "hex": "#C382FF",
        "traditional_domain_en": "Career trajectory, personal purpose, adaptability, and external milestones",
        "traditional_domain_si": "වෘත්තීය ගමන්මග, අරමුණු සහ ජීවිතයේ විශේෂ හැරවුම් ලක්ෂ්‍යයන්",
    },
}


def get_yolo_model() -> YOLO:
    """Loads `palm_yolo_best.pt` once and caches it in memory."""
    global _YOLO_MODEL
    if _YOLO_MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"YOLO model not found at {MODEL_PATH}")
        _YOLO_MODEL = YOLO(str(MODEL_PATH))
    return _YOLO_MODEL


def _interpolate_smooth_curve(pts: np.ndarray, num_samples: int = 80) -> np.ndarray:
    """Generates a smooth Catmull-Rom / polynomial spline curve through keypoint coordinates."""
    if len(pts) < 2:
        return pts.astype(np.int32)
    if len(pts) == 2:
        t = np.linspace(0, 1, num_samples)[:, None]
        curve = (1 - t) * pts[0] + t * pts[1]
        return curve.astype(np.int32)

    # Parameterize by cumulative chord length
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    # Remove duplicate points
    valid_mask = np.concatenate(([True], seg_lengths > 1.5))
    pts = pts[valid_mask]
    if len(pts) < 2:
        return pts.astype(np.int32)

    diffs = np.diff(pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_dist = np.concatenate(([0.0], np.cumsum(seg_lengths)))
    total_len = cum_dist[-1]
    if total_len < 2.0:
        return pts.astype(np.int32)

    t_nodes = cum_dist / total_len
    t_Dense = np.linspace(0.0, 1.0, num_samples)

    # Fit degree-3 polynomial (or degree-2 if few points) for smooth anatomical curve
    deg = min(3, len(pts) - 1)
    poly_x = np.poly1d(np.polyfit(t_nodes, pts[:, 0], deg))
    poly_y = np.poly1d(np.polyfit(t_nodes, pts[:, 1], deg))

    # Blend 70% polynomial fit with 30% piecewise linear to stay faithful to keypoints while smoothing jitter
    lin_x = np.interp(t_Dense, t_nodes, pts[:, 0])
    lin_y = np.interp(t_Dense, t_nodes, pts[:, 1])
    smooth_x = 0.72 * poly_x(t_Dense) + 0.28 * lin_x
    smooth_y = 0.72 * poly_y(t_Dense) + 0.28 * lin_y

    return np.column_stack((smooth_x, smooth_y)).astype(np.int32)


def _draw_glowing_neon_line(
    canvas: np.ndarray,
    pts: np.ndarray,
    color_bgr: tuple[int, int, int],
    glow_bgr: tuple[int, int, int],
    is_uncertain: bool = False,
) -> None:
    """Draws a multi-layered glowing neon palm line matching the reference mobile app UI."""
    if len(pts) < 2:
        return
    curve = _interpolate_smooth_curve(pts, num_samples=90)
    poly = curve.reshape((-1, 1, 2))

    # Layer 1: Wide outer atmospheric glow
    overlay_outer = canvas.copy()
    cv2.polylines(overlay_outer, [poly], isClosed=False, color=glow_bgr, thickness=16, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay_outer, 0.22 if not is_uncertain else 0.14, canvas, 0.78 if not is_uncertain else 0.86, 0, canvas)

    # Layer 2: Medium neon halo
    overlay_mid = canvas.copy()
    cv2.polylines(overlay_mid, [poly], isClosed=False, color=color_bgr, thickness=9, lineType=cv2.LINE_AA)
    cv2.addWeighted(overlay_mid, 0.42 if not is_uncertain else 0.25, canvas, 0.58 if not is_uncertain else 0.75, 0, canvas)

    # Layer 3: Crisp bright core line
    if is_uncertain:
        # Dashed/dotted core for uncertain detections to visually distinguish certainty
        for i in range(0, len(curve) - 1, 3):
            p1 = tuple(curve[i])
            p2 = tuple(curve[min(i + 1, len(curve) - 1)])
            cv2.line(canvas, p1, p2, color_bgr, thickness=3, lineType=cv2.LINE_AA)
    else:
        cv2.polylines(canvas, [poly], isClosed=False, color=color_bgr, thickness=4, lineType=cv2.LINE_AA)
        # Subtle white-tinted highlight core
        bright_core = tuple(min(255, int(c * 0.65 + 90)) for c in color_bgr)
        cv2.polylines(canvas, [poly], isClosed=False, color=bright_core, thickness=1, lineType=cv2.LINE_AA)

    # Glowing endpoint nodes (matching reference screenshot)
    for ep in (curve[0], curve[-1]):
        ep_pt = (int(ep[0]), int(ep[1]))
        halo = canvas.copy()
        cv2.circle(halo, ep_pt, 9, color_bgr, -1, lineType=cv2.LINE_AA)
        cv2.addWeighted(halo, 0.45, canvas, 0.55, 0, canvas)
        cv2.circle(canvas, ep_pt, 5, color_bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, ep_pt, 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)


def _draw_scanner_hud_frame(canvas: np.ndarray) -> None:
    """Draws the rounded scanner frame, purple corner brackets, and laser scan beam like the reference screenshot."""
    h, w = canvas.shape[:2]
    m_x, m_y = int(w * 0.08), int(h * 0.08)
    x1, y1, x2, y2 = m_x, m_y, w - m_x, h - m_y

    # Subtle outer frame border
    frame_overlay = canvas.copy()
    cv2.rectangle(frame_overlay, (x1, y1), (x2, y2), (200, 185, 220), 1, cv2.LINE_AA)
    cv2.addWeighted(frame_overlay, 0.35, canvas, 0.65, 0, canvas)

    # Purple glowing corner brackets
    corner_len = int(min(w, h) * 0.075)
    purple_bgr = (255, 95, 135)  # Electric violet-purple in BGR
    thickness = 4
    # Top-Left
    cv2.line(canvas, (x1, y1), (x1 + corner_len, y1), purple_bgr, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + corner_len), purple_bgr, thickness, cv2.LINE_AA)
    # Top-Right
    cv2.line(canvas, (x2, y1), (x2 - corner_len, y1), purple_bgr, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + corner_len), purple_bgr, thickness, cv2.LINE_AA)
    # Bottom-Left
    cv2.line(canvas, (x1, y2), (x1 + corner_len, y2), purple_bgr, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - corner_len), purple_bgr, thickness, cv2.LINE_AA)
    # Bottom-Right
    cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), purple_bgr, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), purple_bgr, thickness, cv2.LINE_AA)

    # Horizontal purple-cyan scanning beam at ~34% height
    scan_y = int(y1 + (y2 - y1) * 0.32)
    beam_overlay = canvas.copy()
    for dy in range(-18, 2):
        alpha = max(0.0, (18 + dy) / 18.0) * 0.28
        row_y = max(y1, min(y2, scan_y + dy))
        cv2.line(beam_overlay, (x1 + 2, row_y), (x2 - 2, row_y), (255, 115, 155), 1, cv2.LINE_AA)
        cv2.addWeighted(beam_overlay, alpha, canvas, 1.0 - alpha, 0, canvas)
        beam_overlay = canvas.copy()
    cv2.line(canvas, (x1 + 2, scan_y), (x2 - 2, scan_y), (255, 195, 220), 2, cv2.LINE_AA)


def _analyze_line_geometry(
    line_key: str,
    pts: np.ndarray,
    kpt_confs: np.ndarray,
    box_conf: float,
    img_w: int,
    img_h: int,
    morph_enhanced: np.ndarray,
) -> dict:
    """Computes quantitative geometric & structural descriptors for a detected palm line."""
    diag = math.hypot(img_w, img_h)
    diffs = np.diff(pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
    arc_length_px = float(np.sum(seg_lengths))
    euclidean_span_px = float(math.hypot(pts[-1, 0] - pts[0, 0], pts[-1, 1] - pts[0, 1]))
    normalized_length_pct = round((arc_length_px / max(diag, 1.0)) * 100.0, 1)

    # Curvature index (arc-to-chord ratio & max perpendicular distance from chord)
    curvature_ratio = round(arc_length_px / max(euclidean_span_px, 1.0), 3)
    chord_vec = pts[-1] - pts[0]
    chord_len = max( float(np.linalg.norm(chord_vec)), 1.0 )
    perp_dists = [
        abs(float(np.cross(chord_vec, pt - pts[0]))) / chord_len
        for pt in pts
    ]
    max_arch_px = float(max(perp_dists)) if perp_dists else 0.0
    arch_index = round((max_arch_px / max(euclidean_span_px, 1.0)) * 100.0, 1)

    # Slope angle in degrees
    dx = float(pts[-1, 0] - pts[0, 0])
    dy = float(pts[-1, 1] - pts[0, 1])
    slope_deg = round(math.degrees(math.atan2(dy, dx)), 1)

    # Sample morphological crease depth along keypoints
    depth_samples = []
    for pt in pts:
        px = int(np.clip(pt[0], 0, img_w - 1))
        py = int(np.clip(pt[1], 0, img_h - 1))
        patch = morph_enhanced[max(0, py - 3):min(img_h, py + 4), max(0, px - 3):min(img_w, px + 4)]
        if patch.size > 0:
            depth_samples.append(float(np.percentile(patch, 80)))
    mean_crease_intensity = float(np.mean(depth_samples)) if depth_samples else 80.0

    if mean_crease_intensity >= 135:
        depth_label_en = "Deep & Prominent Crease"
        depth_label_si = "ගැඹුරු සහ ඉතා පැහැදිලි රේඛාවකි"
    elif mean_crease_intensity >= 85:
        depth_label_en = "Medium Balanced Depth"
        depth_label_si = "මධ්‍යම ප්‍රමාණයේ පැහැදිලි රේඛාවකි"
    else:
        depth_label_en = "Fine / Delicate Surface Crease"
        depth_label_si = "සියුම් මට්ටමේ රේඛාවකි"

    if normalized_length_pct >= 28.0:
        length_label_en = "Long & Extended"
        length_label_si = "දිගු විහිදීමක් සහිතයි"
    elif normalized_length_pct >= 18.0:
        length_label_en = "Moderate Standard Length"
        length_label_si = "සාමාන්‍ය දිගකින් යුක්තයි"
    else:
        length_label_en = "Compact / Short Segment"
        length_label_si = "කෙටි පරාසයක පිහිටා ඇත"

    if arch_index >= 11.5 or curvature_ratio >= 1.06:
        curve_label_en = "Gracefully Curved / Arched"
        curve_label_si = "වක්‍රාකාර (Curved) හැඩයක් ගනී"
    else:
        curve_label_en = "Relatively Straight / Direct"
        curve_label_si = "සෘජු (Straight) පිහිටීමක් ගනී"

    # Certainty classification (Task 03 & Task 04 requirement)
    if box_conf >= 0.50:
        detection_status = "detected"
        status_badge_en = "Visually Detected (High Confidence)"
        status_badge_si = "පැහැදිලිව හඳුනාගන්නා ලදී (High Confidence)"
        is_uncertain = False
    elif box_conf >= 0.18:
        detection_status = "uncertain"
        status_badge_en = "Uncertain / Faint Crease (Moderate-Low Confidence)"
        status_badge_si = "අවිනිශ්චිත / සියුම් රේඛාවකි (Low Confidence)"
        is_uncertain = True
    else:
        detection_status = "absent"
        status_badge_en = "Not Clearly Visible / Absent"
        status_badge_si = "පැහැදිලිව දක්නට නොමැත"
        is_uncertain = True

    style = LINE_STYLES[line_key]
    return {
        "line_id": line_key,
        "name_en": style["name_en"],
        "name_si": style["name_si"],
        "color_hex": style["hex"],
        "traditional_domain_en": style["traditional_domain_en"],
        "traditional_domain_si": style["traditional_domain_si"],
        "detected": True,
        "detection_status": detection_status,
        "status_badge_en": status_badge_en,
        "status_badge_si": status_badge_si,
        "is_uncertain": is_uncertain,
        "confidence": round(box_conf, 3),
        "confidence_pct": round(box_conf * 100.0, 1),
        "keypoint_mean_conf": round(float(np.mean(kpt_confs)), 3),
        "arc_length_px": round(arc_length_px, 1),
        "normalized_length_pct": normalized_length_pct,
        "length_descriptor_en": length_label_en,
        "length_descriptor_si": length_label_si,
        "curvature_ratio": curvature_ratio,
        "arch_index": arch_index,
        "curvature_descriptor_en": curve_label_en,
        "curvature_descriptor_si": curve_label_si,
        "slope_angle_deg": slope_deg,
        "crease_depth_score": round(mean_crease_intensity, 1),
        "depth_descriptor_en": depth_label_en,
        "depth_descriptor_si": depth_label_si,
        "keypoints_px": [[int(p[0]), int(p[1])] for p in pts],
        "keypoints_norm": [[round(float(p[0]) / img_w, 4), round(float(p[1]) / img_h, 4)] for p in pts],
        "observation_summary_en": (
            f"{style['name_en']} is {status_badge_en.lower()} at {box_conf*100:.1f}% confidence: "
            f"{length_label_en.lower()} ({normalized_length_pct}% of palm span), "
            f"{curve_label_en.lower()} (arch index {arch_index}), with {depth_label_en.lower()}."
        ),
        "observation_summary_si": (
            f"{style['name_si']} {box_conf*100:.1f}% විශ්වාසනීයත්වයකින් හඳුනාගන්නා ලදී: "
            f"{length_label_si} ({normalized_length_pct}%), {curve_label_si}, සහ {depth_label_si}."
        ),
    }


def _classify_palm_shape_and_creases(
    skin_mask: np.ndarray,
    largest_contour: np.ndarray | None,
    morph_enhanced: np.ndarray,
    img_w: int,
    img_h: int,
) -> dict:
    """Classifies palm geometry into traditional elemental hand types (Earth, Air, Fire, Water) and measures crease density."""
    aspect_ratio = 0.82
    solidity = 0.78
    if largest_contour is not None and len(largest_contour) >= 5:
        x, y, w, h = cv2.boundingRect(largest_contour)
        aspect_ratio = round(float(w) / max(float(h), 1.0), 3)
        area = cv2.contourArea(largest_contour)
        hull = cv2.convexHull(largest_contour)
        hull_area = max(cv2.contourArea(hull), 1.0)
        solidity = round(float(area) / float(hull_area), 3)

    # Secondary crease network density inside segmented palm
    active_region = morph_enhanced[skin_mask > 0] if np.count_nonzero(skin_mask) > 500 else morph_enhanced.ravel()
    crease_network_density = round(float(np.mean(active_region > 60)) * 100.0, 1)

    # Traditional Palmistry Hand Shape Classification based on Palm Aspect Ratio + Crease Complexity
    if aspect_ratio >= 0.86 and crease_network_density < 22.0:
        hand_type_en = "Earth Hand (Broad Square Palm & Strong Primary Creases)"
        hand_type_si = "පෘථිවි අත්ල (Earth Hand - සමචතුරස්‍රාකාර සහ ශක්තිමත් රේඛා)"
        element = "Earth"
        traits_en = "Traditionally associated with practicality, reliability, grounded resilience, and hands-on execution."
        traits_si = "ප්‍රායෝගික බව, විශ්වාසනීයත්වය, ඉවසීම සහ ස්ථාවරත්වය සංකේතවත් කරයි."
    elif aspect_ratio < 0.78 and crease_network_density < 22.0:
        hand_type_en = "Air Hand (Rectangular Palm & Clear Analytical Lines)"
        hand_type_si = "වායු අත්ල (Air Hand - දිගැටි හැඩති සහ පැහැදිලි රේඛා)"
        element = "Air"
        traits_en = "Traditionally associated with intellectual curiosity, communication, analytical logic, and adaptability."
        traits_si = "බුද්ධිමය කුතුහලය, සන්නිවේදන හැකියාව සහ තර්කානුකූල චින්තනය සංකේතවත් කරයි."
    elif aspect_ratio >= 0.82 and crease_network_density >= 22.0:
        hand_type_en = "Fire Hand (Dynamic Palm & Energetic Radiating Creases)"
        hand_type_si = "අග්නි අත්ල (Fire Hand - ක්‍රියාශීලී සහ ප්‍රබල රේඛා පිහිටීම)"
        element = "Fire"
        traits_en = "Traditionally associated with leadership drive, enthusiasm, bold initiative, and creative ambition."
        traits_si = "නායකත්ව ලක්ෂණ, උද්‍යෝගය, නිර්භීත තීරණ සහ නිර්මාණශීලී අභිලාෂයන් සංකේතවත් කරයි."
    else:
        hand_type_en = "Water Hand (Graceful Oval/Long Palm & Fine Sensitive Creases)"
        hand_type_si = "ජල අත්ල (Water Hand - සංවේදී සහ සියුම් රේඛා ජාලය)"
        element = "Water"
        traits_en = "Traditionally associated with deep intuition, emotional receptivity, artistic sensibility, and empathy."
        traits_si = "ගැඹුරු ඉව, සංවේදී බව, කලාත්මක හැකියාව සහ කරුණාවන්ත බව සංකේතවත් කරයි."

    return {
        "element": element,
        "hand_type_en": hand_type_en,
        "hand_type_si": hand_type_si,
        "aspect_ratio": aspect_ratio,
        "contour_solidity": solidity,
        "crease_network_density_pct": crease_network_density,
        "crease_complexity_en": (
            "Rich Multi-Line Crease Network"
            if crease_network_density >= 24.0
            else ("Balanced Clear Crease Structure" if crease_network_density >= 14.0 else "Clean Minimalist Primary Creases")
        ),
        "traditional_traits_en": traits_en,
        "traditional_traits_si": traits_si,
    }


def extract_palm_features(dip_result: dict, hand_side: str = "left") -> dict:
    """
    Runs YOLOv11-Pose (`palm_yolo_best.pt`) and OpenCV geometric analysis on the
    preprocessed palm image, returning:
      - Annotated mystic neon overlay image (matching mobile app screenshots)
      - Annotated academic CV inspection image (bounding boxes, keypoints k0..k9, confidence tags)
      - Structured feature dictionary distinguishing visually detected vs uncertain/absent features.
    """
    arrays = dip_result["_arrays"]
    resized_bgr: np.ndarray = arrays["resized_bgr"]
    enhanced_bgr: np.ndarray = arrays["enhanced_bgr"]
    morph_enhanced: np.ndarray = arrays["morph_enhanced"]
    skin_mask: np.ndarray = arrays["skin_mask"]
    largest_contour: np.ndarray | None = arrays["largest_contour"]

    img_h, img_w = resized_bgr.shape[:2]
    model = get_yolo_model()

    # Run YOLOv11-pose inference on both original resized and CLAHE-enhanced image,
    # keeping the highest-confidence detection per palm line class!
    results_orig = model.predict(resized_bgr, conf=0.12, iou=0.5, verbose=False)[0]
    results_clahe = model.predict(enhanced_bgr, conf=0.12, iou=0.5, verbose=False)[0]

    best_per_class: dict[str, dict] = {}

    for res in (results_orig, results_clahe):
        if res.boxes is None or res.keypoints is None:
            continue
        cls_list = res.boxes.cls.cpu().numpy().astype(int).tolist()
        conf_list = res.boxes.conf.cpu().numpy().astype(float).tolist()
        xyxy_list = res.boxes.xyxy.cpu().numpy().astype(float).tolist()
        kpts_data = res.keypoints.data.cpu().numpy()  # shape: (N, 10, 3)

        for idx, cls_id in enumerate(cls_list):
            line_name = model.names.get(cls_id, str(cls_id)).lower()
            conf_val = conf_list[idx]
            if line_name not in LINE_STYLES:
                continue
            if line_name not in best_per_class or conf_val > best_per_class[line_name]["conf"]:
                best_per_class[line_name] = {
                    "conf": conf_val,
                    "bbox": xyxy_list[idx],
                    "kpts": kpts_data[idx],  # (10, 3) -> x, y, kpt_conf
                }

    # Prepare two visual annotation canvases:
    # 1. Mystic Neon Mobile UI Overlay (matching user's screenshots 4, 6, 8)
    mystic_canvas = resized_bgr.copy()
    # Slightly darken periphery for dramatic neon line contrast
    dark_vignette = (mystic_canvas * 0.82).astype(np.uint8)
    mystic_canvas = dark_vignette
    _draw_scanner_hud_frame(mystic_canvas)

    # 2. Academic CV Inspection Overlay (with bounding boxes, k0..k9 nodes, confidence labels)
    academic_canvas = enhanced_bgr.copy()

    lines_report: dict[str, dict] = {}
    detected_count = 0
    uncertain_lines: list[str] = []
    absent_lines: list[str] = []

    # Process all 4 canonical palm lines in order: heart, head, life, fate
    for line_key in ("heart", "head", "life", "fate"):
        style = LINE_STYLES[line_key]
        if line_key in best_per_class:
            det = best_per_class[line_key]
            box_conf = float(det["conf"])
            kpts_all = det["kpts"]  # (10, 3)
            # Filter keypoints within image bounds
            valid_pts = []
            valid_confs = []
            for kp in kpts_all:
                kx, ky, kc = float(kp[0]), float(kp[1]), float(kp[2])
                if 2 <= kx <= img_w - 2 and 2 <= ky <= img_h - 2 and kc >= 0.15:
                    valid_pts.append([kx, ky])
                    valid_confs.append(kc)

            if len(valid_pts) >= 2:
                pts_np = np.array(valid_pts, dtype=np.float32)
                confs_np = np.array(valid_confs, dtype=np.float32)
                line_info = _analyze_line_geometry(
                    line_key, pts_np, confs_np, box_conf, img_w, img_h, morph_enhanced
                )
                lines_report[line_key] = line_info

                if line_info["is_uncertain"]:
                    uncertain_lines.append(style["name_en"])
                else:
                    detected_count += 1

                # Draw on Mystic Neon Canvas
                _draw_glowing_neon_line(
                    mystic_canvas,
                    pts_np,
                    style["color_bgr"],
                    style["glow_bgr"],
                    is_uncertain=line_info["is_uncertain"],
                )

                # Draw on Academic CV Canvas (keypoints, skeleton, bbox, confidence tag)
                _draw_glowing_neon_line(
                    academic_canvas,
                    pts_np,
                    style["color_bgr"],
                    style["glow_bgr"],
                    is_uncertain=line_info["is_uncertain"],
                )
                for kp_idx, pt in enumerate(pts_np.astype(int)):
                    cv2.circle(academic_canvas, (pt[0], pt[1]), 4, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(academic_canvas, (pt[0], pt[1]), 2, style["color_bgr"], -1, cv2.LINE_AA)

                # Label at midpoint of the line on Academic Canvas
                mid_pt = pts_np[len(pts_np) // 2].astype(int)
                tag_status = "UNCERTAIN" if line_info["is_uncertain"] else "DETECTED"
                label_txt = f"{style['name_en']} {box_conf*100:.0f}% [{tag_status}]"
                (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                lx = int(np.clip(mid_pt[0] - tw // 2, 6, img_w - tw - 10))
                ly = int(np.clip(mid_pt[1] - 10, th + 8, img_h - 8))
                cv2.rectangle(academic_canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), (15, 15, 28), -1)
                cv2.rectangle(academic_canvas, (lx - 4, ly - th - 4), (lx + tw + 4, ly + 4), style["color_bgr"], 1)
                cv2.putText(
                    academic_canvas,
                    label_txt,
                    (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.44,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                continue

        # If not detected or < 2 valid keypoints, explicitly mark as Absent / Not Clearly Visible!
        absent_lines.append(style["name_en"])
        lines_report[line_key] = {
            "line_id": line_key,
            "name_en": style["name_en"],
            "name_si": style["name_si"],
            "color_hex": style["hex"],
            "traditional_domain_en": style["traditional_domain_en"],
            "traditional_domain_si": style["traditional_domain_si"],
            "detected": False,
            "detection_status": "absent",
            "status_badge_en": "Not Visually Detected / Faint or Absent",
            "status_badge_si": "පැහැදිලිව හඳුනාගත නොහැක / ඉතා සියුම් හෝ දක්නට නොමැත",
            "is_uncertain": True,
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "keypoint_mean_conf": 0.0,
            "arc_length_px": 0.0,
            "normalized_length_pct": 0.0,
            "length_descriptor_en": "Not Visually Detected",
            "length_descriptor_si": "හඳුනාගෙන නොමැත",
            "curvature_ratio": 0.0,
            "arch_index": 0.0,
            "curvature_descriptor_en": "Indeterminate (Not Visible)",
            "curvature_descriptor_si": "නිර්ණය කළ නොහැක",
            "slope_angle_deg": 0.0,
            "crease_depth_score": 0.0,
            "depth_descriptor_en": "Faint or Absent in Current Lighting",
            "depth_descriptor_si": "පවතින ආලෝක තත්ත්වය යටතේ දක්නට නොමැත",
            "keypoints_px": [],
            "keypoints_norm": [],
            "observation_summary_en": (
                f"{style['name_en']} was NOT clearly detected under current lighting/angle "
                "(marked as Absent/Uncertain)."
            ),
            "observation_summary_si": (
                f"{style['name_si']} මෙම ජායාරූපයේ පැහැදිලිව හඳුනාගත නොහැක (අවිනිශ්චිත ලෙස සලකුණු කර ඇත)."
            ),
        }

    palm_shape_info = _classify_palm_shape_and_creases(
        skin_mask, largest_contour, morph_enhanced, img_w, img_h
    )

    # Calculate scanning progress bar scores (matching Screenshot 1: Palm Shape, Finger, Palm Print)
    avg_conf = float(
        np.mean([v["confidence_pct"] for v in lines_report.values() if v["detected"]] or [65.0])
    )
    scan_scores = {
        "palm_shape_score": min(98, max(78, int(round(palm_shape_info["contour_solidity"] * 105)))),
        "finger_proportion_score": min(96, max(75, int(round(palm_shape_info["aspect_ratio"] * 102)))),
        "palm_print_score": min(99, max(68, int(round(avg_conf)))),
    }

    return {
        "hand_side": hand_side,
        "model_used": "AI Palm Pose Vision + OpenCV Morphological Geometry",
        "annotated_mystic_b64": encode_image_base64(mystic_canvas, quality=92),
        "annotated_academic_b64": encode_image_base64(academic_canvas, quality=92),
        "lines": lines_report,
        "palm_shape": palm_shape_info,
        "scan_scores": scan_scores,
        "uncertainty_summary": {
            "high_confidence_count": detected_count,
            "uncertain_lines": uncertain_lines,
            "absent_lines": absent_lines,
            "has_uncertainty": bool(uncertain_lines or absent_lines),
            "statement_en": (
                f"{detected_count}/4 major palm lines detected with high visual confidence. "
                + (
                    f"Uncertain/faint detections: {', '.join(uncertain_lines)}. "
                    if uncertain_lines
                    else ""
                )
                + (
                    f"Not clearly visible: {', '.join(absent_lines)}."
                    if absent_lines
                    else "All 4 primary lines were visually localized."
                )
            ),
            "statement_si": (
                f"ප්‍රධාන රේඛා 4න් {detected_count}ක් ඉහළ විශ්වාසනීයත්වයකින් හඳුනාගන්නා ලදී. "
                + (
                    f"අවිනිශ්චිත/සියුම් රේඛා: {', '.join(uncertain_lines)}. "
                    if uncertain_lines
                    else ""
                )
                + (
                    f"පැහැදිලිව නොපෙනෙන රේඛා: {', '.join(absent_lines)}."
                    if absent_lines
                    else ""
                )
            ),
        },
    }
