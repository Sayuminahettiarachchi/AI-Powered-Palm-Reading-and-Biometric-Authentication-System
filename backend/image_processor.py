"""Task 02: Digital Image Processing (DIP) & Enhancement Pipeline using OpenCV."""

import base64
import cv2
import numpy as np


def encode_image_base64(img: np.ndarray, quality: int = 88) -> str:
    """Encodes a BGR or Grayscale numpy image to a base64 JPEG data URI."""
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    success, buf = cv2.imencode(".jpg", img, encode_params)
    if not success:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def compute_shannon_entropy(gray: np.ndarray) -> float:
    """Computes image Shannon entropy (bits) as a measure of information richness."""
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = hist.sum()
    if total == 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def process_palm_image_pipeline(img_bgr: np.ndarray, target_size: int = 640) -> dict:
    """
    Executes a 6-stage Digital Image Processing (DIP) pipeline tailored for
    palmar flexion crease enhancement and computer vision feature extraction.

    Stages:
        1. Resizing, Min-Max Intensity Normalization & RGB-to-Grayscale Conversion
        2. Edge-Preserving Noise Reduction (Gaussian Smoothing + Bilateral Filter)
        3. Contrast Enhancement via CLAHE (Contrast Limited Adaptive Histogram Equalization)
        4. Morphological Crease Isolation (Black-Hat Transform + Ridge Enhancement)
        5. Multi-Scale Edge & Gradient Detection (Sobel Magnitude + Canny Edge Detector)
        6. Palm Segmentation & ROI Masking (YCrCb/HSV Skin + Otsu Thresholding + Convex Contour)

    Returns:
        Dictionary containing base64 previews for all stages, quantitative metrics,
        and processed arrays for downstream YOLO Pose & geometric feature extraction.
    """
    orig_h, orig_w = img_bgr.shape[:2]

    # ── Stage 0: Aspect-ratio preserving resize to standard analysis canvas (max dim = target_size) ──
    scale = target_size / float(max(orig_h, orig_w))
    new_w = max(int(round(orig_w * scale)), 320)
    new_h = max(int(round(orig_h * scale)), 320)
    resized_bgr = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC)

    # ── Stage 1: Grayscale Conversion & Min-Max Intensity Normalization ──
    gray_raw = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2GRAY)
    gray_norm = cv2.normalize(gray_raw, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # ── Stage 2: Noise Reduction (Gaussian Blur + Bilateral Edge-Preserving Smoothing) ──
    gaussian_smooth = cv2.GaussianBlur(gray_norm, (5, 5), sigmaX=1.2)
    bilateral_smooth = cv2.bilateralFilter(gaussian_smooth, d=9, sigmaColor=55, sigmaSpace=55)

    # ── Stage 3: Contrast Enhancement via CLAHE (on both Grayscale & LAB L-Channel) ──
    clahe = cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8, 8))
    clahe_gray = clahe.apply(bilateral_smooth)

    # Also create a color-enhanced BGR version for YOLO inference & visual inspection
    lab = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_clahe = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    # ── Stage 4: Morphological Operations (Black-Hat Crease Extraction) ──
    # Palmar creases are dark valleys on a brighter skin background.
    # Black-hat = Closing(I) - I isolates dark tubular/line structures of width <= kernel size.
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    blackhat = cv2.morphologyEx(clahe_gray, cv2.MORPH_BLACKHAT, rect_kernel)
    blackhat_norm = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)

    # Morphological closing with small kernel to bridge micro-gaps along major palm creases
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    morph_creases = cv2.morphologyEx(blackhat_norm, cv2.MORPH_CLOSE, close_kernel)
    # Apply subtle gamma boost to highlight prominent creases
    morph_enhanced = np.clip((morph_creases.astype(np.float32) / 255.0) ** 0.75 * 255.0, 0, 255).astype(np.uint8)
    # Colorize morphological crease map in deep cyan/emerald tint for intuitive visualization
    morph_vis = cv2.applyColorMap(morph_enhanced, cv2.COLORMAP_OCEAN)

    # ── Stage 5: Sobel Gradient + Canny Edge & Adaptive Thresholding ──
    sobel_x = cv2.Sobel(clahe_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(clahe_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobel_x, sobel_y)
    sobel_u8 = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Canny edge detection with automatic median-based hysteresis thresholds
    median_val = float(np.median(clahe_gray))
    lower_t = int(max(25, 0.55 * median_val))
    upper_t = int(min(220, 1.35 * median_val))
    canny_edges = cv2.Canny(clahe_gray, lower_t, upper_t)

    # Combine Sobel gradient intensity with Canny crisp edges for rich visual representation
    edge_composite = cv2.cvtColor(sobel_u8, cv2.COLOR_GRAY2BGR)
    edge_composite[canny_edges > 0] = [255, 225, 65]  # Highlight Canny edges in glowing cyan-gold

    # ── Stage 6: Palm Segmentation & Thresholding ──
    ycrcb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2YCrCb)
    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 128, 70]), np.array([255, 182, 138]))
    hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
    mask_hsv = cv2.inRange(hsv, np.array([0, 15, 38]), np.array([35, 225, 255]))
    skin_mask = cv2.bitwise_or(mask_ycrcb, mask_hsv)

    # Fallback to Otsu thresholding if monochrome/non-standard skin lighting
    if np.count_nonzero(skin_mask) < 0.08 * (new_w * new_h):
        _, skin_mask = cv2.threshold(gaussian_smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    seg_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, seg_kernel, iterations=1)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, seg_kernel, iterations=2)

    # Create segmented visualization with neon palm boundary contour
    segmented_vis = (resized_bgr * 0.25).astype(np.uint8)
    fg_Mask_3c = cv2.cvtColor(skin_mask, cv2.COLOR_GRAY2BGR) > 0
    segmented_vis[fg_Mask_3c] = enhanced_bgr[fg_Mask_3c]

    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour = None
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 500:
            cv2.drawContours(segmented_vis, [largest_contour], -1, (180, 105, 255), 2, cv2.LINE_AA)

    # Compute quantitative DIP metrics for academic report & UI comparison
    orig_contrast = float(np.std(gray_raw))
    clahe_contrast = float(np.std(clahe_gray))
    contrast_gain_pct = round(((clahe_contrast - orig_contrast) / max(orig_contrast, 1.0)) * 100.0, 1)
    edge_density_pct = round((float(np.count_nonzero(canny_edges)) / float(canny_edges.size)) * 100.0, 2)
    crease_density_pct = round((float(np.count_nonzero(morph_enhanced > 65)) / float(morph_enhanced.size)) * 100.0, 2)

    stages_metadata = [
        {
            "id": "original",
            "step": "00",
            "title_en": "Original Uploaded Image",
            "title_si": "මුල් ජායාරූපය (Original)",
            "technique": f"Resized to {new_w}×{new_h}px (Aspect Preserved)",
            "description_en": "Raw RGB input captured from camera or gallery before digital enhancement.",
            "description_si": "කැමරාවෙන් හෝ ගැලරියෙන් ලබාගත් මුල් ජායාරූපය.",
            "image_b64": encode_image_base64(resized_bgr),
        },
        {
            "id": "grayscale_norm",
            "step": "01",
            "title_en": "Grayscale & Min-Max Normalization",
            "title_si": "Grayscale සහ Intensity Normalization",
            "technique": "cv2.cvtColor(BGR2GRAY) + cv2.normalize(NORM_MINMAX)",
            "description_en": "Eliminates chromatic skin-tone variance and stretches intensity across the full [0, 255] dynamic range.",
            "description_si": "සමේ වර්ණ වෙනස්කම් ඉවත් කර ආලෝක පරාසය [0, 255] දක්වා සමතුලිත කිරීම.",
            "image_b64": encode_image_base64(gray_norm),
        },
        {
            "id": "noise_reduction",
            "step": "02",
            "title_en": "Gaussian & Bilateral Filtering",
            "title_si": "Gaussian සහ Bilateral Noise Reduction",
            "technique": "GaussianBlur(5×5, σ=1.2) + bilateralFilter(d=9, σC=55, σS=55)",
            "description_en": "Suppresses high-frequency sensor grain and skin pores while strictly preserving sharp palmar crease boundaries.",
            "description_si": "අත්ලේ රේඛාවල තියුණු බව ආරක්ෂා කරමින් ජායාරූපයේ අනවශ්‍ය Noise ඉවත් කිරීම.",
            "image_b64": encode_image_base64(bilateral_smooth),
        },
        {
            "id": "clahe_contrast",
            "step": "03",
            "title_en": "CLAHE Contrast Enhancement",
            "title_si": "CLAHE Contrast වැඩිදියුණු කිරීම",
            "technique": "cv2.createCLAHE(clipLimit=3.2, tileGridSize=(8,8))",
            "description_en": f"Locally equalizes histograms in 8×8 tiles to reveal faint secondary lines (+{contrast_gain_pct}% local contrast gain).",
            "description_si": "සියුම් සහ මැකී ඇති අත්ලේ රේඛා පැහැදිලිව ඉස්මතු කර ගැනීම සඳහා CLAHE භාවිතය.",
            "image_b64": encode_image_base64(clahe_gray),
        },
        {
            "id": "morphological_creases",
            "step": "04",
            "title_en": "Morphological Black-Hat Crease Isolation",
            "title_si": "Morphological Black-Hat රේඛා වෙන් කිරීම",
            "technique": "morphologyEx(MORPH_BLACKHAT, Ellipse 15×15) + MORPH_CLOSE",
            "description_en": "Isolates dark valley flexion creases (Heart, Head, Life, Fate lines) from surrounding palm mound illumination.",
            "description_si": "අත්ලේ ප්‍රධාන සහ අතුරු රේඛා පමණක් පසුබිමෙන් වෙන් කර හඳුනා ගැනීම.",
            "image_b64": encode_image_base64(morph_vis),
        },
        {
            "id": "edge_detection",
            "step": "05",
            "title_en": "Sobel Gradient & Canny Edge Detection",
            "title_si": "Sobel සහ Canny Edge Detection",
            "technique": f"Sobel(k=3) + Canny(low={lower_t}, high={upper_t})",
            "description_en": "Detects directional ridge gradients and crisp 1-pixel structural boundaries across the palm surface.",
            "description_si": "අත්ලේ හැඩය සහ රේඛාවල දිශානතිය Sobel සහ Canny මගින් හඳුනා ගැනීම.",
            "image_b64": encode_image_base64(edge_composite),
        },
        {
            "id": "palm_segmentation",
            "step": "06",
            "title_en": "Palm ROI Segmentation & Contour",
            "title_si": "අත්ල පසුබිමෙන් වෙන් කිරීම (Segmentation)",
            "technique": "YCrCb/HSV Skin Mask + Morphological Open/Close + Contour Hull",
            "description_en": "Segments the active hand geometry from background clutter to measure palm aspect ratio and finger proportions.",
            "description_si": "අත්ලේ හැඩය (Earth, Air, Fire, Water) නිර්ණය කිරීම සඳහා අත්ල පසුබිමෙන් වෙන් කිරීම.",
            "image_b64": encode_image_base64(segmented_vis),
        },
    ]

    dip_metrics = {
        "original_contrast_std": round(orig_contrast, 2),
        "enhanced_contrast_std": round(clahe_contrast, 2),
        "contrast_gain_pct": contrast_gain_pct,
        "original_entropy_bits": round(compute_shannon_entropy(gray_raw), 2),
        "enhanced_entropy_bits": round(compute_shannon_entropy(clahe_gray), 2),
        "canny_thresholds": f"[{lower_t}, {upper_t}]",
        "edge_density_pct": edge_density_pct,
        "crease_density_pct": crease_density_pct,
        "processed_dimensions": f"{new_w}×{new_h}",
    }

    return {
        "stages": stages_metadata,
        "metrics": dip_metrics,
        "original_b64": stages_metadata[0]["image_b64"],
        "clahe_color_b64": encode_image_base64(enhanced_bgr),
        # Internal numpy arrays for Task 03 Feature Extractor
        "_arrays": {
            "resized_bgr": resized_bgr,
            "enhanced_bgr": enhanced_bgr,
            "clahe_gray": clahe_gray,
            "morph_enhanced": morph_enhanced,
            "canny_edges": canny_edges,
            "skin_mask": skin_mask,
            "largest_contour": largest_contour,
        },
    }
