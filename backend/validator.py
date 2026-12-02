"""Task 01: Dual-Palm Image Upload & Quality Validation Module."""

from pathlib import Path
import cv2
import numpy as np

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png"}

# Quality thresholds
MIN_WIDTH = 240
MIN_HEIGHT = 240
RECOMMENDED_WIDTH = 480
RECOMMENDED_HEIGHT = 480
HARD_BLUR_THRESHOLD = 18.0       # Severe blur (reject)
WARN_BLUR_THRESHOLD = 45.0       # Mild blur (warning)
MIN_BRIGHTNESS = 32.0            # Too dark (underexposed)
MAX_BRIGHTNESS = 235.0           # Too bright (overexposed/glare)
MIN_CONTRAST_STD = 18.0          # Flat / washed-out contrast
MIN_SKIN_RATIO = 0.08            # Minimum palm/hand presence ratio


def validate_palm_image(
    file_bytes: bytes,
    filename: str = "palm.jpg",
    content_type: str = "image/jpeg",
    hand_side: str = "left",
) -> tuple[bool, np.ndarray | None, dict]:
    """
    Validates an uploaded palm image for file format integrity, resolution,
    blurriness (Laplacian variance), lighting/exposure, contrast, and hand visibility.

    Returns:
        (is_valid, bgr_image_or_None, validation_report_dict)
    """
    side_label_en = "Left Palm" if hand_side.lower() == "left" else "Right Palm"
    side_label_si = "වම් අත්ල (Left Palm)" if hand_side.lower() == "left" else "දකුණු අත්ල (Right Palm)"

    ext = Path(filename).suffix.lower() if filename else ".jpg"
    if ext not in ALLOWED_EXTENSIONS and content_type.lower() not in ALLOWED_MIME_TYPES:
        return (
            False,
            None,
            {
                "valid": False,
                "status": "rejected",
                "hand_side": hand_side,
                "error_code": "UNSUPPORTED_FORMAT",
                "message_en": (
                    f"{side_label_en}: Unsupported file format '{ext or content_type}'. "
                    "Please upload a valid JPG, JPEG, or PNG image."
                ),
                "message_si": (
                    f"{side_label_si}: '{ext or content_type}' ගොනු වර්ගය භාවිතා කළ නොහැක. "
                    "කරුණාකර JPG, JPEG හෝ PNG ජායාරූපයක් ඇතුළත් කරන්න."
                ),
                "action_en": "Select a .jpg, .jpeg, or .png file and re-upload.",
                "action_si": ".jpg, .jpeg හෝ .png ගොනුවක් තෝරා නැවත උඩුගත කරන්න.",
                "metrics": {},
            },
        )

    if not file_bytes or len(file_bytes) < 512:
        return (
            False,
            None,
            {
                "valid": False,
                "status": "rejected",
                "hand_side": hand_side,
                "error_code": "CORRUPTED_OR_EMPTY",
                "message_en": f"{side_label_en}: The uploaded file is empty or corrupted.",
                "message_si": f"{side_label_si}: ඇතුළත් කළ ජායාරූප ගොනුව හිස් හෝ දෝෂ සහිතය.",
                "action_en": "Please capture or select another clear palm photo.",
                "action_si": "කරුණාකර වෙනත් පැහැදිලි අත්ලේ ජායාරූපයක් ලබා දෙන්න.",
                "metrics": {},
            },
        )

    # Decode image using OpenCV
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None or img_bgr.size == 0:
        return (
            False,
            None,
            {
                "valid": False,
                "status": "rejected",
                "hand_side": hand_side,
                "error_code": "DECODE_FAILED",
                "message_en": f"{side_label_en}: Corrupted image data — OpenCV could not decode the file.",
                "message_si": f"{side_label_si}: ජායාරූපය කියවීමට නොහැක (Corrupted file). කරුණාකර වෙනත් ජායාරූපයක් ලබා දෙන්න.",
                "action_en": "Re-save or re-capture the image as a standard JPG or PNG.",
                "action_si": "කැමරාවෙන් හෝ ගැලරියෙන් නව ජායාරූපයක් තෝරන්න.",
                "metrics": {},
            },
        )

    height, width = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1. Blur evaluation using Variance of Laplacian
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Also compute Tenengrad (Sobel gradient magnitude) for high-res images
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_energy = float(np.mean(np.sqrt(gx**2 + gy**2)))
    effective_sharpness = max(laplacian_var, gradient_energy * 2.2)

    # 2. Lighting & Exposure evaluation
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    dark_ratio = float(np.mean(gray < 35))
    glare_ratio = float(np.mean(gray > 245))

    # 3. Hand / Skin & Central Foreground Presence Check (YCrCb + HSV + Edge Density)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    skin_mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 128, 70]), np.array([255, 180, 135]))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    skin_mask_hsv = cv2.inRange(hsv, np.array([0, 15, 40]), np.array([35, 220, 255]))
    skin_mask = cv2.bitwise_or(skin_mask_ycrcb, skin_mask_hsv)
    skin_ratio = float(np.count_nonzero(skin_mask)) / float(height * width)

    # Central region foreground/edge density (for monochrome/stylized palm scans as well)
    h_c1, h_c2 = int(height * 0.15), int(height * 0.85)
    w_c1, w_c2 = int(width * 0.15), int(width * 0.85)
    center_crop = gray[h_c1:h_c2, w_c1:w_c2]
    edges_center = cv2.Canny(center_crop, 40, 120)
    center_structure_ratio = float(np.count_nonzero(edges_center)) / float(center_crop.size)

    # Largest contour area ratio for hand completeness
    contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest_contour_ratio = 0.0
    if contours:
        max_area = max(cv2.contourArea(c) for c in contours)
        largest_contour_ratio = float(max_area) / float(height * width)

    hand_coverage = max(skin_ratio, largest_contour_ratio, min(center_structure_ratio * 6.0, 0.65))

    errors_en: list[str] = []
    errors_si: list[str] = []
    warnings_en: list[str] = []
    warnings_si: list[str] = []
    actions_en: list[str] = []
    actions_si: list[str] = []

    # Check 1: Resolution
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        errors_en.append(
            f"Resolution too low ({width}×{height}px). Minimum required is {MIN_WIDTH}×{MIN_HEIGHT}px."
        )
        errors_si.append(
            f"ජායාරූපයේ ප්‍රමාණය (Resolution: {width}×{height}px) ප්‍රමාණවත් නොවේ. අවම වශයෙන් {MIN_WIDTH}×{MIN_HEIGHT}px විය යුතුය."
        )
        actions_en.append("Capture a higher-resolution close-up of the palm.")
        actions_si.append("අත්ලට ලංව වඩාත් පැහැදිලි (High-Resolution) ජායාරූපයක් ගන්න.")
    elif width < RECOMMENDED_WIDTH or height < RECOMMENDED_HEIGHT:
        warnings_en.append(
            f"Moderate resolution ({width}×{height}px). {RECOMMENDED_WIDTH}×{RECOMMENDED_HEIGHT}px+ is recommended for finer crease detection."
        )
        warnings_si.append(
            f"මධ්‍යම මට්ටමේ Resolution ({width}×{height}px) අගයක් පවතී."
        )

    # Check 2: Blur
    if effective_sharpness < HARD_BLUR_THRESHOLD:
        errors_en.append(
            f"Image is severely blurry (Sharpness score: {effective_sharpness:.1f} < {HARD_BLUR_THRESHOLD}). Palm lines cannot be reliably extracted."
        )
        errors_si.append(
            f"ජායාරූපය බොඳ වී (Blurry) ඇත (Sharpness: {effective_sharpness:.1f}). අත්ලේ රේඛා නිවැරදිව හඳුනා ගැනීමට අපහසුය."
        )
        actions_en.append("Hold your phone steady, tap to focus on the center of your palm, and retake the photo.")
        actions_si.append("දුරකථනය නොසෙල්වී තබාගෙන අත්ල මැදට Focus කර නැවත ජායාරූපයක් ගන්න.")
    elif effective_sharpness < WARN_BLUR_THRESHOLD:
        warnings_en.append(
            f"Slight softness detected (Sharpness: {effective_sharpness:.1f}). CLAHE enhancement will be applied to boost line clarity."
        )
        warnings_si.append(
            f"සුළු බොඳවීමක් පවතී (Sharpness: {effective_sharpness:.1f}). CLAHE තාක්ෂණය මගින් රේඛා වැඩිදියුණු කෙරේ."
        )

    # Check 3: Lighting & Exposure
    if mean_brightness < MIN_BRIGHTNESS or dark_ratio > 0.78:
        errors_en.append(
            f"Poor lighting / underexposed image (Brightness: {mean_brightness:.1f}/255). Creases are obscured by shadow."
        )
        errors_si.append(
            f"ආලෝකය ඉතාම අඩුය (Brightness: {mean_brightness:.1f}/255). අඳුරු ස්වභාවය නිසා රේඛා පැහැදිලි නැත."
        )
        actions_en.append("Turn on the camera flash or move to a well-lit area without harsh shadows across the palm.")
        actions_si.append("කැමරා Flash එක ක්‍රියාත්මක කර හෝ හොඳින් ආලෝකය ඇති තැනක සිට ජායාරූපය ගන්න.")
    elif mean_brightness > MAX_BRIGHTNESS or glare_ratio > 0.65:
        errors_en.append(
            f"Overexposed image / excessive glare (Brightness: {mean_brightness:.1f}/255). Palm skin texture is washed out."
        )
        errors_si.append(
            f"ආලෝකය ඕනෑවට වඩා වැඩිය (Overexposed: {mean_brightness:.1f}/255). දිලිසීම නිසා රේඛා මැකී ගොස් ඇත."
        )
        actions_en.append("Avoid direct harsh spotlight glare and angle your palm slightly toward soft diffused light.")
        actions_si.append("අධික ආලෝක දිලිසීම අඩු කර අත්ලේ රේඛා පෙනෙන සේ නැවත ජායාරූපයක් ගන්න.")

    # Check 4: Contrast
    if contrast_std < MIN_CONTRAST_STD:
        warnings_en.append(
            f"Low natural contrast (StdDev: {contrast_std:.1f}). Adaptive histogram equalization (CLAHE) will compensate."
        )
        warnings_si.append(
            f"ස්වභාවික Contrast අගය අඩු මට්ටමක පවතී ({contrast_std:.1f}). CLAHE මගින් එය නිවැරදි කෙරේ."
        )

    # Check 5: Hand / Palm completeness
    if hand_coverage < MIN_SKIN_RATIO and center_structure_ratio < 0.012:
        errors_en.append(
            f"Incomplete hand or no clear palm detected in frame (Coverage: {hand_coverage*100:.1f}%)."
        )
        errors_si.append(
            f"ජායාරූපය තුළ පැහැදිලි අත්ලක් හඳුනාගත නොහැක (Coverage: {hand_coverage*100:.1f}%)."
        )
        actions_en.append("Place your open palm centered inside the hand guide outline with fingers slightly spread.")
        actions_si.append("ඔබේ අත්ල හොඳින් දිගහැර තිරයේ ඇති අතේ සලකුණ තුළට එනසේ තබා ජායාරූපය ගන්න.")

    is_valid = len(errors_en) == 0
    quality_score = int(
        np.clip(
            (min(effective_sharpness / 120.0, 1.0) * 35)
            + (1.0 - abs(mean_brightness - 135.0) / 135.0) * 25
            + (min(contrast_std / 50.0, 1.0) * 20)
            + (min(hand_coverage / 0.35, 1.0) * 20),
            10,
            99,
        )
    )

    metrics = {
        "width": width,
        "height": height,
        "resolution": f"{width}×{height}",
        "sharpness_laplacian": round(laplacian_var, 2),
        "effective_sharpness": round(effective_sharpness, 2),
        "mean_brightness": round(mean_brightness, 2),
        "contrast_std": round(contrast_std, 2),
        "skin_coverage_pct": round(hand_coverage * 100, 1),
        "quality_score": quality_score,
        "lighting_status": (
            "Optimal"
            if 65 <= mean_brightness <= 200
            else ("Low Light" if mean_brightness < 65 else "High Brightness")
        ),
        "blur_status": (
            "Sharp"
            if effective_sharpness >= WARN_BLUR_THRESHOLD
            else ("Slightly Soft" if effective_sharpness >= HARD_BLUR_THRESHOLD else "Blurry")
        ),
    }

    if not is_valid:
        return (
            False,
            img_bgr,
            {
                "valid": False,
                "status": "rejected",
                "hand_side": hand_side,
                "error_code": "QUALITY_CHECK_FAILED",
                "message_en": " | ".join(errors_en),
                "message_si": " | ".join(errors_si),
                "warnings_en": warnings_en,
                "warnings_si": warnings_si,
                "action_en": " ".join(actions_en),
                "action_si": " ".join(actions_si),
                "metrics": metrics,
            },
        )

    return (
        True,
        img_bgr,
        {
            "valid": True,
            "status": "passed_with_warnings" if warnings_en else "optimal",
            "hand_side": hand_side,
            "message_en": f"{side_label_en} validated successfully (Quality Score: {quality_score}/100).",
            "message_si": f"{side_label_si} සාර්ථකව තහවුරු කරන ලදී (ගුණාත්මක අගය: {quality_score}/100).",
            "warnings_en": warnings_en,
            "warnings_si": warnings_si,
            "action_en": "Ready for Digital Image Processing and YOLO Pose Feature Extraction.",
            "action_si": "රූප සැකසුම් (DIP) සහ YOLO AI විශ්ලේෂණය සඳහා සූදානම්.",
            "metrics": metrics,
        },
    )
