"""Quick test: verify the new multi-method skin segmentation works on enrolled users."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from backend.biometric_engine import extract_aligned_palm_roi
import cv2, numpy as np

# test on the sample palms bundled with the project
test_imgs = [
    "frontend/assets/sample_palms/pair1_left.jpg",
    "frontend/assets/sample_palms/pair2_left.jpg",
    "frontend/assets/sample_palms/pair3_left.jpg",
]

for path in test_imgs:
    if not os.path.exists(path):
        print(f"SKIP (not found): {path}")
        continue
    img = cv2.imread(path)
    if img is None:
        print(f"SKIP (unreadable): {path}")
        continue
    result = extract_aligned_palm_roi(img)
    roi = result["roi_clahe"]
    std = float(np.std(roi))
    mean = float(np.mean(roi))
    print(f"{'OK' if std > 15 else 'FAIL'} | {path:50s} | roi std={std:.1f}  mean={mean:.1f}  center={result['palm_center']}  rot={result['rotation_correction_deg']}°")

print("\nSkin segmentation test complete.")
