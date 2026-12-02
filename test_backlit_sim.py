"""Simulate a bright-window backlit login attempt and show score improvement."""
import sys, os, io, base64, json
sys.path.insert(0, os.path.dirname(__file__))

import cv2, numpy as np, requests

# ── 1. Simulate backlit image: take pair1_left and boost brightness strongly ──
img = cv2.imread("frontend/assets/sample_palms/pair1_left.jpg")
# Simulate window-backlit: brighten background dramatically
bright = img.copy().astype(np.float32)
# create a bright halo around the edges (simulates window behind hand)
h, w = bright.shape[:2]
mask = np.zeros((h, w), np.float32)
cv2.rectangle(mask, (0,0), (w, h), 1.0, -1)
cv2.rectangle(mask, (int(w*0.2), int(h*0.15)), (int(w*0.8), int(h*0.85)), 0.0, -1)
for c in range(3):
    bright[:,:,c] = bright[:,:,c] * (1 - mask*0.7) + 230 * mask*0.7
bright = np.clip(bright, 0, 255).astype(np.uint8)

# ── 2. Test ROI extraction on the simulated backlit image ─────────────────────
from backend.biometric_engine import extract_aligned_palm_roi
result_orig = extract_aligned_palm_roi(img)
result_bright = extract_aligned_palm_roi(bright)

print("=== Skin Segmentation Results ===")
print(f"Original  : center={result_orig['palm_center']}, roi_std={np.std(result_orig['roi_clahe']):.1f}")
print(f"Backlit   : center={result_bright['palm_center']}, roi_std={np.std(result_bright['roi_clahe']):.1f}")

# Save side-by-side for visual inspection
orig_roi = cv2.resize(result_orig['roi_clahe'], (256,256))
bright_roi = cv2.resize(result_bright['roi_clahe'], (256,256))
side = np.hstack([orig_roi, bright_roi])
cv2.imwrite("test_backlit_comparison.png", side)
print("\nSaved: test_backlit_comparison.png (left=normal, right=backlit)")
print("DONE — if both roi_std > 15, fix is working correctly.")
