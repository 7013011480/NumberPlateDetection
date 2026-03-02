import cv2
import os
import sys

# Ensure 'app' is in PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.pipeline.preprocessor import preprocess_image
from app.pipeline.detector import get_detector
from app.pipeline.perspective import correct_perspective

def save_intermediates(image_path: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Loading image from {image_path}")
    bgr = cv2.imread(image_path)
    if bgr is None:
        print(f"Failed to load {image_path}")
        return

    # 2. Preprocess
    print("Preprocessing image...")
    enhanced_colour, enhanced_gray, steps = preprocess_image(bgr)
    cv2.imwrite(os.path.join(output_dir, "1_enhanced_colour.jpg"), enhanced_colour)
    cv2.imwrite(os.path.join(output_dir, "2_enhanced_gray.jpg"), enhanced_gray)
    print(f"Saved enhanced images (steps: {steps})")
    
    # 3. Detect
    print("Running detection...")
    detector = get_detector()
    detections = detector.detect(enhanced_colour)
    if not detections:
        print("No detections found.")
        return
        
    best = detections[0]
    
    # Draw bbox on full image for visualization
    vis_img = enhanced_colour.copy()
    cv2.rectangle(vis_img, (best["x1"], best["y1"]), (best["x2"], best["y2"]), (0, 255, 0), 2)
    cv2.imwrite(os.path.join(output_dir, "3_detection_bbox.jpg"), vis_img)
    print("Saved image with bounding box")

    # 4. Perspective Crop
    print("Running perspective correction to extract crop...")
    plate_crop, was_corrected_flag = correct_perspective(enhanced_colour, best)
    
    # Fallback if empty crop
    if plate_crop.size == 0:
        y1, y2 = max(0, best["y1"]), min(enhanced_colour.shape[0], best["y2"])
        x1, x2 = max(0, best["x1"]), min(enhanced_colour.shape[1], best["x2"])
        plate_crop = enhanced_colour[y1:y2, x1:x2]
        
    cv2.imwrite(os.path.join(output_dir, "4_plate_crop.jpg"), plate_crop)
    print(f"Saved plate crop to {output_dir}/4_plate_crop.jpg")
    print("Done!")

if __name__ == "__main__":
    # Test against the existing test.jpg
    save_intermediates("tests/test.jpg", "tests/output")
