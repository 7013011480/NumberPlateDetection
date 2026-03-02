import cv2
import numpy as np

def _find_plate_in_crop_debug(
    full_image: np.ndarray,
    veh_x1: int,
    veh_y1: int,
    veh_x2: int,
    veh_y2: int,
    lenient: bool = False,
):
    ih, iw = full_image.shape[:2]
    vx1 = max(0, veh_x1)
    vy1 = max(0, veh_y1)
    vx2 = min(iw, veh_x2)
    vy2 = min(ih, veh_y2)

    crop = full_image[vy1:vy2, vx1:vx2]
    if crop.size == 0:
        return None

    ch, cw = crop.shape[:2]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 9, 75, 75)
    sobelx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    edges = cv2.magnitude(sobelx, sobely)
    edges = np.uint8(np.clip(edges, 0, 255))
    _, thresh = cv2.threshold(edges, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dyn_kw = max(15, int(cw * 0.05)) if not lenient else max(25, int(cw * 0.08))
    dyn_kh = max(3, int(ch * 0.02)) if not lenient else max(5, int(ch * 0.03))
    kw = min(dyn_kw, 80)
    kh = min(dyn_kh, 20)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    best_area = 0

    print(f"Total contours: {len(contours)}")

    for i, cnt in enumerate(contours):
        rx, ry, rw, rh = cv2.boundingRect(cnt)
        rect = cv2.minAreaRect(cnt)
        _, (rect_w, rect_h), _ = rect
        true_w = max(rect_w, rect_h)
        true_h = min(rect_w, rect_h)

        if true_h == 0:
            print(f"[{i}] Dropped: true_h is 0")
            continue

        min_w_req = cw * (0.05 if lenient else 0.10)
        if true_w < min_w_req or true_h < 10:
            print(f"[{i}] Dropped on size: true_w={true_w} (req {min_w_req}), true_h={true_h} (req 10)")
            continue

        real_aspect = true_w / true_h
        min_asp = 1.2 if lenient else 1.5
        max_asp = 10.0 if lenient else 8.0
        if not (min_asp <= real_aspect <= max_asp):
            print(f"[{i}] Dropped on aspect: {real_aspect:.2f} (allowed {min_asp}-{max_asp})")
            continue

        max_h_frac = 0.80 if lenient else 0.35
        if true_h > ch * max_h_frac:
            print(f"[{i}] Dropped on height frac: true_h={true_h} > ch*frac ({ch * max_h_frac})")
            continue

        area = rw * rh
        print(f"[{i}] Accepted! area={area}")
        if area > best_area:
            best_area = area
            best = (rx, ry, rw, rh)

    return best


def make_skewed_rect_image(angle_deg: float = 45.0) -> np.ndarray:
    h, w = 400, 800
    img = np.zeros((h, w, 3), dtype=np.uint8)
    centre = (w // 2, h // 2)
    rect = ((centre[0], centre[1]), (300, 80), angle_deg)
    box = cv2.boxPoints(rect).astype(np.int32)
    cv2.fillPoly(img, [box], (255, 255, 255))
    
    # Draw some "text" inside to ensure gradients work
    text_rect = ((centre[0], centre[1]), (250, 40), angle_deg)
    text_box = cv2.boxPoints(text_rect).astype(np.int32)
    cv2.fillPoly(img, [text_box], (0, 0, 0))
    
    return img

if __name__ == "__main__":
    img = make_skewed_rect_image(angle_deg=45.0)
    res = _find_plate_in_crop_debug(img, 0, 0, 800, 400)
    print(f"Final best: {res}")
