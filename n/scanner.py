# scanner.py
import os
import cv2
import numpy as np

OUT_DIR = "output"
IMAGE_PATH = r"F:\FCI 2027\NN\codes\input.jpeg"
SHOW_WINDOWS = False          
EXTRA_FILTERS = []          
COMPARE_ALL = True           
COMPARE_DIR = os.path.join(OUT_DIR, "filters")


def load_and_resize(path):
    image = cv2.imread(path)
    if image is None:
        return None
    h, w = image.shape[:2]
    if w > 1200:
        image = cv2.resize(image, (1200, int(h * 1200 / w)))
    return image


def detect_paper(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    paper = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(paper, 0.02 * cv2.arcLength(paper, True), True)

    pts = approx.reshape(-1, 2)[:4].astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(d)], pts[np.argmin(s)],
                     pts[np.argmax(d)], pts[np.argmax(s)]], dtype="float32")


def rotate_paper(image, corners):
    tr, tl = corners[0], corners[1]
    angle = np.degrees(np.arctan2(tr[1] - tl[1], tr[0] - tl[0]))
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), borderValue=(255, 255, 255))
    new_corners = cv2.transform(corners.reshape(-1, 1, 2), M).reshape(-1, 2)
    return rotated, new_corners


def crop_paper(image, corners):
    tr, tl, bl, br = corners
    w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    src = np.array([tl, tr, br, bl], dtype="float32")
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def magic_colors(image):
    channels = []
    for c in cv2.split(image):
        white = np.percentile(c, 95)
        channels.append(cv2.convertScaleAbs(c, alpha=255.0 / max(white, 1), beta=0))
    balanced = cv2.merge(channels)

    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.convertScaleAbs(s, alpha=1.3, beta=0)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)


# ================= Optional filters from the sections =================

def flip_image(image):                              # Section 2: cv2.flip
    return cv2.flip(image, 1)                       # 1 = horizontal, 0 = vertical, -1 = both

def rotate_90(image):                               # Section 2: cv2.rotate
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

def grayscale(image):                               # Section 2: cvtColor BGR2GRAY
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)   # back to 3 channels so it can be saved

def increase_brightness(image, value=50):           # Section 3: cv2.add
    return cv2.add(image, (value, value, value))

def blur_image(image, kernel=(9, 9)):               # Section 3: cv2.blur
    return cv2.blur(image, kernel)

def adjust_contrast(image, alpha=1.5, beta=50):     # Section 4: convertScaleAbs
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

def canny_edges(image, low=100, high=300):          # Section 4: Canny
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, low, high)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def draw_shapes(image):                             # Section 4: rectangle, circle, line
    out = image.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (w // 10, h // 10), (w // 2, h // 2), (0, 255, 0), 3)
    cv2.circle(out, (w // 2, h // 2), min(w, h) // 8, (255, 0, 0), 3)
    cv2.line(out, (0, h - 1), (w - 1, 0), (0, 0, 255), 3)
    return out

def add_text(image, text="Image Processing"):       # Section 4: putText
    out = image.copy()
    h, w = out.shape[:2]
    cv2.putText(out, text, (w // 10, h // 8), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.5, w / 800), (0, 150, 0), 2)
    return out

THRESH_TYPES = {
    "BINARY": cv2.THRESH_BINARY,
    "BINARY_INV": cv2.THRESH_BINARY_INV,
    "TRUNC": cv2.THRESH_TRUNC,
    "TOZERO": cv2.THRESH_TOZERO,
    "TOZERO_INV": cv2.THRESH_TOZERO_INV,
}

def threshold_filter(image, kind="BINARY", value=127):   # Section 4: cv2.threshold
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ret, result = cv2.threshold(gray, value, 255, THRESH_TYPES[kind])
    print(f"threshold used: {ret}")
    return cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

def crop_region(image, y1=50, y2=250, x1=100, x2=300):   # Section 3: image[y1:y2, x1:x2]
    return image[y1:y2, x1:x2].copy()


FILTERS = {
    "flip": flip_image,
    "rotate90": rotate_90,
    "grayscale": grayscale,
    "brightness": increase_brightness,
    "blur": blur_image,
    "contrast": adjust_contrast,
    "canny": canny_edges,
    "shapes": draw_shapes,
    "text": add_text,
    "threshold_BINARY": lambda img: threshold_filter(img, "BINARY"),
    "threshold_BINARY_INV": lambda img: threshold_filter(img, "BINARY_INV"),
    "threshold_TRUNC": lambda img: threshold_filter(img, "TRUNC"),
    "threshold_TOZERO": lambda img: threshold_filter(img, "TOZERO"),
    "threshold_TOZERO_INV": lambda img: threshold_filter(img, "TOZERO_INV"),
    "crop": crop_region,
}


# ================= Comparison and main =================

def compare_filters(base):
    os.makedirs(COMPARE_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(COMPARE_DIR, "00_scan.jpg"), base)   # reference image
    for index, (name, func) in enumerate(FILTERS.items(), start=1):
        result = func(base)
        if result is None or result.size == 0:
            print(f"skipped {name}: empty result")
            continue
        path = os.path.join(COMPARE_DIR, f"{index:02d}_{name}.jpg")
        cv2.imwrite(path, result)
        print(f"[filter] {name} -> {path} shape={result.shape}")

def save_stage(image, number, name):
    path = os.path.join(OUT_DIR, f"{number:02d}_{name}.jpg")
    cv2.imwrite(path, image)
    print(f"[{number}] {name} -> {path} shape={image.shape}")
    if SHOW_WINDOWS:
        cv2.imshow(name, image)

def main():
    image = load_and_resize(IMAGE_PATH)
    if image is None:
        print("Could not open the image. Check the path.")
        return
    os.makedirs(OUT_DIR, exist_ok=True)

    save_stage(image, 1, "input")

    corners = detect_paper(image)
    rotated, rotated_corners = rotate_paper(image, corners)
    save_stage(rotated, 2, "rotated")

    overlay = rotated.copy()
    cv2.polylines(overlay, [rotated_corners.astype(np.int32)], True, (0, 255, 0), 5)
    save_stage(overlay, 3, "detected")

    cropped = crop_paper(rotated, rotated_corners)
    save_stage(cropped, 4, "cropped")

    scan = magic_colors(cropped)
    save_stage(scan, 5, "scan")

    if COMPARE_ALL:
        compare_filters(scan)

    # Optional filters, applied in order on top of the scan
    result = scan
    number = 6
    for name in EXTRA_FILTERS:
        result = FILTERS[name](result)
        save_stage(result, number, name)
        number += 1

    if SHOW_WINDOWS:
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()