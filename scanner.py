import os
import cv2
import numpy as np

OUT_DIR = "output"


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

    # Order the corners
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
    # Mild saturation boost
    hsv = cv2.cvtColor(balanced, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.convertScaleAbs(s, alpha=1.3, beta=0)
    return cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)

def rotate_90(image):
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)

def grayscale(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) 

def increase_brightness(image, value=50):
    return cv2.add(image, (value, value, value))

def blur_image(image, kernel=(9, 9)):
    return cv2.blur(image, kernel)
def main():
    image = load_and_resize(r"F:\FCI 2027\NN\codes\input.jpeg")
    if image is None:
        print("Could not open the image. Check the path.")
        return

    corners = detect_paper(image)
    rotated, rotated_corners = rotate_paper(image, corners)

    overlay = rotated.copy()
    cv2.polylines(overlay, [rotated_corners.astype(np.int32)], True, (0, 255, 0), 5)

    cropped = crop_paper(rotated, rotated_corners)
    scan = magic_colors(cropped)

    stages = [(1, "input", image), (2, "rotated", rotated), (3, "detected", overlay),
              (4, "cropped", cropped), (5, "scan", scan)]

    filters = {
        "rotate90": rotate_90,
        "grayscale": grayscale,
        "brightness": lambda img: increase_brightness(img, 70),
        "blur": lambda img: blur_image(img, (9, 9)),
    }
    chosen = ["grayscale", "brightness", "blur"]

    number = 6
    for name in chosen:
        stages.append((number, name, filters[name](scan)))
        number += 1

    os.makedirs(OUT_DIR, exist_ok=True)
    for number, name, img in stages:
        path = os.path.join(OUT_DIR, f"{number:02d}_{name}.jpg")
        cv2.imwrite(path, img)
        print(f"[{number}] {name} -> {path} shape={img.shape}")
    print("Done.")
if __name__ == "__main__":
    main()