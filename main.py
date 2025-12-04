import os
import cv2
from deepface import DeepFace
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil

# === 🧹 Clean up potentially corrupted RetinaFace weights ===
cache_path = os.path.expanduser("~/.deepface/weights/retinaface.h5")
if os.path.exists(cache_path):
    print("🧹 Removing RetinaFace weight file (to force clean reload)...")
    os.remove(cache_path)

# === Fix RetinaFace loading for all DeepFace versions ===
print("🔧 Initializing RetinaFace detector...")
try:
    from deepface.models import FaceDetector
    FaceDetector.build_model("retinaface")
    print("✅ RetinaFace model preloaded (FaceDetector mode).")
except Exception:
    try:
        DeepFace.extract_faces(
            img_path=None,
            detector_backend="retinaface",
            enforce_detection=False
        )
        print("✅ RetinaFace initialized via DeepFace fallback.")
    except Exception as e:
        print("⚠️ Warning: RetinaFace initialization failed:", str(e))


# === Configuration ===
input_folder = r"D:\EDGE 2025\Edge Data\December\3-12-2025\Bay 2\Folder"
output_folder = r"D:\EDGE 2025\Edge Data\December\3-12-2025\Bay 2\Selected"
os.makedirs(output_folder, exist_ok=True)

detector_backend = "retinaface"
valid_images = []

DEBUG = False  # set True to see why faces/images are rejected


# === Helper: get all image paths grouped by folder ===
def get_images_by_folder(root):
    """
    Returns a dict: {folder_path: [image_path, ...]}
    Only folders that actually contain images are included.
    """
    folders = {}
    for folder, _, files in os.walk(root):
        imgs = [
            os.path.join(folder, f)
            for f in files
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        if imgs:
            folders[folder] = imgs
    return folders


# === Helper: crop person ROI using HOG (used in recheck only) ===
def get_person_roi(img, file_name=""):
    """
    Detects a person in the image and returns a cropped ROI.
    If no person is found or crop is invalid, returns the original image.
    """
    h_img, w_img = img.shape[:2]

    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    rects, _ = hog.detectMultiScale(
        img,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05
    )

    if len(rects) == 0:
        if DEBUG:
            print(f"[PERSON] {file_name} - no person detected, using full image.")
        return img

    # largest detected person
    x, y, w, h = max(rects, key=lambda r: r[2] * r[3])

    margin = 0.1
    x0 = max(int(x - w * margin), 0)
    y0 = max(int(y - h * margin), 0)
    x1 = min(int(x + w * (1 + margin)), w_img)
    y1 = min(int(y + h * (1 + margin)), h_img)

    if x1 <= x0 or y1 <= y0:
        if DEBUG:
            print(f"[PERSON] {file_name} - invalid crop, using full image.")
        return img

    cropped = img[y0:y1, x0:x1]
    if cropped.size == 0:
        if DEBUG:
            print(f"[PERSON] {file_name} - empty crop, using full image.")
        return img

    if DEBUG:
        print(f"[PERSON] {file_name} - cropped ROI: x={x0}, y={y0}, w={x1-x0}, h={y1-y0}")
    return cropped


# === Core detection logic on a given image array (shared by both passes) ===
def run_face_rules_on_image_array(img, file_name=""):
    """
    Apply your existing strict rules on a given image array.
    Returns True if the image passes and should be moved, else False.
    """

    # DeepFace face detection
    try:
        detections = DeepFace.extract_faces(
            img_path=img,
            detector_backend=detector_backend,
            enforce_detection=False
        )
    except Exception as e:
        if DEBUG:
            print(f"[DEEPFACE] {file_name} - Exception: {e}")
        return False

    if len(detections) == 0:
        if DEBUG:
            print(f"[DETECT] {file_name} - No faces detected.")
        return False

    h_img, w_img = img.shape[:2]

    # Border bands (outer & inner)
    border_tolerance = int(min(w_img, h_img) * 0.05)   # ~5% of min side
    inner_tolerance = max(border_tolerance // 3, 1)    # ~1.5–2%

    if DEBUG:
        print(f"\n[IMAGE] {file_name} size={w_img}x{h_img}, "
              f"faces={len(detections)}, border_tol={border_tolerance}, "
              f"inner_tol={inner_tolerance}")

    num_faces = len(detections)

    for det in detections:
        region = det.get("facial_area", {})
        if not all(k in region for k in ("x", "y", "w", "h")):
            continue

        x, y, w, h = region["x"], region["y"], region["w"], region["h"]

        if DEBUG:
            print(f"  [FACE] box x={x}, y={y}, w={w}, h={h}")

        # --- 1) Minimum size relative to image ---
        if w < w_img * 0.03 or h < h_img * 0.03:
            if DEBUG:
                print("    -> REJECT: face too small (dimension filter)")
            continue

        # --- 2) Aspect ratio sanity ---
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.4 or aspect_ratio > 2.0:
            if DEBUG:
                print(f"    -> REJECT: bad aspect ratio (ar={aspect_ratio:.2f})")
            continue

        # --- 3) Face area ratio ---
        face_area_ratio = (w * h) / (w_img * h_img)
        if DEBUG:
            print(f"    area_ratio={face_area_ratio:.5f}")
        if face_area_ratio < 0.003:
            if DEBUG:
                print("    -> REJECT: face area too small")
            continue

        # --- 4) Vertical position (face roughly in upper 85% of frame) ---
        cy = y + h / 2.0
        cy_norm = cy / h_img
        if not (0.05 <= cy_norm <= 0.85):
            if DEBUG:
                print(f"    -> REJECT: face center too low/high (cy_norm={cy_norm:.2f})")
            continue

        # also horizontal center for later use
        cx = x + w / 2.0
        cx_norm = cx / w_img

        # --- 5) Border rule (two-stage to avoid cutting good close-ups) ---
        near_edge = (
            x <= border_tolerance or
            y <= border_tolerance or
            (x + w) >= (w_img - border_tolerance) or
            (y + h) >= (h_img - border_tolerance)
        )
        if near_edge:
            very_close = (
                x < inner_tolerance or
                y < inner_tolerance or
                (x + w) > (w_img - inner_tolerance) or
                (y + h) > (h_img - inner_tolerance)
            )
            if very_close:
                if DEBUG:
                    print("    -> REJECT: face too close to image border")
                continue

        # --- 6) EYE CHECK: ensure it's a real front/side face, not back of head ---
        x0 = max(int(x), 0)
        y0 = max(int(y), 0)
        x1 = min(int(x + w), w_img)
        y1 = min(int(y + h), h_img)

        if x1 <= x0 or y1 <= y0:
            if DEBUG:
                print("    -> REJECT: invalid crop for face ROI")
            continue

        face_roi = img[y0:y1, x0:x1]
        if face_roi.size == 0:
            if DEBUG:
                print("    -> REJECT: empty face ROI")
            continue

        # Only run eye detection on reasonably-sized ROIs
        if face_roi.shape[0] < 40 or face_roi.shape[1] < 40:
            if DEBUG:
                print("    -> REJECT: face ROI too small for reliable eye detection")
            continue

        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        h_roi, w_roi = gray.shape

        # Look for eyes only in the upper 60% of the face ROI
        upper_gray = gray[0:int(h_roi * 0.6), :]

        # Eyes should be a decent fraction of the face width/height
        min_eye_w = max(int(w_roi * 0.15), 16)
        min_eye_h = max(int(h_roi * 0.15), 16)

        local_eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )
        if local_eye_cascade.empty():
            if DEBUG:
                print("    -> REJECT: failed to load eye cascade")
            continue

        try:
            eyes = local_eye_cascade.detectMultiScale(
                upper_gray,
                scaleFactor=1.1,
                minNeighbors=6,          # stricter → fewer false positives
                minSize=(min_eye_w, min_eye_h)
            )
        except cv2.error as e:
            if DEBUG:
                print(f"    -> REJECT: OpenCV cascade error: {e}")
            continue

        eye_count = len(eyes)

        # ---------- NEW EYE LOGIC ----------
        # 0 eyes => always reject
        if eye_count == 0:
            if DEBUG:
                print("    -> REJECT: no eyes detected (likely back view)")
            continue

        # 1 eye => only allow when:
        # - face is relatively big, and
        # - single central person (typical catalog / 3/4 shot)
        if eye_count == 1:
            big_face = face_area_ratio >= 0.005  # tune if needed
            central = (0.2 <= cx_norm <= 0.8 and 0.05 <= cy_norm <= 0.7)
            single_person = (num_faces == 1)

            if not (big_face and central and single_person):
                if DEBUG:
                    print("    -> REJECT: 1 eye but not big/central/single-person")
                continue
            else:
                if DEBUG:
                    print("    -> ACCEPT: 1 eye but big central catalog face")
        # 2 or more eyes: fine, just fall through
        # ---------- END NEW EYE LOGIC ----------

        # ✅ Passed all checks
        return True

    # No face passed
    return False


# === Wrapper: first-pass on full image ===
def process_image_full(file_path):
    file_name = os.path.basename(file_path)
    img = cv2.imread(file_path)
    if img is None:
        if DEBUG:
            print(f"[LOAD] {file_name} - Could not read image.")
        return None

    if run_face_rules_on_image_array(img, file_name=file_name):
        save_path = os.path.join(output_folder, file_name)
        try:
            shutil.move(file_path, save_path)
            print(f"📦 Moved (full): {file_name}")
        except Exception as e:
            print(f"⚠️ Failed to move {file_name}: {e}")
        return file_name

    return None


# === Wrapper: recheck on person-cropped image ===
def process_image_cropped(file_path):
    file_name = os.path.basename(file_path)
    img = cv2.imread(file_path)
    if img is None:
        if DEBUG:
            print(f"[LOAD] {file_name} - Could not read image (recheck).")
        return None

    person_img = get_person_roi(img, file_name=file_name)

    if run_face_rules_on_image_array(person_img, file_name=file_name + " [ROI]"):
        save_path = os.path.join(output_folder, file_name)
        try:
            shutil.move(file_path, save_path)
            print(f"📦 Moved (cropped recheck): {file_name}")
        except Exception as e:
            print(f"⚠️ Failed to move {file_name}: {e}")
        return file_name

    return None


# === Process folders with "3 images => OK, else recheck" logic ===

folders = get_images_by_folder(input_folder)
print(f"\n📁 Found {len(folders)} folders with images under input folder.\n")

num_threads = min(8, os.cpu_count() or 4)

for folder_path, image_paths in folders.items():
    print(f"\n===== Processing folder: {folder_path} =====")
    print(f"Found {len(image_paths)} images in this folder.")

    selected_in_folder = []

    # ---- First pass (full images) ----
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_image_full, p): p for p in image_paths}

        for future in as_completed(futures):
            result = future.result()
            file_name = os.path.basename(futures[future])
            if result:
                print(f"✅ Proper face detected (1st pass, full): {file_name}")
                selected_in_folder.append(file_name)
                valid_images.append(file_name)
            else:
                print(f"❌ Skipped (1st pass, no proper face): {file_name}")

    print(f"📊 Folder summary (1st pass): {len(selected_in_folder)} images selected.")

    # If exactly 3 images were selected, this folder is done
    if len(selected_in_folder) == 3:
        print("✅ Exactly 3 images selected in this folder. No recheck needed.")
        continue

    # ---- Recheck this folder: person-cropped images ----
    remaining_images = [
        p for p in image_paths
        if os.path.exists(p)  # not moved yet
    ]

    if not remaining_images:
        print("ℹ️ No remaining images to recheck in this folder.")
        continue

    print(f"🔁 Rechecking folder (2nd pass, cropped) on {len(remaining_images)} remaining images...")

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {executor.submit(process_image_cropped, p): p for p in remaining_images}

        for future in as_completed(futures):
            result = future.result()
            file_name = os.path.basename(futures[future])
            if result:
                print(f"✅ Proper face detected (2nd pass, cropped): {file_name}")
                selected_in_folder.append(file_name)
                valid_images.append(file_name)
            else:
                print(f"❌ Skipped (2nd pass, cropped, no proper face): {file_name}")

    print(f"📊 Folder summary after recheck: {len(selected_in_folder)} total images selected.")

# === Global Summary ===
print("\n✅ Final valid face images (all folders):")
for img_name in valid_images:
    print(img_name)

print(f"\n🎯 Total valid faces moved: {len(valid_images)}")
