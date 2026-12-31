import os
import threading
import cv2
import numpy as np
import base64


# =====================================================================
# Model Discovery & Thread-Safe Initialization
# =====================================================================
_DIR = os.path.dirname(os.path.abspath(__file__))
_BASE_DIR = os.path.dirname(_DIR)

_YUNET_CANDIDATES = [
    os.path.join(_DIR, 'models', 'face_detection_yunet_2023mar.onnx'),
    os.path.join(_BASE_DIR, 'data', 'models', 'face_detection_yunet_2023mar.onnx'),
    os.path.join(_BASE_DIR, 'models', 'face_detection_yunet_2023mar.onnx'),
    os.path.join('/app', 'backend', 'models', 'face_detection_yunet_2023mar.onnx'),
    os.path.join('/app', 'data', 'models', 'face_detection_yunet_2023mar.onnx'),
]

_SFACE_CANDIDATES = [
    os.path.join(_DIR, 'models', 'face_recognition_sface_2021dec.onnx'),
    os.path.join(_BASE_DIR, 'data', 'models', 'face_recognition_sface_2021dec.onnx'),
    os.path.join(_BASE_DIR, 'models', 'face_recognition_sface_2021dec.onnx'),
    os.path.join('/app', 'backend', 'models', 'face_recognition_sface_2021dec.onnx'),
    os.path.join('/app', 'data', 'models', 'face_recognition_sface_2021dec.onnx'),
]

_HAAR_CANDIDATES = [
    os.path.join(_DIR, 'models', 'haarcascade_frontalface_default.xml'),
    os.path.join(_BASE_DIR, 'data', 'models', 'haarcascade_frontalface_default.xml'),
    os.path.join('/app', 'backend', 'models', 'haarcascade_frontalface_default.xml'),
    os.path.join(getattr(getattr(cv2, 'data', None), 'haarcascades', ''), 'haarcascade_frontalface_default.xml')
    if hasattr(cv2, 'data') else '',
    'haarcascade_frontalface_default.xml',
]


def _find_first_existing(candidates):
    for p in candidates:
        if p and os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


_YUNET_PATH = _find_first_existing(_YUNET_CANDIDATES)
_SFACE_PATH = _find_first_existing(_SFACE_CANDIDATES)

# Locks to guard OpenCV DNN / YuNet / SFace calls across FastAPI worker threads
_yunet_lock = threading.Lock()
_sface_lock = threading.Lock()

# Initialize YuNet deep-learning face detector (returns bbox + 5 facial landmarks)
detector_yunet = None
if hasattr(cv2, 'FaceDetectorYN_create') and _YUNET_PATH:
    try:
        detector_yunet = cv2.FaceDetectorYN_create(
            _YUNET_PATH, "", (320, 320),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=5000,
        )
        print(f"[face_rec] YuNet deep-learning face detector initialized from {_YUNET_PATH}.")
    except Exception as e:
        print("[face_rec] Could not initialize YuNet detector:", e)
        detector_yunet = None

# Initialize SFace deep-learning face recognizer (128-D normalized embeddings)
sface_engine = None
if hasattr(cv2, 'FaceRecognizerSF_create') and _SFACE_PATH:
    try:
        sface_engine = cv2.FaceRecognizerSF_create(_SFACE_PATH, "")
        print(f"[face_rec] SFace deep-learning face recognizer initialized from {_SFACE_PATH}.")
    except Exception as e:
        print("[face_rec] Could not initialize SFace recognizer:", e)
        sface_engine = None

# Initialize Haar Cascade face detector (secondary fallback if YuNet unavailable)
face_cascade = None
for _p in _HAAR_CANDIDATES:
    if _p and os.path.exists(_p):
        try:
            _clf = cv2.CascadeClassifier(_p)
            if _clf is not None and not _clf.empty():
                face_cascade = _clf
                print(f"[face_rec] Haar cascade initialized from {_p}.")
                break
        except Exception:
            pass


# =====================================================================
# Quality Validation Helpers
# =====================================================================
def validate_face_quality(crop, min_size=32, min_blur=6.0):
    """
    Validates a face crop (grayscale or BGR) to reject unusable detections:
    - extremely small faces
    - heavily blurred non-faces
    - invalid bounding boxes / aspect ratios
    - corrupted, blank, or zero-variance crops
    """
    if crop is None or crop.size == 0:
        return False, "Empty or corrupted crop"

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    if w < min_size or h < min_size:
        return False, f"Face size too small ({w}x{h} < {min_size})"

    aspect_ratio = float(w) / float(h)
    if aspect_ratio < 0.45 or aspect_ratio > 1.75:
        return False, f"Invalid aspect ratio ({aspect_ratio:.2f})"

    std_val = float(np.std(gray))
    mean_val = float(np.mean(gray))
    if std_val < 8.0 or mean_val < 6.0 or mean_val > 250.0:
        return False, f"Insufficient contrast or uniform lighting (std={std_val:.1f}, mean={mean_val:.1f})"

    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur_score < min_blur:
        return False, f"Face crop heavily blurred (Laplacian={blur_score:.1f} < {min_blur})"

    return True, "Valid"


def _compute_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return float(inter) / float(union) if union > 0 else 0.0


def _enhance_color_clahe(bgr_img, clip_limit=2.5):
    """Enhances local illumination on the LAB L-channel while preserving BGR colors."""
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)


def _enhance_gamma(bgr_img, target_lum=0.45):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    gamma = max(1.4, min(2.8, np.log(target_lum) / np.log(max(mean_lum, 1.0) / 255.0)))
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(bgr_img, table)


# =====================================================================
# Multi-Face Detection with 5-Point Facial Landmarks
# =====================================================================
def _detect_yunet_pass(bgr_img, gray_img, score_threshold=0.55, min_size=32, strict_quality=False):
    if detector_yunet is None:
        return []
    h, w = bgr_img.shape[:2]
    if w < min_size or h < min_size:
        return []

    try:
        with _yunet_lock:
            detector_yunet.setInputSize((w, h))
            detector_yunet.setScoreThreshold(float(score_threshold))
            _, raw_faces = detector_yunet.detect(bgr_img)
    except Exception as e:
        print("[face_rec] YuNet detection error:", e)
        return []

    if raw_faces is None or len(raw_faces) == 0:
        return []

    detections = []
    for row in raw_faces:
        score = float(row[14]) if len(row) > 14 else 1.0
        if score < score_threshold:
            continue

        x = max(0, int(round(row[0])))
        y = max(0, int(round(row[1])))
        bw = max(1, min(w - x, int(round(row[2]))))
        bh = max(1, min(h - y, int(round(row[3]))))
        if bw < min_size or bh < min_size:
            continue

        aspect = float(bw) / float(bh)
        if aspect < 0.40 or aspect > 1.85:
            continue

        if strict_quality:
            crop = gray_img[y:y + bh, x:x + bw]
            is_valid, _ = validate_face_quality(crop, min_size=min_size, min_blur=10.0)
            if not is_valid:
                continue

        detections.append({
            "bbox": (x, y, bw, bh),
            "row": np.array(row, dtype=np.float32),
            "score": score,
            "source": "yunet",
        })

    # Sort descending by confidence score
    detections.sort(key=lambda d: d["score"], reverse=True)
    return detections


def _detect_haar_pass(gray_img, min_size=32, strict_quality=False):
    if face_cascade is None or face_cascade.empty():
        return []
    h, w = gray_img.shape[:2]
    try:
        faces = face_cascade.detectMultiScale(
            gray_img,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(min_size, min_size),
        )
    except Exception as e:
        print("[face_rec] Haar cascade detection error:", e)
        return []

    detections = []
    for (x, y, bw, bh) in faces:
        x = max(0, int(x))
        y = max(0, int(y))
        bw = max(1, min(w - x, int(bw)))
        bh = max(1, min(h - y, int(bh)))
        if strict_quality:
            crop = gray_img[y:y + bh, x:x + bw]
            is_valid, _ = validate_face_quality(crop, min_size=min_size, min_blur=10.0)
            if not is_valid:
                continue
        detections.append({
            "bbox": (x, y, bw, bh),
            "row": None,
            "score": 0.60,
            "source": "haar",
        })
    return detections


def detect_faces_with_landmarks(img, min_size=32, score_threshold=0.55, strict_quality=False):
    """
    Detects multiple faces and returns their bounding boxes + YuNet 5-point landmarks.
    Multi-pass illumination recovery ensures backlit or shadowed faces in group shots
    are still found without flooding the detector with false positives:
      - Pass 1: Original BGR image (primary, preserves true colors)
      - Pass 2: LAB-CLAHE enhancement (adds non-overlapping shadowed/backlit faces)
      - Pass 3: Adaptive gamma boost when the frame is dark (mean luminance < 85)
    Returns list of dicts: [{"bbox": (x, y, w, h), "row": np.ndarray|None, "score": float, "source": str}]
    """
    if img is None or img.size == 0:
        return []

    if img.ndim == 2:
        bgr_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        gray_img = img
    else:
        bgr_img = img
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Pass 1: Native YuNet detection on raw frame
    detections = _detect_yunet_pass(
        bgr_img, gray_img, score_threshold=score_threshold,
        min_size=min_size, strict_quality=strict_quality,
    )

    # Pass 2: LAB-CLAHE enhancement to pick up backlit/shadowed faces in multi-person shots
    # Use a slightly higher score bar when merging into an existing detection list to prevent false positives
    try:
        enh_bgr = _enhance_color_clahe(bgr_img, clip_limit=2.5)
        enh_gray = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2GRAY)
        clahe_thresh = score_threshold if len(detections) == 0 else max(score_threshold, 0.65)
        enh_dets = _detect_yunet_pass(
            enh_bgr, enh_gray, score_threshold=clahe_thresh,
            min_size=min_size, strict_quality=strict_quality,
        )
        for cand in enh_dets:
            if not any(_compute_iou(cand["bbox"], existing["bbox"]) > 0.35 for existing in detections):
                detections.append(cand)
    except Exception:
        pass

    # Pass 3: Adaptive gamma illumination recovery for dark scenes when no faces were detected yet
    if len(detections) == 0:
        mean_lum = float(np.mean(gray_img))
        if 5.0 < mean_lum < 85.0:
            try:
                gam_bgr = _enhance_gamma(bgr_img)
                gam_gray = cv2.cvtColor(gam_bgr, cv2.COLOR_BGR2GRAY)
                detections = _detect_yunet_pass(
                    gam_bgr, gam_gray, score_threshold=max(0.50, score_threshold - 0.05),
                    min_size=min_size, strict_quality=strict_quality,
                )
            except Exception:
                pass

    # Fallback: Haar cascade ONLY if YuNet is unavailable
    if detector_yunet is None and len(detections) == 0:
        detections = _detect_haar_pass(gray_img, min_size=min_size, strict_quality=strict_quality)

    # Final NMS pass (guards against duplicate overlapping detections)
    detections.sort(key=lambda d: d["score"], reverse=True)
    kept = []
    for d in detections:
        if not any(_compute_iou(d["bbox"], k["bbox"]) > 0.40 for k in kept):
            kept.append(d)

    # Order left-to-right for deterministic UI display & annotation
    kept.sort(key=lambda d: d["bbox"][0])
    return kept


def detect_faces(img, min_size=32, strict_quality=False):
    """Backwards-compatible detector returning [(x, y, w, h), ...]."""
    dets = detect_faces_with_landmarks(img, min_size=min_size, strict_quality=strict_quality)
    return [d["bbox"] for d in dets]


# =====================================================================
# Face Cropping & Alignment Helpers
# =====================================================================
def extract_padded_face_crop(img, bbox, margin_ratio=0.25):
    """
    Extracts a BGR face crop with surrounding context margin so YuNet can
    re-detect landmarks reliably when reloading from disk.
    """
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
    h_img, w_img = bgr.shape[:2]
    x, y, w, h = bbox
    pad_x = int(round(w * margin_ratio))
    pad_y = int(round(h * margin_ratio))
    x1 = max(0, int(x) - pad_x)
    y1 = max(0, int(y) - pad_y)
    x2 = min(w_img, int(x + w) + pad_x)
    y2 = min(h_img, int(y + h) + pad_y)
    crop = bgr[y1:y2, x1:x2]
    return crop.copy() if crop.size > 0 else bgr.copy()


def align_face_bgr(img, face_row=None, bbox=None, output_size=(112, 112)):
    """
    Produces a canonically aligned BGR face chip (112x112) using SFace's
    5-point similarity transform when landmarks are available.
    """
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img

    if sface_engine is not None and face_row is not None and len(face_row) >= 14:
        try:
            row = np.asarray(face_row, dtype=np.float32).reshape(-1)
            with _sface_lock:
                aligned = sface_engine.alignCrop(bgr, row)
            if aligned is not None and aligned.size > 0:
                return aligned
        except Exception as e:
            print("[face_rec] alignCrop failed, falling back to crop:", e)

    if bbox is not None:
        h_img, w_img = bgr.shape[:2]
        x, y, w, h = bbox
        x = max(0, min(int(x), w_img - 1))
        y = max(0, min(int(y), h_img - 1))
        w = max(1, min(int(w), w_img - x))
        h = max(1, min(int(h), h_img - y))
        crop = bgr[y:y + h, x:x + w]
    else:
        crop = bgr

    if crop.size == 0:
        crop = bgr
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_CUBIC)


def preprocess_face(img, bbox, size=(128, 128)):
    """
    Crops, resizes, and normalizes a face grayscale chip (kept for legacy EigenfaceRecognizer).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h_img, w_img = gray.shape[:2]
    x, y, w, h = bbox
    x = max(0, min(int(x), w_img - 1))
    y = max(0, min(int(y), h_img - 1))
    w = max(1, min(int(w), w_img - x))
    h = max(1, min(int(h), h_img - y))

    cropped = gray[y:y + h, x:x + w]
    if cropped.size == 0:
        cropped = gray

    resized = cv2.resize(cropped, size, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(resized)


# =====================================================================
# Optimal 1-to-1 Multi-Face Identity Assignment
# =====================================================================
def assign_identities(score_matrices, threshold=0.55, margin_threshold=0.06, high_conf_bypass=0.72):
    """
    Performs optimal global 1-to-1 assignment between detected faces and enrolled students.

    Args:
        score_matrices: list of dicts, one per detected face, mapping student_id -> float similarity score
        threshold: minimum similarity score required to accept a match
        margin_threshold: minimum lead over the second-best unassigned student when score < high_conf_bypass
        high_conf_bypass: score above which margin ambiguity check is relaxed

    Returns:
        list of (student_id_or_None, display_score) aligned with score_matrices
    """
    num_faces = len(score_matrices)
    if num_faces == 0:
        return []

    # Collect all candidate (score, face_idx, student_id) pairs that clear threshold
    all_pairs = []
    for f_idx, scores in enumerate(score_matrices):
        for sid, sc in scores.items():
            if sc >= threshold:
                all_pairs.append((float(sc), f_idx, sid))

    # Sort highest similarity first so the strongest face-student match always wins globally
    all_pairs.sort(key=lambda item: item[0], reverse=True)

    assigned_faces = {}
    used_students = set()

    for sc, f_idx, sid in all_pairs:
        if f_idx in assigned_faces or sid in used_students:
            continue

        # Multi-candidate ambiguity check: if another *unassigned* student is nearly tied
        # and confidence isn't decisively high, reject rather than guessing the wrong student.
        if sc < high_conf_bypass:
            runner_up = max(
                (other_sc for other_sid, other_sc in score_matrices[f_idx].items()
                 if other_sid != sid and other_sid not in used_students),
                default=-1.0,
            )
            if runner_up >= 0 and (sc - runner_up) < margin_threshold:
                continue

        assigned_faces[f_idx] = (sid, sc)
        used_students.add(sid)

    # Fill unassigned faces with (None, best_raw_score)
    results = []
    for f_idx, scores in enumerate(score_matrices):
        if f_idx in assigned_faces:
            results.append(assigned_faces[f_idx])
        else:
            best_raw = max(scores.values(), default=0.0)
            results.append((None, float(max(0.0, best_raw))))
    return results


# =====================================================================
# Real Deep-Learning Face Recognizer (SFace 128-D Embeddings)
# =====================================================================
class SFaceRecognizer:
    """
    Deep-learning face recognizer powered by OpenCV SFace (128-D L2-normalized embeddings)
    paired with YuNet 5-point landmark alignment.

    Why this replaces Eigenfaces:
    - Pose, lighting, expression, glasses, and shift invariant (~99.6% LFW accuracy)
    - Fast CPU inference (~10-20 ms per face) with zero extra dependencies
    - Accurate simultaneous multi-face recognition & strict unknown-stranger rejection
    """

    OFFICIAL_COSINE_FLOOR = 0.363  # OpenCV Zoo official SFace cosine threshold
    DEFAULT_THRESHOLD = 0.55

    def __init__(self, engine=None, detector=None):
        self.engine = engine if engine is not None else sface_engine
        self.detector = detector if detector is not None else detector_yunet
        self.student_embeddings = {}   # student_id -> np.ndarray of shape (M, 128), L2-normalized
        self.student_centroids = {}    # student_id -> np.ndarray of shape (128,), L2-normalized
        self.model_type = "sface"

    @property
    def is_available(self):
        return self.engine is not None

    @property
    def enrolled_students(self):
        return sorted(self.student_centroids.keys())

    @property
    def total_samples(self):
        return sum(arr.shape[0] for arr in self.student_embeddings.values())

    @staticmethod
    def _l2_normalize(vec):
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(arr))
        if norm < 1e-10:
            return arr
        return arr / norm

    def extract_embedding(self, bgr_or_gray, face_row=None, bbox=None, allow_unaligned=False):
        """
        Extracts a 128-D L2-normalized SFace embedding from a face image.

        - If `face_row` (YuNet 15-float row with 5 landmarks) is provided, aligns directly.
        - Otherwise pads the image and runs YuNet to recover landmarks before aligning.
        - If `allow_unaligned=False`, returns None when no real face landmarks are found
          (prevents synthetic/cartoon images or objects from polluting the model).
        """
        if self.engine is None or bgr_or_gray is None or bgr_or_gray.size == 0:
            return None

        bgr = cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR) if bgr_or_gray.ndim == 2 else bgr_or_gray

        aligned = None
        if face_row is not None and len(face_row) >= 14:
            aligned = align_face_bgr(bgr, face_row=face_row)
        else:
            # Pad tight crops so YuNet reliably detects landmarks even on 128x128 saved crops
            source = bgr
            if bbox is not None:
                source = extract_padded_face_crop(bgr, bbox, margin_ratio=0.35)
            h, w = source.shape[:2]
            pad = int(max(h, w) * 0.40)
            padded = cv2.copyMakeBorder(source, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

            # Try YuNet detection (two passes: raw + LAB-CLAHE)
            detected_row = None
            if self.detector is not None:
                dets = _detect_yunet_pass(
                    padded, cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY),
                    score_threshold=0.45, min_size=24, strict_quality=False,
                )
                if not dets:
                    enh = _enhance_color_clahe(padded)
                    dets = _detect_yunet_pass(
                        enh, cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY),
                        score_threshold=0.45, min_size=24, strict_quality=False,
                    )
                if dets:
                    best = max(dets, key=lambda d: d["bbox"][2] * d["bbox"][3])
                    detected_row = best["row"]

            if detected_row is not None:
                aligned = align_face_bgr(padded, face_row=detected_row)
            elif allow_unaligned:
                aligned = align_face_bgr(source, face_row=None, output_size=(112, 112))
            else:
                return None

        try:
            with _sface_lock:
                feat = self.engine.feature(aligned)
            if feat is None or feat.size == 0:
                return None
            return self._l2_normalize(feat)
        except Exception as e:
            print("[face_rec] SFace feature extraction error:", e)
            return None

    def train_from_embeddings(self, embeddings_by_student):
        """
        Populates the gallery from {student_id: [128-D embeddings]}.
        """
        new_embs = {}
        new_centroids = {}
        for sid, emb_list in embeddings_by_student.items():
            valid = [self._l2_normalize(e) for e in emb_list if e is not None and np.linalg.norm(e) > 1e-6]
            if not valid:
                continue
            mat = np.vstack(valid).astype(np.float32)
            centroid = self._l2_normalize(np.mean(mat, axis=0))
            sid_str = str(sid)
            new_embs[sid_str] = mat
            new_centroids[sid_str] = centroid

        if not new_centroids:
            return False

        self.student_embeddings = new_embs
        self.student_centroids = new_centroids
        return True

    def train(self, faces_list, labels_list, face_rows=None, allow_unaligned=False):
        """
        Extracts embeddings for each face image and trains the gallery.
        Silently skips non-face / undetectable images unless allow_unaligned=True.
        """
        if not faces_list or not labels_list or self.engine is None:
            return False

        if face_rows is None:
            face_rows = [None] * len(faces_list)

        grouped = {}
        skipped = 0
        for img, label, row in zip(faces_list, labels_list, face_rows):
            emb = self.extract_embedding(img, face_row=row, allow_unaligned=allow_unaligned)
            if emb is None:
                skipped += 1
                print(f"[face_rec] Skipping non-face or unalignable image for label: {label}")
                continue
            grouped.setdefault(str(label), []).append(emb)

        if skipped:
            print(f"[face_rec] Skipped {skipped} non-face/unalignable image(s) during SFace training.")

        return self.train_from_embeddings(grouped)

    def score_all_students(self, query_embedding):
        """
        Returns {student_id: hybrid_cosine_similarity} for all enrolled students.
        Hybrid score = 0.65 * centroid_similarity + 0.35 * best_sample_similarity.
        """
        if query_embedding is None or not self.student_centroids:
            return {}

        q = self._l2_normalize(query_embedding)
        scores = {}
        for sid, centroid in self.student_centroids.items():
            c_sim = float(np.dot(q, centroid))
            samples = self.student_embeddings.get(sid)
            if samples is not None and len(samples) > 0:
                s_sim = float(np.max(samples @ q))
            else:
                s_sim = c_sim
            scores[sid] = 0.65 * c_sim + 0.35 * s_sim
        return scores

    def effective_threshold(self, requested_threshold):
        """Enforces SFace's official minimum floor so strangers are never matched accidentally."""
        try:
            t = float(requested_threshold)
        except (TypeError, ValueError):
            t = self.DEFAULT_THRESHOLD
        return max(self.OFFICIAL_COSINE_FLOOR, min(0.95, t))

    def predict_embedding(self, query_embedding, threshold=None):
        """
        Predicts a single student ID from a 128-D embedding.
        Returns: (matched_student_id_or_None, cosine_distance, similarity_score)
        """
        if query_embedding is None or not self.student_centroids:
            return None, float('inf'), 0.0

        eff_thresh = self.effective_threshold(self.DEFAULT_THRESHOLD if threshold is None else threshold)
        scores = self.score_all_students(query_embedding)
        if not scores:
            return None, float('inf'), 0.0

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_sid, best_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else -1.0

        is_rejected = (
            best_score < eff_thresh or
            (len(ranked) > 1 and best_score < 0.72 and (best_score - second_score) < 0.06)
        )
        cosine_dist = float(1.0 - best_score)
        if is_rejected:
            return None, cosine_dist, float(max(0.0, best_score))
        return best_sid, cosine_dist, float(min(1.0, max(0.0, best_score)))

    def predict(self, face_img, threshold=None, face_row=None, allow_unaligned=False):
        """
        Predicts identity directly from an image (and optional YuNet landmark row).
        Returns: (matched_student_id_or_None, cosine_distance, similarity_score)
        """
        emb = self.extract_embedding(face_img, face_row=face_row, allow_unaligned=allow_unaligned)
        if emb is None:
            return None, float('inf'), 0.0
        return self.predict_embedding(emb, threshold=threshold)

    def check_consistency(self, embeddings, min_pair_sim=0.363):
        """
        Verifies all registration photos belong to the same person.
        Returns (is_consistent, min_similarity, mean_similarity).
        """
        valid = [self._l2_normalize(e) for e in embeddings if e is not None]
        if len(valid) < 2:
            return True, 1.0, 1.0
        sims = []
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                sims.append(float(np.dot(valid[i], valid[j])))
        min_s = float(min(sims))
        mean_s = float(np.mean(sims))
        return (min_s >= min_pair_sim), min_s, mean_s

    def save(self, filepath):
        if not self.student_centroids:
            return False
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)

        unique_ids = sorted(self.student_centroids.keys())
        centroids_mat = np.vstack([self.student_centroids[sid] for sid in unique_ids]).astype(np.float32)

        flat_embs = []
        flat_labels = []
        for sid in unique_ids:
            mat = self.student_embeddings[sid]
            for row in mat:
                flat_embs.append(row)
                flat_labels.append(sid)

        emb_mat = np.vstack(flat_embs).astype(np.float32)
        labels_arr = np.array(flat_labels, dtype=object)
        unique_arr = np.array(unique_ids, dtype=object)

        # Atomic write via temporary file to avoid partial/corrupted model files
        tmp_path = f"{filepath}.tmp.npz"
        try:
            np.savez(
                tmp_path,
                model_type=np.array(["sface"], dtype=object),
                unique_ids=unique_arr,
                centroids=centroids_mat,
                embeddings=emb_mat,
                labels=labels_arr,
            )
            os.replace(tmp_path, filepath)
            return True
        except Exception as e:
            print(f"[face_rec] Error saving SFace model: {e}")
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            return False

    def load(self, filepath):
        if not os.path.exists(filepath):
            return False
        try:
            with np.load(filepath, allow_pickle=True) as data:
                if 'centroids' not in data or 'unique_ids' not in data or 'embeddings' not in data or 'labels' not in data:
                    return False
                unique_ids = [str(s) for s in data['unique_ids']]
                centroids = data['centroids']
                emb_mat = data['embeddings']
                labels = [str(s) for s in data['labels']]

                grouped = {sid: [] for sid in unique_ids}
                for row, lab in zip(emb_mat, labels):
                    grouped.setdefault(lab, []).append(self._l2_normalize(row))

                self.student_embeddings = {
                    sid: np.vstack(rows).astype(np.float32)
                    for sid, rows in grouped.items() if rows
                }
                self.student_centroids = {
                    unique_ids[i]: self._l2_normalize(centroids[i])
                    for i in range(len(unique_ids)) if unique_ids[i] in self.student_embeddings
                }
            return len(self.student_centroids) > 0
        except Exception as e:
            print(f"[face_rec] Error loading SFace model: {e}")
            return False


# =====================================================================
# Legacy Eigenfaces / PCA Recognizer (Preserved for CS50 reference / tests)
# =====================================================================
class EigenfaceRecognizer:
    def __init__(self, num_components=50, img_size=(128, 128)):
        self.num_components = num_components
        self.img_size = img_size
        self.mean_face = None
        self.eigenfaces = None
        self.projections = None
        self.labels = []
        self.class_centroids = {}
        self.class_radii = {}
        self.class_mean_faces = {}
        self.class_img_radii = {}
        self.class_photos = {}
        self.max_recon_error = 22.0

    def train(self, faces_list, labels_list):
        if not faces_list or len(faces_list) == 0:
            return False

        valid_faces = []
        valid_labels = []
        for f, l in zip(faces_list, labels_list):
            if f is None or f.size == 0:
                continue
            if f.shape != self.img_size:
                try:
                    f = cv2.resize(f, self.img_size, interpolation=cv2.INTER_AREA)
                except Exception:
                    continue
            if float(np.std(f)) < 5.0 or float(np.mean(f)) < 5.0:
                continue
            valid_faces.append(f)
            valid_labels.append(l)

        if len(valid_faces) == 0:
            return False

        X = np.array([f.flatten() for f in valid_faces], dtype=np.float32)
        self.labels = list(valid_labels)
        N, D = X.shape
        self.mean_face = np.mean(X, axis=0)
        A = X - self.mean_face
        L = A @ A.T
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        max_eig = float(eigenvalues[0]) if len(eigenvalues) > 0 else 0.0
        if max_eig > 1.0:
            threshold_val = max(1e-4 * max_eig, 1.0)
            valid_k = int(np.sum(eigenvalues > threshold_val))
            k = max(1, min(self.num_components, valid_k))
            U = A.T @ eigenvectors[:, :k]
            norms = np.linalg.norm(U, axis=0)
            norms[norms == 0] = 1e-10
            self.eigenfaces = U / norms
        else:
            self.eigenfaces = np.ones((D, 1), dtype=np.float32) / np.sqrt(D)

        self.projections = A @ self.eigenfaces
        recon_A = self.projections @ self.eigenfaces.T
        train_recon_errors = np.linalg.norm(A - recon_A, axis=1) / np.sqrt(D)
        max_train_recon = float(np.max(train_recon_errors)) if len(train_recon_errors) > 0 else 5.0
        self.max_recon_error = min(max(max_train_recon * 2.0, 15.0), 35.0)

        self.class_centroids = {}
        self.class_radii = {}
        self.class_mean_faces = {}
        self.class_img_radii = {}
        self.class_photos = {}
        for label in set(self.labels):
            indices = [i for i, l in enumerate(self.labels) if l == label]
            class_X = X[indices]
            class_proj = self.projections[indices]
            self.class_photos[label] = class_X
            centroid = np.mean(class_proj, axis=0)
            self.class_centroids[label] = centroid
            dists = np.linalg.norm(class_proj - centroid, axis=1)
            raw_radius = float(np.max(dists)) if len(dists) > 0 else 300.0
            self.class_radii[label] = max(min(raw_radius * 1.5, 1500.0), 400.0)
            mean_img = np.mean(class_X, axis=0)
            self.class_mean_faces[label] = mean_img
            img_dists = np.linalg.norm(class_X - mean_img, axis=1) / np.sqrt(D)
            raw_img_radius = float(np.max(img_dists)) if len(img_dists) > 0 else 15.0
            self.class_img_radii[label] = max(min(raw_img_radius * 1.8, 45.0), 18.0)

        return True

    def predict(self, face_img, threshold=0.50):
        if self.eigenfaces is None or self.mean_face is None or self.projections is None:
            return None, float('inf'), 0.0
        if face_img.shape != self.img_size:
            face_img = cv2.resize(face_img, self.img_size, interpolation=cv2.INTER_AREA)

        q = face_img.flatten().astype(np.float32)
        D = q.shape[0]
        q_norm = (q - float(np.mean(q))) / (float(np.std(q)) + 1e-6)
        q_centered = q - self.mean_face
        q_proj = q_centered @ self.eigenfaces
        q_proj_norm = float(np.linalg.norm(q_proj))
        q_recon_centered = q_proj @ self.eigenfaces.T
        recon_error = float(np.linalg.norm(q_centered - q_recon_centered) / np.sqrt(D))

        distances = np.linalg.norm(self.projections - q_proj, axis=1)
        proj_norms = np.linalg.norm(self.projections, axis=1)
        if q_proj_norm > 1e-6:
            cos_sims = (self.projections @ q_proj) / (proj_norms * q_proj_norm + 1e-10)
        else:
            cos_sims = np.zeros(len(self.projections))

        unique_labels = list(dict.fromkeys(self.labels))
        class_scores = {}
        for l in unique_labels:
            idxs = [i for i, lab in enumerate(self.labels) if lab == l]
            min_d = float(np.min(distances[idxs]))
            photos = self.class_photos.get(str(l))
            if photos is None or len(photos) == 0:
                photos = self.class_photos.get(l)
            if photos is None or len(photos) == 0:
                photos = [self.class_mean_faces[l]] if l in self.class_mean_faces else []

            best_r = -1.0
            min_rmse = float('inf')
            for p in photos:
                p_norm = (p - float(np.mean(p))) / (float(np.std(p)) + 1e-6)
                r = float(np.dot(q_norm, p_norm) / D)
                rmse = float(np.linalg.norm(q - p) / np.sqrt(D))
                best_r = max(best_r, r)
                min_rmse = min(min_rmse, rmse)

            best_c = float(np.max(cos_sims[idxs])) if q_proj_norm > 1e-6 else (1.0 if min_rmse < 15.0 else 0.0)
            class_scores[l] = {"min_d": min_d, "best_c": best_c, "best_r": best_r, "min_rmse": min_rmse}

        sorted_candidates = sorted(
            unique_labels,
            key=lambda l: (class_scores[l]["best_r"], class_scores[l]["best_c"]),
            reverse=True,
        )
        candidate_label = sorted_candidates[0]
        cand_score = class_scores[candidate_label]
        best_r = cand_score["best_r"]
        best_c = cand_score["best_c"]
        min_rmse = cand_score["min_rmse"]
        min_sample_dist = cand_score["min_d"]
        second_r = class_scores[sorted_candidates[1]]["best_r"] if len(sorted_candidates) > 1 else -1.0

        allowable_recon = max(self.max_recon_error, 55.0)
        allowable_dist = max(self.class_radii.get(candidate_label, 1500.0) * 2.0, 4200.0)
        allowable_rmse = 68.0
        is_stranger = (
            best_r < 0.55 or
            best_c < 0.65 or
            min_rmse > allowable_rmse or
            recon_error > allowable_recon or
            min_sample_dist > allowable_dist or
            (len(unique_labels) > 1 and best_r < 0.85 and (best_r - second_r) < 0.04)
        )
        conf_corr = max(0.0, min(1.0, (best_r - 0.45) / 0.50))
        conf_rmse = max(0.0, min(1.0, 1.0 - (min_rmse / allowable_rmse)))
        conf_cos = max(0.0, min(1.0, (best_c - 0.45) / 0.50))
        confidence = float(0.50 * conf_corr + 0.30 * conf_rmse + 0.20 * conf_cos)

        if is_stranger or confidence < threshold:
            return None, min_sample_dist, float(max(0.0, min(0.48, confidence * 0.4)))
        return candidate_label, min_sample_dist, float(confidence)

    def save(self, filepath):
        if self.mean_face is None:
            return False
        dirname = os.path.dirname(filepath)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        labels_arr = np.array(self.labels, dtype=object)
        unique_labels = np.array(list(self.class_centroids.keys()), dtype=object)
        centroids_arr = np.array([self.class_centroids[l] for l in unique_labels])
        radii_arr = np.array([self.class_radii[l] for l in unique_labels])
        templates_arr = np.array([self.class_mean_faces[l] for l in unique_labels])
        img_radii_arr = np.array([self.class_img_radii[l] for l in unique_labels])
        photos_arr = np.array([self.class_photos.get(l, [self.class_mean_faces[l]]) for l in unique_labels], dtype=object)
        if os.path.exists(filepath):
            try:
                os.remove(filepath)
            except Exception:
                pass
        np.savez(
            filepath,
            mean_face=self.mean_face,
            eigenfaces=self.eigenfaces,
            projections=self.projections,
            labels=labels_arr,
            unique_labels=unique_labels,
            centroids=centroids_arr,
            radii=radii_arr,
            templates=templates_arr,
            img_radii=img_radii_arr,
            photos_arr=photos_arr,
            max_recon_error=float(self.max_recon_error),
        )
        return True

    def load(self, filepath):
        if not os.path.exists(filepath):
            return False
        try:
            with np.load(filepath, allow_pickle=True) as data:
                self.mean_face = data['mean_face']
                self.eigenfaces = data['eigenfaces']
                self.projections = data['projections']
                self.labels = list(data['labels'])
                if 'max_recon_error' in data:
                    self.max_recon_error = float(data['max_recon_error'])
                if 'unique_labels' in data and 'centroids' in data:
                    u_labels = list(data['unique_labels'])
                    centroids = data['centroids']
                    radii = data['radii'] if 'radii' in data else [600.0] * len(u_labels)
                    self.class_centroids = {u_labels[i]: centroids[i] for i in range(len(u_labels))}
                    self.class_radii = {u_labels[i]: float(radii[i]) for i in range(len(u_labels))}
                    if 'templates' in data and 'img_radii' in data:
                        templates = data['templates']
                        img_radii = data['img_radii']
                        self.class_mean_faces = {u_labels[i]: templates[i] for i in range(len(u_labels))}
                        self.class_img_radii = {u_labels[i]: float(img_radii[i]) for i in range(len(u_labels))}
                    if 'photos_arr' in data:
                        for l, p in zip(u_labels, data['photos_arr']):
                            self.class_photos[str(l)] = np.array(p, dtype=np.float32)
                    elif hasattr(self, 'class_mean_faces'):
                        for l in u_labels:
                            self.class_photos[str(l)] = np.array([self.class_mean_faces[l]], dtype=np.float32)
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False


# =====================================================================
# Image Encoding / Decoding Helpers
# =====================================================================
def base64_to_cv2(b64_string):
    """Converts a base64 encoded image string to an OpenCV BGR image."""
    if not b64_string:
        return None
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    img_data = base64.b64decode(b64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    return cv2.imdecode(nparr, cv2.IMREAD_COLOR)


def cv2_to_base64(img, format=".jpg", quality=85):
    """Converts an OpenCV image array to a base64 encoded data URI."""
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)] if format.lower() in ('.jpg', '.jpeg') else []
    _, buffer = cv2.imencode(format, img, params)
    b64_string = base64.b64encode(buffer).decode('utf-8')
    mime = "image/png" if format.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64_string}"
