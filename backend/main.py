import os
import sys

# Ensure backend directory is in sys.path
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import datetime
import shutil
import time
import threading
import cv2
import numpy as np
import uvicorn
from zoneinfo import ZoneInfo
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

import face_rec
import database

# Initialize database
database.init_db()

# Create directories for face images and models
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES_DIR = os.path.join(BASE_DIR, 'data', 'faces')
MODELS_DIR = os.path.join(BASE_DIR, 'data', 'models')
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Auto-seed bundled models if missing in data/models (e.g. fresh container / empty volume mount)
bundled_models_dir = os.path.join(backend_dir, 'models')
if os.path.exists(bundled_models_dir):
    for mfile in os.listdir(bundled_models_dir):
        target = os.path.join(MODELS_DIR, mfile)
        if not os.path.exists(target) or os.path.getsize(target) == 0:
            try:
                shutil.copyfile(os.path.join(bundled_models_dir, mfile), target)
                print(f"[main] Seeded missing model: {mfile}")
            except Exception as e:
                print(f"[main] Error seeding model {mfile}: {e}")

SFACE_MODEL_PATH = os.path.join(MODELS_DIR, 'model_sface.npz')
PCA_MODEL_PATH = os.path.join(MODELS_DIR, 'model_pca.npz')

app = FastAPI(title="AI Attendance System API")

# CORS middleware for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global recognizer instance: prefer real SFace deep-learning recognizer
USE_SFACE = face_rec.sface_engine is not None
if USE_SFACE:
    recognizer = face_rec.SFaceRecognizer()
    MODEL_PATH = SFACE_MODEL_PATH
else:
    print("[main] WARNING: SFace model unavailable, falling back to EigenfaceRecognizer.")
    recognizer = face_rec.EigenfaceRecognizer(num_components=50, img_size=(128, 128))
    MODEL_PATH = PCA_MODEL_PATH

_model_lock = threading.Lock()
_last_saved_cache = None


class TemporalAttendanceTracker:
    """
    Stabilizes face recognition over consecutive frames.
    Requires an identity to be recognized in at least `required_consecutive` frames
    before saving attendance to SQLite. Prevents single-frame glitches from marking
    students and avoids redundant DB writes for students already marked today.
    """

    def __init__(self, required_consecutive=2, timeout_seconds=3.0):
        self.required_consecutive = required_consecutive
        self.timeout_seconds = timeout_seconds
        self.candidate_streaks = {}  # student_id -> {"count": int, "last_seen": float}
        self.marked_today = {}       # (student_id, date_str) -> {"time": str, "status": str}
        self.current_date = None
        self._lock = threading.Lock()

    def sync_from_db(self, date_str):
        """Loads already-marked Present/Late entries for date_str from SQLite."""
        marked_map = database.get_today_marked_map(date_str)
        with self._lock:
            self.current_date = date_str
            # Keep only entries for current date and populate from DB
            self.marked_today = {
                k: v for k, v in self.marked_today.items() if k[1] == date_str
            }
            for sid, info in marked_map.items():
                self.marked_today[(sid, date_str)] = info

    def ensure_date(self, date_str):
        if self.current_date != date_str:
            self.sync_from_db(date_str)

    def get_streak(self, sid):
        with self._lock:
            data = self.candidate_streaks.get(sid)
            return int(data["count"]) if data else 0

    def get_marked_info(self, sid, date_str):
        with self._lock:
            return self.marked_today.get((sid, date_str))

    def record_marked(self, sid, date_str, time_str, status):
        with self._lock:
            self.marked_today[(sid, date_str)] = {"time": time_str, "status": status}

    def update(self, recognized_student_ids, today_str):
        """
        Updates streaks for recognized student IDs in the current frame.
        Returns list of student_ids that just reached `required_consecutive`
        and have NOT yet been marked on `today_str`.
        """
        self.ensure_date(today_str)
        now = time.time()
        ready_to_mark = []
        unique_ids = list(dict.fromkeys(recognized_student_ids))

        with self._lock:
            # Age out stale streaks
            stale_keys = [
                sid for sid, data in self.candidate_streaks.items()
                if now - data["last_seen"] > self.timeout_seconds
            ]
            for sid in stale_keys:
                del self.candidate_streaks[sid]

            for sid in unique_ids:
                if sid not in self.candidate_streaks:
                    self.candidate_streaks[sid] = {"count": 1, "last_seen": now}
                else:
                    self.candidate_streaks[sid]["count"] += 1
                    self.candidate_streaks[sid]["last_seen"] = now

                streak = self.candidate_streaks[sid]["count"]
                already_marked = (sid, today_str) in self.marked_today
                if streak >= self.required_consecutive and not already_marked:
                    ready_to_mark.append(sid)

            # Gradually decay streaks for students absent from this frame
            current_set = set(unique_ids)
            for sid in list(self.candidate_streaks.keys()):
                if sid not in current_set and (sid, today_str) not in self.marked_today:
                    new_count = max(0, self.candidate_streaks[sid]["count"] - 1)
                    if new_count == 0:
                        del self.candidate_streaks[sid]
                    else:
                        self.candidate_streaks[sid]["count"] = new_count

        return ready_to_mark

    def reset(self):
        with self._lock:
            self.candidate_streaks.clear()
            self.marked_today.clear()
            # Set to today so update() doesn't immediately re-populate during isolated tests
            self.current_date = database.get_ist_today().isoformat()


temporal_tracker = TemporalAttendanceTracker(required_consecutive=2, timeout_seconds=3.0)


def _resolve_photo_path(raw_path, student_id):
    if raw_path and os.path.exists(raw_path):
        return raw_path
    # Handle Windows-style paths (e.g. D:\...\face_1.png) when running on Linux/Docker
    fname = raw_path.replace('\\', '/').rstrip('/').split('/')[-1] if raw_path else ""
    if fname:
        candidate = os.path.join(FACES_DIR, str(student_id).replace('/', '_').replace('\\', '_'), fname)
        if os.path.exists(candidate):
            return candidate
    return None


def _collect_training_images():
    """
    Collects student face images from student_photos records in SQLite,
    preserving full color BGR so SFace gets peak accuracy on new enrollments
    while supporting legacy grayscale crops transparently.
    """
    faces_list = []
    labels_list = []
    seen_paths = set()

    photos = database.get_all_student_photos()
    for p in photos:
        sid = str(p['student_id'])
        path = _resolve_photo_path(p['photo_path'], sid)
        if not path:
            continue
        real_path = os.path.normpath(os.path.abspath(path))
        if real_path in seen_paths:
            continue
        seen_paths.add(real_path)

        if USE_SFACE:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                faces_list.append(img)
                labels_list.append(sid)
        else:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None and img.size > 0:
                faces_list.append(cv2.equalizeHist(img))
                labels_list.append(sid)

    return faces_list, labels_list


def load_and_train_recognizer(force: bool = False):
    global recognizer, _last_saved_cache
    with _model_lock:
        if not force and os.path.exists(MODEL_PATH):
            if recognizer.load(MODEL_PATH):
                engine_name = "SFace" if USE_SFACE else "Eigenfaces"
                if USE_SFACE:
                    print(
                        f"[main] Loaded pre-trained {engine_name} model: "
                        f"{len(recognizer.enrolled_students)} student(s), "
                        f"{recognizer.total_samples} embedding(s)."
                    )
                else:
                    print("[main] Loaded pre-trained PCA model successfully.")
                return True

        print(f"[main] Training {'SFace' if USE_SFACE else 'PCA'} model from verified database photos...")
        faces_list, labels_list = _collect_training_images()

        if len(faces_list) > 0:
            if USE_SFACE:
                new_rec = face_rec.SFaceRecognizer()
                trained = new_rec.train(faces_list, labels_list, allow_unaligned=False)
                if trained and new_rec.save(MODEL_PATH):
                    recognizer = new_rec
                    print(
                        f"[main] SFace model trained on {new_rec.total_samples} verified face embedding(s) "
                        f"for {len(new_rec.enrolled_students)} student(s): {new_rec.enrolled_students}"
                    )
                    return True
            else:
                new_rec = face_rec.EigenfaceRecognizer(num_components=50, img_size=(128, 128))
                if new_rec.train(faces_list, labels_list) and new_rec.save(MODEL_PATH):
                    recognizer = new_rec
                    print(
                        f"[main] PCA model trained on {len(faces_list)} images "
                        f"for {len(set(labels_list))} students."
                    )
                    return True

        print("[main] Model training skipped or failed (insufficient verified face images).")
        return False


def _refresh_last_saved_cache():
    global _last_saved_cache
    _last_saved_cache = database.get_last_saved_attendance()
    return _last_saved_cache


def _get_student_info_map():
    conn = database.get_db_connection()
    rows = conn.execute('SELECT student_id, name, course_section FROM students').fetchall()
    conn.close()
    return {
        str(r['student_id']): {
            'name': r['name'] or str(r['student_id']),
            'course_section': r['course_section'] or '',
        }
        for r in rows
    }


def _draw_face_banner(img, x, y, w, h, line1, line2, color_bgr):
    """Draws a crisp bounding box and edge-safe 2-line label banner."""
    img_h, img_w = img.shape[:2]
    cv2.rectangle(img, (x, y), (x + w, y + h), color_bgr, 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale1, scale2 = 0.48, 0.40
    (tw1, th1), _ = cv2.getTextSize(line1, font, scale1, 1)
    (tw2, th2), _ = cv2.getTextSize(line2, font, scale2, 1)
    banner_w = max(w, max(tw1, tw2) + 12)
    banner_h = th1 + th2 + 16

    bx1 = max(0, min(x, img_w - banner_w))
    bx2 = min(img_w, bx1 + banner_w)
    if y - banner_h >= 0:
        by1, by2 = y - banner_h, y
    else:
        by1, by2 = min(img_h - banner_h, y + h), min(img_h, y + h + banner_h)

    cv2.rectangle(img, (bx1, by1), (bx2, by2), color_bgr, -1)
    cv2.putText(img, line1, (bx1 + 6, by1 + th1 + 5), font, scale1, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(img, line2, (bx1 + 6, by1 + th1 + th2 + 11), font, scale2, (255, 255, 255), 1, cv2.LINE_AA)


# Initialize model, temporal tracker, and last-saved cache once on module load
load_and_train_recognizer(force=False)
temporal_tracker.sync_from_db(database.get_ist_today().isoformat())
_refresh_last_saved_cache()


# Pydantic schemas
class RegisterRequest(BaseModel):
    student_id: str
    name: str
    course_section: Optional[str] = ""
    department: Optional[str] = "BCA"
    photos: List[str]  # 5 base64 encoded images


class SettingsUpdateRequest(BaseModel):
    threshold: float
    late_threshold: int
    camera_source: str
    email_alerts: bool
    database_path: str


class CourseCreateRequest(BaseModel):
    department: str
    name: str
    semester: Optional[str] = ""
    section: Optional[str] = ""


class ManualStudentRequest(BaseModel):
    student_id: str
    name: str
    department: str
    course_section: Optional[str] = ""


class StudentUpdateRequest(BaseModel):
    name: Optional[str] = None
    department: Optional[str] = None
    course_section: Optional[str] = None


# =====================================================================
# API Routes
# =====================================================================

@app.get("/api/departments")
def list_departments():
    """Returns official IGNTU Amarkantak department catalog with student and course counts."""
    try:
        return {"departments": database.get_departments()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/courses")
def list_courses(department: str = "All"):
    """Returns manually added & default courses/semesters with live student counts."""
    try:
        return {"courses": database.get_courses(department=department)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/courses")
def create_course(req: CourseCreateRequest):
    ok, result = database.add_course(
        department=req.department,
        name=req.name,
        semester=req.semester or "",
        section=req.section or "",
    )
    if not ok:
        raise HTTPException(status_code=400, detail=result)
    return {"course": result, "message": f"Added '{result['label']}' to {result['department']}."}


@app.delete("/api/courses/{course_id}")
def remove_course(course_id: int):
    deleted = database.delete_course(course_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Course not found.")
    return {"message": "Course removed."}


@app.get("/api/dashboard/stats")
def get_dashboard_stats(department: str = "All"):
    try:
        return database.get_dashboard_stats(department=department)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/attendance/today")
def get_today_attendance(department: str = "All"):
    try:
        return database.get_today_attendance(department=department)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/attendance/last")
def get_last_attendance(department: str = "All"):
    """Returns the most recently saved Present/Late attendance record from SQLite."""
    try:
        return {"last_saved": database.get_last_saved_attendance(department=department)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/students")
def list_students(department: str = "All", course: str = "All"):
    """Lists all students, saved face photo counts, department, course/semester, and active recognition status."""
    try:
        enrolled_set = set(recognizer.enrolled_students) if USE_SFACE else set(str(l) for l in (recognizer.labels or []))
        students = database.get_enrolled_students(department=department, course=course)
        for s in students:
            s["model_enrolled"] = s["student_id"] in enrolled_set
            if USE_SFACE and s["student_id"] in recognizer.student_embeddings:
                s["embedding_count"] = int(recognizer.student_embeddings[s["student_id"]].shape[0])
            else:
                s["embedding_count"] = s["photo_count"] if s["model_enrolled"] else 0
        return {
            "students": students,
            "enrolled_count": sum(1 for s in students if s["model_enrolled"]),
            "total_enrolled_global": len(enrolled_set),
            "engine": "SFace" if USE_SFACE else "Eigenfaces",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/students/manual")
def create_manual_student(req: ManualStudentRequest):
    """Adds a student manually into a department/course roster before face enrollment."""
    ok, result = database.add_manual_student(
        student_id=req.student_id,
        name=req.name,
        department=req.department,
        course_section=req.course_section or "",
    )
    if not ok:
        raise HTTPException(status_code=400, detail=result)
    return {"student": result, "message": f"Added {result['name']} ({result['student_id']}) to {result['department']}."}


@app.put("/api/students/{student_id}")
def update_student(student_id: str, req: StudentUpdateRequest):
    """Reassigns a student's name, department, or course/semester."""
    ok, result = database.update_student_assignment(
        student_id=student_id,
        name=req.name,
        department=req.department,
        course_section=req.course_section,
    )
    if not ok:
        raise HTTPException(status_code=404, detail=result)
    return {"student": result, "message": f"Updated {result['name']}."}


@app.delete("/api/students/{student_id}")
def remove_student(student_id: str):
    """Removes a student from the roster and clears their attendance/photo rows."""
    deleted = database.delete_student(student_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Student not found.")
    return {"message": f"Removed student {student_id}."}


@app.get("/api/model/status")
def get_model_status():
    settings = database.get_settings()
    req_thresh = float(settings.get("threshold", 0.55))
    if USE_SFACE:
        return {
            "engine": "SFace (Deep Learning 128-D)",
            "detector": "YuNet (5-point landmarks)",
            "enrolled_students": recognizer.enrolled_students,
            "enrolled_count": len(recognizer.enrolled_students),
            "total_embeddings": recognizer.total_samples,
            "configured_threshold": req_thresh,
            "effective_threshold": recognizer.effective_threshold(req_thresh),
            "model_path": MODEL_PATH,
        }
    return {
        "engine": "Eigenfaces (PCA fallback)",
        "detector": "YuNet / Haar Cascade",
        "enrolled_students": sorted(set(str(l) for l in (recognizer.labels or []))),
        "enrolled_count": len(set(str(l) for l in (recognizer.labels or []))),
        "total_embeddings": len(recognizer.labels or []),
        "configured_threshold": req_thresh,
        "effective_threshold": req_thresh,
        "model_path": MODEL_PATH,
    }


@app.post("/api/students/register")
def register_student(req: RegisterRequest):
    if len(req.photos) != 5:
        raise HTTPException(status_code=400, detail="Exactly 5 photos are required.")

    sid_clean = req.student_id.strip()
    name_clean = req.name.strip()
    if not sid_clean or not name_clean:
        raise HTTPException(status_code=400, detail="Student ID and Full Name are required.")

    safe_sid = sid_clean.replace('/', '_')
    student_dir = os.path.join(FACES_DIR, safe_sid)

    saved_crops = []
    extracted_embeddings = []

    for idx, b64_img in enumerate(req.photos):
        try:
            img = face_rec.base64_to_cv2(b64_img)
            if img is None or img.size == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Photo {idx + 1} could not be decoded. Please provide valid image data.",
                )

            detections = face_rec.detect_faces_with_landmarks(
                img, min_size=40, score_threshold=0.55, strict_quality=False
            )

            if len(detections) == 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"No clear face detected in photo {idx + 1}. Please face the camera directly with good lighting.",
                )

            if len(detections) > 1:
                largest = max(detections, key=lambda d: d["bbox"][2] * d["bbox"][3])
                max_area = largest["bbox"][2] * largest["bbox"][3]
                dominant = [d for d in detections if (d["bbox"][2] * d["bbox"][3]) >= 0.35 * max_area]
                if len(dominant) == 1:
                    detections = dominant
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Multiple faces ({len(detections)}) detected in photo {idx + 1}. Only one person should be in frame during registration.",
                    )

            det = detections[0]
            bbox = det["bbox"]
            x, y, bw, bh = bbox
            raw_crop = img[y:y + bh, x:x + bw]
            is_valid, reason = face_rec.validate_face_quality(raw_crop, min_size=40, min_blur=8.0)
            if not is_valid:
                raise HTTPException(
                    status_code=400,
                    detail=f"Photo {idx + 1} failed quality check ({reason}). Please hold still with good lighting.",
                )

            if USE_SFACE:
                emb = recognizer.extract_embedding(img, face_row=det["row"], bbox=bbox, allow_unaligned=False)
                if emb is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Could not extract facial features from photo {idx + 1}. Please try a clearer frontal photo.",
                    )
                extracted_embeddings.append(emb)
                # Store full-color padded crop so landmarks & color stay intact for future retraining
                padded_crop = face_rec.extract_padded_face_crop(img, bbox, margin_ratio=0.35)
                saved_crops.append(padded_crop)
            else:
                saved_crops.append(face_rec.preprocess_face(img, bbox))
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Error analyzing registration photo {idx + 1}: {str(e)}")

    # Ensure all 5 photos actually belong to the SAME person
    if USE_SFACE and len(extracted_embeddings) >= 2:
        is_same, min_sim, mean_sim = recognizer.check_consistency(extracted_embeddings, min_pair_sim=0.363)
        if not is_same:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Captured photos do not appear to show the same person "
                    f"(min similarity {min_sim * 100:.1f}%, avg {mean_sim * 100:.1f}%). "
                    f"Please recapture 5 clear photos of '{name_clean}' alone."
                ),
            )

    # All 5 photos verified! Clean previous photos on disk & database
    os.makedirs(student_dir, exist_ok=True)
    for fname in os.listdir(student_dir):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            try:
                os.remove(os.path.join(student_dir, fname))
            except Exception:
                pass

    database.delete_student_photos(sid_clean)

    dept_clean = (req.department or '').strip() or database.infer_department_from_course(req.course_section)
    success = database.add_student(sid_clean, name_clean, req.course_section, department=dept_clean)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save student record to database.")

    for idx, crop_img in enumerate(saved_crops):
        photo_path = os.path.join(student_dir, f"face_{idx + 1}.png")
        cv2.imwrite(photo_path, crop_img)
        database.add_student_photo(sid_clean, photo_path)

    # Retrain cleanly so the new student is immediately active for recognition
    load_and_train_recognizer(force=True)
    return {
        "message": f"Student '{name_clean}' ({dept_clean}) registered successfully with 5 verified SFace encodings.",
        "student_id": sid_clean,
        "department": dept_clean,
        "engine": "SFace" if USE_SFACE else "Eigenfaces",
    }


@app.post("/api/process_frame")
def process_frame(payload: dict = Body(...)):
    global _last_saved_cache
    frame_b64 = payload.get("frame")
    if not frame_b64:
        raise HTTPException(status_code=400, detail="No frame data provided.")

    try:
        img = face_rec.base64_to_cv2(frame_b64)
        if img is None or img.size == 0:
            return {
                "face_detected": False,
                "faces_count": 0,
                "recognized_count": 0,
                "unknown_count": 0,
                "newly_marked": [],
                "last_saved_attendance": _last_saved_cache,
                "recognitions": [],
                "recognition": None,
                "annotated_frame": frame_b64,
            }

        detections = face_rec.detect_faces_with_landmarks(
            img, min_size=32, score_threshold=0.55, strict_quality=False
        )

        # System settings & IST clock
        settings = database.get_settings()
        threshold_setting = float(settings.get('threshold', 0.55))
        late_threshold_mins = int(settings.get('late_threshold', 15))

        tz = ZoneInfo("Asia/Kolkata")
        now = datetime.datetime.now(tz)
        today_str = database.get_ist_today().isoformat()
        class_start = now.replace(hour=10, minute=15, second=0, microsecond=0)
        late_cutoff = class_start + datetime.timedelta(minutes=late_threshold_mins)
        current_status = 'Late' if now > late_cutoff else 'Present'
        time_str = now.strftime('%H:%M')

        if len(detections) == 0:
            return {
                "face_detected": False,
                "faces_count": 0,
                "recognized_count": 0,
                "unknown_count": 0,
                "newly_marked": [],
                "last_saved_attendance": _last_saved_cache,
                "recognitions": [],
                "recognition": None,
                "annotated_frame": face_rec.cv2_to_base64(img),
            }

        # 1. Independently compute similarity scores for EVERY detected face
        with _model_lock:
            active_rec = recognizer

        score_matrices = []
        if USE_SFACE:
            eff_thresh = active_rec.effective_threshold(threshold_setting)
            for det in detections:
                emb = active_rec.extract_embedding(
                    img, face_row=det["row"], bbox=det["bbox"], allow_unaligned=False
                )
                scores = active_rec.score_all_students(emb) if emb is not None else {}
                score_matrices.append(scores)
            assignments = face_rec.assign_identities(
                score_matrices,
                threshold=eff_thresh,
                margin_threshold=0.06,
                high_conf_bypass=0.72,
            )
        else:
            # Legacy Eigenface fallback
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            assignments = []
            for det in detections:
                crop = face_rec.preprocess_face(gray, det["bbox"])
                sid1, _, c1 = active_rec.predict(crop, threshold=threshold_setting)
                sid2, _, c2 = active_rec.predict(cv2.flip(crop, 1), threshold=threshold_setting)
                if c2 > c1:
                    assignments.append((sid2, c2))
                else:
                    assignments.append((sid1, c1))
            # Enforce unique 1-to-1 in fallback mode
            used = set()
            dedup = []
            for idx in sorted(range(len(assignments)), key=lambda i: assignments[i][1], reverse=True):
                sid, sc = assignments[idx]
                if sid and sid not in used:
                    used.add(sid)
                    dedup.append((idx, sid, sc))
                else:
                    dedup.append((idx, None, sc))
            dedup.sort(key=lambda t: t[0])
            assignments = [(sid, sc) for _, sid, sc in dedup]

        # 2. Update temporal stabilization BEFORE drawing so banners show real status
        matched_sids = [sid for sid, _ in assignments if sid is not None]
        ready_to_mark = set(temporal_tracker.update(matched_sids, today_str))

        student_map = _get_student_info_map()
        newly_marked = []
        recognitions = []

        # BGR Colors (OpenCV uses Blue-Green-Red!)
        COLOR_GREEN = (80, 175, 76)     # Recognized & marked
        COLOR_AMBER = (11, 158, 245)    # Confirming across frames
        COLOR_RED = (54, 67, 244)       # Unknown / not recognized

        for det, (matched_sid, score) in zip(detections, assignments):
            x, y, w, h = det["bbox"]
            pct = round(max(0.0, min(100.0, score * 100.0)), 1)

            if matched_sid:
                s_info = student_map.get(matched_sid, {'name': matched_sid, 'course_section': ''})
                name = s_info['name']
                course_section = s_info['course_section']

                attendance_marked = False
                already_marked = False
                saved_time = time_str
                saved_status = current_status

                existing_mark = temporal_tracker.get_marked_info(matched_sid, today_str)
                if matched_sid in ready_to_mark:
                    was_saved, record = database.mark_attendance_if_new(
                        matched_sid, current_status, time_str=time_str, confidence=pct, date_str=today_str
                    )
                    if record:
                        saved_time = record['time']
                        saved_status = record['status']
                        temporal_tracker.record_marked(matched_sid, today_str, saved_time, saved_status)
                        if was_saved:
                            attendance_marked = True
                            newly_marked.append(record)
                            _last_saved_cache = record
                            print(
                                f"[Attendance] SAVED {matched_sid} ({name}) "
                                f"{saved_status} at {saved_time} (Conf: {pct}%)"
                            )
                        else:
                            already_marked = True
                elif existing_mark is not None:
                    already_marked = True
                    saved_time = existing_mark['time']
                    saved_status = existing_mark['status']

                confirm_count = min(
                    temporal_tracker.required_consecutive,
                    temporal_tracker.get_streak(matched_sid),
                )

                rec_info = {
                    "box": [int(x), int(y), int(w), int(h)],
                    "face_box": [int(x), int(y), int(w), int(h)],
                    "student_id": matched_sid,
                    "student_name": name,
                    "name": name,
                    "course_section": course_section,
                    "confidence": f"{pct}%",
                    "confidence_value": round(float(score), 3),
                    "recognized": True,
                    "attendance_marked": attendance_marked,
                    "already_marked": already_marked,
                    "saved_time": saved_time if (attendance_marked or already_marked) else None,
                    "saved_status": saved_status if (attendance_marked or already_marked) else None,
                    "confirm_count": confirm_count,
                    "confirm_required": temporal_tracker.required_consecutive,
                    "status": saved_status if (attendance_marked or already_marked) else "Confirming",
                    "time": saved_time if (attendance_marked or already_marked) else time_str,
                }
                recognitions.append(rec_info)

                if attendance_marked or already_marked:
                    _draw_face_banner(
                        img, x, y, w, h,
                        f"{name} ({matched_sid})",
                        f"{saved_status} {saved_time} · {pct}%",
                        COLOR_GREEN,
                    )
                else:
                    _draw_face_banner(
                        img, x, y, w, h,
                        f"{name} ({pct}%)",
                        f"Verifying ({confirm_count}/{temporal_tracker.required_consecutive})...",
                        COLOR_AMBER,
                    )
            else:
                rec_info = {
                    "box": [int(x), int(y), int(w), int(h)],
                    "face_box": [int(x), int(y), int(w), int(h)],
                    "student_id": None,
                    "student_name": "Unknown",
                    "name": "Unknown",
                    "course_section": "",
                    "confidence": f"{pct}%",
                    "confidence_value": round(float(score), 3),
                    "recognized": False,
                    "attendance_marked": False,
                    "already_marked": False,
                    "saved_time": None,
                    "saved_status": None,
                    "confirm_count": 0,
                    "confirm_required": temporal_tracker.required_consecutive,
                    "status": "Not recognized",
                    "time": "",
                }
                recognitions.append(rec_info)
                _draw_face_banner(
                    img, x, y, w, h,
                    "Unknown",
                    f"Not recognized ({pct}%)",
                    COLOR_RED,
                )

        recognized_count = sum(1 for r in recognitions if r["recognized"])
        unknown_count = len(recognitions) - recognized_count
        annotated_b64 = face_rec.cv2_to_base64(img)

        return {
            "face_detected": len(recognitions) > 0,
            "faces_count": len(recognitions),
            "recognized_count": recognized_count,
            "unknown_count": unknown_count,
            "newly_marked": newly_marked,
            "last_saved_attendance": _last_saved_cache,
            "recognitions": recognitions,
            "recognition": next((r for r in recognitions if r["recognized"]), (recognitions[0] if recognitions else None)),
            "annotated_frame": annotated_b64,
        }
    except Exception as e:
        print(f"[main] Error processing frame: {e}")
        return {
            "face_detected": False,
            "faces_count": 0,
            "recognized_count": 0,
            "unknown_count": 0,
            "newly_marked": [],
            "last_saved_attendance": _last_saved_cache,
            "recognitions": [],
            "recognition": None,
            "annotated_frame": frame_b64,
        }


# Global hardware camera handle
hardware_cap = None


def get_hardware_capture():
    global hardware_cap
    if hardware_cap is None or not hardware_cap.isOpened():
        settings = database.get_settings()
        src_str = settings.get('camera_source', '0')
        try:
            src_idx = int(src_str)
        except ValueError:
            src_idx = src_str

        if isinstance(src_idx, int) and os.name == 'nt' and hasattr(cv2, 'CAP_DSHOW'):
            hardware_cap = cv2.VideoCapture(src_idx, cv2.CAP_DSHOW)
        else:
            hardware_cap = cv2.VideoCapture(src_idx)

        if hardware_cap is not None and hardware_cap.isOpened():
            hardware_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            hardware_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            hardware_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return hardware_cap


def read_hardware_frame():
    cap = get_hardware_capture()
    if cap is None or not cap.isOpened():
        return None
    for _ in range(3):
        ret, frame = cap.read()
        if ret and frame is not None:
            return frame
    return None


@app.get("/api/camera/raw_frame")
def capture_raw_frame():
    """Raw camera frame for registration preview without bounding boxes or attendance side-effects."""
    frame = read_hardware_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="Failed to capture frame from hardware camera.")
    return {"frame": face_rec.cv2_to_base64(frame, quality=92)}


@app.get("/api/camera/native_frame")
def capture_native_frame():
    frame = read_hardware_frame()
    if frame is None:
        raise HTTPException(status_code=500, detail="Failed to capture frame from hardware camera.")
    return process_frame({"frame": face_rec.cv2_to_base64(frame, quality=90)})


@app.post("/api/camera/release")
def release_hardware_camera():
    global hardware_cap
    if hardware_cap is not None:
        try:
            hardware_cap.release()
        except Exception:
            pass
        hardware_cap = None
    return {"message": "Hardware camera released."}


@app.get("/api/settings")
def get_settings():
    settings = database.get_settings()
    return {
        "threshold": float(settings.get("threshold", 0.55)),
        "late_threshold": int(settings.get("late_threshold", 15)),
        "camera_source": settings.get("camera_source", "0"),
        "email_alerts": settings.get("email_alerts", "1") == "1",
        "database_path": settings.get("database_path", database.DB_FILE),
    }


@app.post("/api/settings")
def save_settings(req: SettingsUpdateRequest):
    settings_dict = {
        "threshold": str(req.threshold),
        "late_threshold": str(req.late_threshold),
        "camera_source": req.camera_source,
        "email_alerts": "1" if req.email_alerts else "0",
        "database_path": req.database_path,
    }
    database.update_settings(settings_dict)
    return {"message": "Settings updated successfully."}


@app.get("/api/reports")
def get_reports(date: str, course: str = "All", department: str = "All"):
    try:
        return database.get_report_data(date, course, department=department)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/retrain")
def retrain_model():
    success = load_and_train_recognizer(force=True)
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Training failed. Make sure you have registered students with valid face photos.",
        )
    if USE_SFACE:
        return {
            "message": (
                f"SFace model retrained successfully on {recognizer.total_samples} face embeddings "
                f"across {len(recognizer.enrolled_students)} student(s)."
            ),
            "enrolled_students": recognizer.enrolled_students,
        }
    return {"message": "Model retrained successfully."}


# Mount frontend files as static resources
frontend_path = os.path.join(BASE_DIR, 'frontend')
if os.path.exists(frontend_path):
    app.mount("/", StaticFiles(directory=frontend_path, html=True), name="frontend")
else:
    print(f"WARNING: Frontend path {frontend_path} not found. Static files won't be served.")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
