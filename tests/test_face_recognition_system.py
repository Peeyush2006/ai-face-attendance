import os
import sys
import unittest
import numpy as np
import cv2

# Ensure backend directory is in path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE_DIR, 'backend'))

import face_rec
import database
import main


def _place_face_on_canvas(canvas, face_bgr, top, left, pad=24):
    """Places a face crop on a neutral background with border replication padding for natural detection."""
    padded = cv2.copyMakeBorder(face_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    h, w = padded.shape[:2]
    canvas[top:top + h, left:left + w] = padded


class TestFaceRecognitionSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        database.init_db()
        main.load_and_train_recognizer(force=False)
        cls.student_a_id = '2401151028'  # Peeyush Tiwari
        cls.student_b_id = '2401151012'  # Sagar Banawal
        cls.student_c_id = '2401151001'  # Alokpati Tiwari
        cls.student_d_id = '2401151027'  # Pushkar Pandey
        cls.synthetic_id = '2401151030'  # Synthetic cartoon drawing (must be rejected)

        cls.face_a = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', cls.student_a_id, 'face_1.png'))
        cls.face_b = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', cls.student_b_id, 'face_1.png'))
        cls.face_c = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', cls.student_c_id, 'face_1.png'))
        cls.face_d = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', cls.student_d_id, 'face_1.png'))
        cls.face_synthetic = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', cls.synthetic_id, 'face_1.png'))

        assert cls.face_a is not None, f"Face A not found for {cls.student_a_id}"
        assert cls.face_b is not None, f"Face B not found for {cls.student_b_id}"
        assert cls.face_c is not None, f"Face C not found for {cls.student_c_id}"
        assert cls.face_d is not None, f"Face D not found for {cls.student_d_id}"

    def setUp(self):
        main.temporal_tracker.reset()

    def test_01_no_person_empty_frame(self):
        empty_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(empty_frame)})
        self.assertFalse(res["face_detected"])
        self.assertEqual(res["faces_count"], 0)
        self.assertEqual(len(res["recognitions"]), 0)
        self.assertIsNone(res["recognition"])

    def test_02_random_object_in_camera(self):
        noise_frame = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        res_noise = main.process_frame({"frame": face_rec.cv2_to_base64(noise_frame)})
        self.assertEqual(sum(1 for r in res_noise["recognitions"] if r["recognized"]), 0)

        obj_frame = np.ones((480, 640, 3), dtype=np.uint8) * 180
        cv2.circle(obj_frame, (320, 240), 90, (40, 40, 40), -1)
        cv2.rectangle(obj_frame, (280, 310), (360, 380), (70, 70, 70), -1)
        res_obj = main.process_frame({"frame": face_rec.cv2_to_base64(obj_frame)})
        self.assertEqual(sum(1 for r in res_obj["recognitions"] if r["recognized"]), 0)

    def test_03_synthetic_cartoon_face_rejected(self):
        """Real YuNet + SFace pipeline must reject synthetic drawn oval faces."""
        canvas = np.ones((480, 640, 3), dtype=np.uint8) * 120
        _place_face_on_canvas(canvas, self.face_synthetic, 140, 220)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(canvas)})
        recognized = [r for r in res["recognitions"] if r["recognized"]]
        self.assertEqual(len(recognized), 0, f"Synthetic cartoon face was falsely recognized: {recognized}")

    def test_04_registered_student_a_alone(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_a, 140, 220)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        self.assertTrue(res["face_detected"])
        recognized = [r for r in res["recognitions"] if r["recognized"]]
        self.assertEqual(len(recognized), 1)
        self.assertEqual(recognized[0]["student_id"], self.student_a_id)

    def test_05_registered_student_b_alone(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_b, 140, 220)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        self.assertTrue(res["face_detected"])
        recognized = [r for r in res["recognitions"] if r["recognized"]]
        self.assertEqual(len(recognized), 1)
        self.assertEqual(recognized[0]["student_id"], self.student_b_id)

    def test_06_two_real_students_together(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_a, 140, 60)
        _place_face_on_canvas(frame, self.face_b, 140, 380)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        self.assertEqual(res["faces_count"], 2)
        self.assertEqual(res["recognized_count"], 2)
        self.assertEqual(res["unknown_count"], 0)
        recognized_sids = {r["student_id"] for r in res["recognitions"] if r["recognized"]}
        self.assertEqual(recognized_sids, {self.student_a_id, self.student_b_id})

    def test_07_student_a_and_unknown_cartoon(self):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_a, 140, 60)
        _place_face_on_canvas(frame, self.face_synthetic, 140, 380)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        recognized = [r for r in res["recognitions"] if r["recognized"]]
        self.assertEqual(len(recognized), 1)
        self.assertEqual(recognized[0]["student_id"], self.student_a_id)
        for u in res["recognitions"]:
            if not u["recognized"]:
                self.assertIsNone(u["student_id"])
                self.assertEqual(u["student_name"], "Unknown")

    def test_08_four_real_students_simultaneously(self):
        """Detect and accurately identify ALL 4 real enrolled students in a single wide frame."""
        frame = np.ones((480, 960, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_a, 140, 30)
        _place_face_on_canvas(frame, self.face_b, 140, 260)
        _place_face_on_canvas(frame, self.face_c, 140, 490)
        _place_face_on_canvas(frame, self.face_d, 140, 720)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        self.assertEqual(res["faces_count"], 4, f"Expected 4 faces, got {res['faces_count']}")
        self.assertEqual(res["recognized_count"], 4, f"Expected 4 recognized, got {res['recognitions']}")
        sids = {r["student_id"] for r in res["recognitions"] if r["recognized"]}
        self.assertEqual(sids, {self.student_a_id, self.student_b_id, self.student_c_id, self.student_d_id})

    def test_09_robustness_under_tilt_shift_dark_flip_blur(self):
        """SFace must accurately recognize real faces even under pose, shift, lighting, flip, and blur."""
        for sid, face in [
            (self.student_a_id, self.face_a),
            (self.student_b_id, self.face_b),
            (self.student_c_id, self.face_c),
            (self.student_d_id, self.face_d),
        ]:
            h, w = face.shape[:2]
            variants = {
                "rot12": cv2.warpAffine(face, cv2.getRotationMatrix2D((w / 2, h / 2), 12, 1.0), (w, h), borderMode=cv2.BORDER_REPLICATE),
                "shift10": cv2.warpAffine(face, np.float32([[1, 0, 10], [0, 1, 8]]), (w, h), borderMode=cv2.BORDER_REPLICATE),
                "dark50": np.clip(face.astype(np.float32) * 0.5, 0, 255).astype(np.uint8),
                "flip": cv2.flip(face, 1),
                "blur": cv2.GaussianBlur(face, (5, 5), 0),
            }
            for tag, im in variants.items():
                pred, dist, conf = main.recognizer.predict(im, threshold=0.55)
                self.assertEqual(pred, sid, f"{sid} failed on variant {tag}: pred={pred}, conf={conf:.3f}")

    def test_10_student_leaves_frame(self):
        frame1 = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame1, self.face_a, 140, 220)
        res1 = main.process_frame({"frame": face_rec.cv2_to_base64(frame1)})
        self.assertTrue(res1["face_detected"])

        empty = np.zeros((480, 640, 3), dtype=np.uint8)
        res2 = main.process_frame({"frame": face_rec.cv2_to_base64(empty)})
        self.assertFalse(res2["face_detected"])
        self.assertEqual(res2["faces_count"], 0)
        self.assertIsNone(res2["recognition"])

    def test_11_two_students_crossing(self):
        today_str = database.get_ist_today().isoformat()
        conn = database.get_db_connection()
        prev_rows = conn.execute(
            'SELECT student_id, date, time, confidence, status FROM attendance WHERE student_id IN (?, ?) AND date = ?',
            (self.student_a_id, self.student_b_id, today_str),
        ).fetchall()
        conn.close()
        prev_cache = main._last_saved_cache
        try:
            frame1 = np.ones((480, 640, 3), dtype=np.uint8) * 90
            _place_face_on_canvas(frame1, self.face_a, 140, 60)
            _place_face_on_canvas(frame1, self.face_b, 140, 380)
            res1 = main.process_frame({"frame": face_rec.cv2_to_base64(frame1)})
            self.assertEqual({r["student_id"] for r in res1["recognitions"]}, {self.student_a_id, self.student_b_id})

            frame2 = np.ones((480, 640, 3), dtype=np.uint8) * 90
            _place_face_on_canvas(frame2, self.face_b, 140, 60)
            _place_face_on_canvas(frame2, self.face_a, 140, 380)
            res2 = main.process_frame({"frame": face_rec.cv2_to_base64(frame2)})
            for r in res2["recognitions"]:
                if r["box"][0] < 250:
                    self.assertEqual(r["student_id"], self.student_b_id)
                else:
                    self.assertEqual(r["student_id"], self.student_a_id)
        finally:
            conn = database.get_db_connection()
            conn.execute(
                'DELETE FROM attendance WHERE student_id IN (?, ?) AND date = ?',
                (self.student_a_id, self.student_b_id, today_str),
            )
            for row in prev_rows:
                conn.execute(
                    'INSERT INTO attendance (student_id, date, time, confidence, status) VALUES (?, ?, ?, ?, ?)',
                    (row['student_id'], row['date'], row['time'], row['confidence'], row['status']),
                )
            conn.commit()
            conn.close()
            main._last_saved_cache = prev_cache

    def test_12_temporal_stabilization_no_overwrite_and_last_saved(self):
        """2 consecutive frames required to save; never duplicates or overwrites original timestamp; last_saved updates."""
        today_str = database.get_ist_today().isoformat()
        conn = database.get_db_connection()
        prev_row = conn.execute(
            'SELECT date, time, confidence, status FROM attendance WHERE student_id = ? AND date = ?',
            (self.student_a_id, today_str),
        ).fetchone()
        conn.execute('DELETE FROM attendance WHERE student_id = ? AND date = ?', (self.student_a_id, today_str))
        conn.commit()
        conn.close()

        prev_cache = main._last_saved_cache
        try:
            frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
            _place_face_on_canvas(frame, self.face_a, 140, 220)
            b64 = face_rec.cv2_to_base64(frame)

            # Frame 1: Confirming (not saved yet)
            res1 = main.process_frame({"frame": b64})
            self.assertEqual(len(res1["newly_marked"]), 0)
            self.assertFalse(res1["recognitions"][0]["attendance_marked"])
            conn = database.get_db_connection()
            self.assertEqual(
                conn.execute('SELECT COUNT(*) FROM attendance WHERE student_id = ? AND date = ?', (self.student_a_id, today_str)).fetchone()[0],
                0,
            )

            # Frame 2: Confirmed & saved!
            res2 = main.process_frame({"frame": b64})
            self.assertEqual(len(res2["newly_marked"]), 1)
            self.assertTrue(res2["recognitions"][0]["attendance_marked"])
            self.assertIsNotNone(res2["last_saved_attendance"])
            self.assertEqual(res2["last_saved_attendance"]["student_id"], self.student_a_id)
            self.assertTrue(res2["last_saved_attendance"]["is_today"])

            saved_time = conn.execute(
                'SELECT time FROM attendance WHERE student_id = ? AND date = ?',
                (self.student_a_id, today_str),
            ).fetchone()['time']

            # Frames 3..6: Must remain already_marked and never overwrite DB row
            for _ in range(4):
                res_k = main.process_frame({"frame": b64})
                self.assertEqual(len(res_k["newly_marked"]), 0)
                self.assertTrue(res_k["recognitions"][0]["already_marked"])

            # Attempt manual re-mark with different time -> must NOT overwrite!
            was_saved, rec = database.mark_attendance_if_new(self.student_a_id, 'Present', time_str='23:59', confidence=50.0, date_str=today_str)
            self.assertFalse(was_saved)
            self.assertEqual(rec['time'], saved_time)

            cnt = conn.execute('SELECT COUNT(*) FROM attendance WHERE student_id = ? AND date = ?', (self.student_a_id, today_str)).fetchone()[0]
            self.assertEqual(cnt, 1)

            # Verify get_last_saved_attendance API matches DB
            last = database.get_last_saved_attendance()
            self.assertIsNotNone(last)
            self.assertEqual(last["student_id"], self.student_a_id)
            self.assertEqual(last["date"], today_str)
            conn.close()
        finally:
            conn = database.get_db_connection()
            conn.execute('DELETE FROM attendance WHERE student_id = ? AND date = ?', (self.student_a_id, today_str))
            if prev_row is not None:
                conn.execute(
                    'INSERT INTO attendance (student_id, date, time, confidence, status) VALUES (?, ?, ?, ?, ?)',
                    (self.student_a_id, prev_row['date'], prev_row['time'], prev_row['confidence'], prev_row['status']),
                )
            conn.commit()
            conn.close()
            main._last_saved_cache = prev_cache

    def test_13_leave_one_real_student_out_stranger_rejection(self):
        """Every real unenrolled student (including look-alike pair 1001 vs 1012) must be rejected as Unknown."""
        all_ids = [self.student_a_id, self.student_b_id, self.student_c_id, self.student_d_id]
        for stranger_id in all_ids:
            rec = face_rec.SFaceRecognizer()
            train_imgs = []
            train_labels = []
            for sid in all_ids:
                if sid == stranger_id:
                    continue
                for i in range(1, 6):
                    im = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', sid, f'face_{i}.png'))
                    train_imgs.append(im)
                    train_labels.append(sid)
            self.assertTrue(rec.train(train_imgs, train_labels))

            stranger_img = cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', stranger_id, 'face_1.png'))
            pred, _, conf = rec.predict(stranger_img, threshold=0.55)
            self.assertIsNone(pred, f"Unenrolled real student {stranger_id} falsely matched {pred} (conf={conf:.3f})")

    def test_14_one_to_one_assignment_prevents_duplicate_student(self):
        """If the same person's face appears twice in one frame, only one face may be assigned that student ID."""
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 90
        _place_face_on_canvas(frame, self.face_a, 140, 60)
        _place_face_on_canvas(frame, self.face_a, 140, 380)
        res = main.process_frame({"frame": face_rec.cv2_to_base64(frame)})
        self.assertEqual(res["faces_count"], 2)
        assigned_a = [r for r in res["recognitions"] if r["student_id"] == self.student_a_id]
        self.assertEqual(len(assigned_a), 1, "Same student ID must not be assigned to two faces in one frame")

    def test_15_legacy_eigenface_single_student_rejection(self):
        single_rec = face_rec.EigenfaceRecognizer(num_components=20, img_size=(128, 128))
        photos_a = [
            cv2.equalizeHist(cv2.imread(os.path.join(BASE_DIR, 'data', 'faces', self.student_a_id, f'face_{i}.png'), cv2.IMREAD_GRAYSCALE))
            for i in range(1, 6)
        ]
        single_rec.train(photos_a, [self.student_a_id] * len(photos_a))
        sid_a, _, conf_a = single_rec.predict(photos_a[0], threshold=0.50)
        self.assertEqual(sid_a, self.student_a_id)
        self.assertGreaterEqual(conf_a, 0.70)
        stranger = cv2.equalizeHist(cv2.cvtColor(self.face_b, cv2.COLOR_BGR2GRAY))
        sid_s, _, conf_s = single_rec.predict(stranger, threshold=0.50)
        self.assertIsNone(sid_s)
        self.assertLess(conf_s, 0.50)


if __name__ == '__main__':
    unittest.main(verbosity=2)
