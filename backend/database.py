import sqlite3
import os
import datetime
import random
import numpy as np
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

def get_ist_now():
    return datetime.datetime.now(IST)

def get_ist_today():
    return datetime.datetime.now(IST).date()

DB_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'attendance.db')

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(os.path.dirname(DB_FILE), exist_ok=True)
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS students (
        student_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        course_section TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS student_photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        photo_path TEXT NOT NULL,
        FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        date TEXT NOT NULL,
        time TEXT,
        confidence REAL,
        status TEXT NOT NULL, -- 'Present', 'Late', 'Absent'
        FOREIGN KEY (student_id) REFERENCES students(student_id) ON DELETE CASCADE,
        UNIQUE(student_id, date)
    )
    ''')
    
    cursor.execute('''
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    ''')

    cursor.execute('''
    CREATE TABLE IF NOT EXISTS courses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        department TEXT NOT NULL,
        name TEXT NOT NULL,
        semester TEXT DEFAULT '',
        section TEXT DEFAULT '',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(department, name, semester, section)
    )
    ''')

    # Seed default settings
    default_settings = {
        'threshold': '0.55',
        'late_threshold': '15',
        'camera_source': '0',
        'email_alerts': '1',
        'database_path': DB_FILE
    }

    for key, val in default_settings.items():
        cursor.execute('INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)', (key, val))

    # Safe idempotent migration: add department column if missing on older DBs
    cols = [row['name'] for row in cursor.execute('PRAGMA table_info(students)').fetchall()]
    if 'department' not in cols:
        cursor.execute("ALTER TABLE students ADD COLUMN department TEXT DEFAULT ''")

    # Backfill department cleanly from course_section for any blank/null entries
    cursor.execute("SELECT student_id, course_section, department FROM students")
    for s_row in cursor.fetchall():
        cur_dept = (s_row['department'] or '').strip()
        if not cur_dept:
            inferred = infer_department_from_course(s_row['course_section'])
            cursor.execute("UPDATE students SET department = ? WHERE student_id = ?", (inferred, s_row['student_id']))

    # Seed helpful starter courses/semesters if courses table is empty
    cursor.execute('SELECT COUNT(*) FROM courses')
    if cursor.fetchone()[0] == 0:
        seed_default_courses(cursor)

    conn.commit()

    # Seed mock data if students table is empty
    cursor.execute('SELECT COUNT(*) FROM students')
    if cursor.fetchone()[0] == 0:
        seed_mock_data(conn)

    conn.close()


# Official IGNTU Amarkantak Main Campus Departments (37 departments, sourced via Wikipedia citing igntu.ac.in)
# Existing legacy codes BCA & CSE are retained first to preserve current attendance.db records.
DEFAULT_DEPARTMENTS = [
    # Active legacy codes in current database
    {"code": "BCA", "name": "Computer Applications (BCA)", "faculty": "Computronics & IT"},
    {"code": "CSE", "name": "Computer Science & Engg. (CSE)", "faculty": "Computronics & IT"},

    # Faculty of Science & Earth Sciences
    {"code": "Botany", "name": "Department of Botany", "faculty": "Science"},
    {"code": "Biotechnology", "name": "Department of Biotechnology", "faculty": "Science"},
    {"code": "Chemistry", "name": "Department of Chemistry", "faculty": "Science"},
    {"code": "Env. Science", "name": "Department of Environmental Science", "faculty": "Science"},
    {"code": "Geography", "name": "Department of Geography and Regional Development", "faculty": "Earth Sciences"},
    {"code": "Geology", "name": "Department of Geology", "faculty": "Earth Sciences"},
    {"code": "Mathematics", "name": "Department of Mathematics", "faculty": "Science"},
    {"code": "Physics", "name": "Department of Physics", "faculty": "Science"},
    {"code": "Statistics", "name": "Department of Statistics", "faculty": "Science"},
    {"code": "Zoology", "name": "Department of Zoology", "faculty": "Science"},
    {"code": "Home Science", "name": "Department of Home Science", "faculty": "Science"},

    # Faculty of Computronics & Technology
    {"code": "Computer Science", "name": "Department of Computer Science", "faculty": "Computronics & IT"},

    # Faculty of Commerce & Management
    {"code": "Business Management", "name": "Department of Business Management", "faculty": "Commerce & Management"},
    {"code": "Commerce", "name": "Department of Commerce", "faculty": "Commerce & Management"},
    {"code": "Tourism Management", "name": "Department of Tourism Management", "faculty": "Commerce & Management"},

    # Faculty of Health & Pharmacy
    {"code": "Pharmacy", "name": "Department of Pharmacy", "faculty": "Pharmacy & Health"},
    {"code": "Nursing", "name": "Department of Nursing", "faculty": "Pharmacy & Health"},
    {"code": "Yoga", "name": "Department of Yoga", "faculty": "Pharmacy & Health"},

    # Faculty of Humanities & Languages
    {"code": "English", "name": "Department of English and Foreign Languages", "faculty": "Humanities & Languages"},
    {"code": "Hindi", "name": "Department of Hindi", "faculty": "Humanities & Languages"},
    {"code": "Linguistics", "name": "Department of Linguistics and Contrastive Study of Tribal Languages", "faculty": "Humanities & Languages"},
    {"code": "Sanskrit", "name": "Department of Sanskrit", "faculty": "Humanities & Languages"},
    {"code": "Philosophy", "name": "Department of Philosophy", "faculty": "Humanities & Languages"},
    {"code": "Music", "name": "Department of Music", "faculty": "Humanities & Languages"},

    # Faculty of Social Sciences & Tribal Studies
    {"code": "AIHC", "name": "Department of Ancient Indian History, Culture & Archaeology", "faculty": "Social Sciences"},
    {"code": "Economics", "name": "Department of Economics", "faculty": "Social Sciences"},
    {"code": "History", "name": "Department of History", "faculty": "Social Sciences"},
    {"code": "Museology", "name": "Department of Museology", "faculty": "Social Sciences"},
    {"code": "Political Science", "name": "Department of Political Science and Human Rights", "faculty": "Social Sciences"},
    {"code": "Psychology", "name": "Department of Psychology", "faculty": "Social Sciences"},
    {"code": "Social Work", "name": "Department of Social Work", "faculty": "Social Sciences"},
    {"code": "Sociology", "name": "Department of Sociology and Social Anthropology", "faculty": "Social Sciences"},
    {"code": "Tribal Studies", "name": "Department of Tribal Studies, Art, Culture & Folk Literature", "faculty": "Tribal Studies"},

    # Faculty of Media, Education & Vocational
    {"code": "Journalism & Mass Comm.", "name": "Department of Journalism and Mass Communication", "faculty": "Media & Communication"},
    {"code": "Education", "name": "Department of Education", "faculty": "Education"},
    {"code": "Physical Education", "name": "Department of Physical Education", "faculty": "Education"},
    {"code": "Vocational Education", "name": "Department of Vocational Education", "faculty": "Vocational"},
]


STARTER_COURSES = [
    ("BCA", "BCA", "", "Section A"),
    ("CSE", "CSE", "", "B"),
    ("Computer Science", "MCA", "1st Sem", ""),
    ("Computer Science", "M.Sc CS", "1st Sem", ""),
    ("Computer Science", "B.Sc CS", "3rd Sem", ""),
    ("Physics", "M.Sc", "1st Sem", ""),
    ("Physics", "B.Sc", "3rd Sem", ""),
    ("Chemistry", "M.Sc", "1st Sem", ""),
    ("Chemistry", "B.Sc", "3rd Sem", ""),
    ("Botany", "M.Sc", "1st Sem", ""),
    ("Botany", "B.Sc", "3rd Sem", ""),
    ("Zoology", "M.Sc", "1st Sem", ""),
    ("Biotechnology", "M.Sc", "1st Sem", ""),
    ("Mathematics", "M.Sc", "1st Sem", ""),
    ("Mathematics", "B.Sc", "3rd Sem", ""),
    ("Business Management", "BBA", "1st Sem", ""),
    ("Business Management", "MBA", "1st Sem", ""),
    ("Commerce", "B.Com", "1st Sem", ""),
    ("Commerce", "M.Com", "1st Sem", ""),
    ("Pharmacy", "B.Pharm", "1st Sem", ""),
    ("Pharmacy", "D.Pharm", "1st Year", ""),
    ("English", "M.A.", "1st Sem", ""),
    ("Hindi", "M.A.", "1st Sem", ""),
    ("Tribal Studies", "M.A.", "1st Sem", ""),
]


def seed_default_courses(cursor):
    for dept, name, sem, sec in STARTER_COURSES:
        cursor.execute('''
        INSERT OR IGNORE INTO courses (department, name, semester, section)
        VALUES (?, ?, ?, ?)
        ''', (dept, name, sem, sec))


def format_course_label(name, semester='', section=''):
    name = (name or '').strip()
    sem = (semester or '').strip()
    sec = (section or '').strip()
    label = name
    if sem:
        label = f"{label} — {sem}" if label else sem
    if sec:
        sec_clean = sec if sec.lower().startswith('sec') else f"Section {sec}"
        label = f"{label} ({sec_clean})" if label else sec_clean
    return label


def infer_department_from_course(course_section):
    """Infers a clean department code from a legacy course_section string."""
    txt = (course_section or "").upper()
    if "MCA" in txt:
        return "Computer Science"
    if "CSE" in txt or "B.TECH" in txt or "BTECH" in txt:
        return "CSE"
    if "BBA" in txt or "MBA" in txt:
        return "Business Management"
    if "PHARM" in txt:
        return "Pharmacy"
    if "B.COM" in txt or "BCOM" in txt or "M.COM" in txt:
        return "Commerce"
    if "BOTANY" in txt:
        return "Botany"
    if "ZOOLOGY" in txt:
        return "Zoology"
    if "BIOTECH" in txt:
        return "Biotechnology"
    if "CHEM" in txt:
        return "Chemistry"
    if "PHYS" in txt:
        return "Physics"
    if "MATH" in txt:
        return "Mathematics"
    if "B.SC" in txt or "BSC" in txt or "M.SC" in txt or "MSC" in txt:
        return "Computer Science"
    if "TRIBAL" in txt:
        return "Tribal Studies"
    if "HINDI" in txt:
        return "Hindi"
    if "ENGLISH" in txt:
        return "English"
    return "BCA"

def seed_mock_data(conn):
    cursor = conn.cursor()
    
    # 1. Add specific students from the PDF enrollment list
    pdf_students = [
        ('2401151001', 'Alok Pati Tiwari', 'BCA — Section A'),
        ('2401151002', 'Aman Marko', 'BCA — Section A'),
        ('2401151003', 'Ankit Kumar', 'BCA — Section A'),
        ('2401151004', 'Ansul Rohani', 'BCA — Section A'),
        ('2401151005', 'Arati Choudhari', 'BCA — Section A'),
        ('2401151006', 'Chandan Kumar', 'BCA — Section A'),
        ('2401151007', 'Divyansh Mishra', 'BCA — Section A'),
        ('2401151008', 'Jishan Moin', 'BCA — Section A'),
        ('2401151009', 'Nishi Shukla', 'BCA — Section A'),
        ('2401151010', 'Radheshyam Suthar', 'BCA — Section A'),
        ('2401151011', 'Rewanchal Shah Dhurvey', 'BCA — Section A'),
        ('2401151012', 'Rishu Kumar', 'BCA — Section A'),
        ('2401151013', 'Ritika Namdev', 'BCA — Section A'),
        ('2401151014', 'Sagar Banawal', 'BCA — Section A'),
        ('2401151015', 'Sanjana Sahu', 'BCA — Section A'),
        ('2401151016', 'Saurabh Kumar Kewat', 'BCA — Section A'),
        ('2401151017', 'Sheetal Kushwaha', 'BCA — Section A'),
        ('2401151018', 'Shivam Mishra', 'BCA — Section A'),
        ('2401151019', 'Shivani Jaisawal', 'BCA — Section A'),
        ('2401151020', 'Sonal Sen', 'BCA — Section A'),
        ('2401151021', 'Tuleshwar Singh', 'BCA — Section A'),
        ('2401151022', 'Vivek Kumar Chandel', 'BCA — Section A'),
        ('2401151023', 'Vivek Yadav', 'BCA — Section A'),
        ('2401151024', 'Sachin Kumar Sharma', 'BCA — Section A'),
        ('2401151025', 'Muskan Yadav', 'BCA — Section A'),
        ('2401151026', 'Vaibhav Mishra', 'BCA — Section A'),
        ('2401151027', 'Pushkar Pandey', 'BCA — Section A'),
        ('2401151028', 'Peeyush Kumar Tiwari', 'BCA — Section A'),
        ('2401151029', 'Yash Vardhan Namdeo', 'BCA — Section A'),
        ('2401151030', 'Ahsas Singh', 'BCA — Section A')
    ]
    
    for sid, name, cs in pdf_students:
        cursor.execute('INSERT INTO students (student_id, name, course_section) VALUES (?, ?, ?)', (sid, name, cs))
        
    conn.commit()
    
    # Get list of all student IDs
    cursor.execute('SELECT student_id, name FROM students')
    all_students = cursor.fetchall()
    
    # We want today's date
    today_str = get_ist_today().isoformat()
    
    # 2. Seed past 30 days of attendance logs
    # Overall target average is 83%. We can set specific attendance probabilities:
    # Sheetal Kushwaha (2401151017) target is 68%
    # Muskan Yadav (2401151025) target is 72%
    # Others are randomly selected to have mean attendance of ~84%
    
    past_days = 30
    dates = []
    # Generate list of past 30 weekdays (excluding weekends)
    curr = get_ist_today() - datetime.timedelta(days=past_days)
    while len(dates) < past_days:
        if curr.weekday() < 5:  # Monday to Friday
            dates.append(curr.isoformat())
        curr += datetime.timedelta(days=1)
        
    # Seed historical logs
    for s_row in all_students:
        sid = s_row['student_id']
        name = s_row['name']
        
        # Determine this student's attendance probability
        if sid == '2401151017':  # Sheetal Kushwaha
            p = 0.68
        elif sid == '2401151025':  # Muskan Yadav
            p = 0.72
        elif sid == '2401151028':  # Peeyush Kumar Tiwari
            p = 0.87
        elif sid == '2401151012':  # Rishu Kumar
            p = 0.85
        elif sid == '2401151030':  # Ahsas Singh
            p = 0.80
        elif sid == '2401151026':  # Vaibhav Mishra
            p = 0.90
        else:
            p = random.uniform(0.78, 0.92)  # Average student attendance
            
        # Draw 30 random choices using NumPy (1 = Present/Late, 0 = Absent)
        attendance_draws = np.random.binomial(1, p, len(dates))
        
        for date_str, attended in zip(dates, attendance_draws):
            if attended == 1:
                # Decide if present or late
                is_late = np.random.binomial(1, 0.15)  # 15% chance of being late
                if is_late:
                    status = 'Late'
                    # Late time: e.g. 10:16 to 10:40
                    time_str = f"10:{random.randint(16, 40):02d}"
                else:
                    status = 'Present'
                    # Present time: e.g. 09:50 to 10:15
                    hour = 10 if random.random() > 0.6 else 9
                    minute = random.randint(0, 15) if hour == 10 else random.randint(50, 59)
                    time_str = f"{hour:02d}:{minute:02d}"
                
                cursor.execute('''
                INSERT INTO attendance (student_id, date, time, confidence, status)
                VALUES (?, ?, ?, ?, ?)
                ''', (sid, date_str, time_str, round(random.uniform(90.0, 99.5), 1), status))
            else:
                cursor.execute('''
                INSERT INTO attendance (student_id, date, time, confidence, status)
                VALUES (?, ?, ?, ?, ?)
                ''', (sid, date_str, None, None, 'Absent'))
                
    # 3. Seed today's attendance specifically to match the screenshot:
    # First delete today's attendance if any was generated in the historical loop
    cursor.execute('DELETE FROM attendance WHERE date = ?', (today_str,))
    
    # Specific today records (matches your mockups but with the new IDs)
    today_records = {
        '2401151028': ('Present', '10:14', 98.2),   # Peeyush Kumar Tiwari
        '2401151012': ('Late', '10:32', 94.8),      # Rishu Kumar
        '2401151030': ('Absent', None, None),        # Ahsas Singh
        '2401151026': ('Present', '10:08', 97.4),   # Vaibhav Mishra
        '2401151017': ('Absent', None, None),        # Sheetal Kushwaha (low attendance alert)
        '2401151025': ('Absent', None, None),        # Muskan Yadav (low attendance alert)
    }
    
    for sid, (status, time_str, conf) in today_records.items():
        cursor.execute('''
        INSERT INTO attendance (student_id, date, time, confidence, status)
        VALUES (?, ?, ?, ?, ?)
        ''', (sid, today_str, time_str, conf, status))
        
    # We want exactly 24 present and 6 absent today (Total 30).
    # We already marked:
    # - Present today: 3 (Peeyush, Rishu, Vaibhav)
    # - Absent today: 3 (Ahsas, Sheetal, Muskan)
    # We need to distribute the remaining 24 students:
    # - Present: 24 - 3 = 21
    # - Absent: 6 - 3 = 3
    
    remaining_students = [s for s in all_students if s['student_id'] not in today_records]
    random.shuffle(remaining_students)
    
    # First 21 are present
    for s_row in remaining_students[:21]:
        sid = s_row['student_id']
        is_late = np.random.binomial(1, 0.15)
        if is_late:
            status = 'Late'
            time_str = f"10:{random.randint(16, 45):02d}"
        else:
            status = 'Present'
            hour = 10 if random.random() > 0.6 else 9
            minute = random.randint(0, 15) if hour == 10 else random.randint(45, 59)
            time_str = f"{hour:02d}:{minute:02d}"
        cursor.execute('''
        INSERT INTO attendance (student_id, date, time, confidence, status)
        VALUES (?, ?, ?, ?, ?)
        ''', (sid, today_str, time_str, round(random.uniform(91.0, 99.0), 1), status))
        
    # The remaining 3 are absent
    for s_row in remaining_students[21:]:
        sid = s_row['student_id']
        cursor.execute('''
        INSERT INTO attendance (student_id, date, time, confidence, status)
        VALUES (?, ?, ?, ?, ?)
        ''', (sid, today_str, None, None, 'Absent'))
        
    conn.commit()

# --- Database Access API ---

def get_settings():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT key, value FROM settings')
    settings = {row['key']: row['value'] for row in cursor.fetchall()}
    conn.close()
    return settings

def update_settings(settings_dict):
    conn = get_db_connection()
    cursor = conn.cursor()
    for key, val in settings_dict.items():
        cursor.execute('INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)', (key, str(val)))
    conn.commit()
    conn.close()

def add_student(student_id, name, course_section, department=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    dept_val = (department or '').strip() or infer_department_from_course(course_section)
    try:
        cursor.execute('''
        INSERT OR REPLACE INTO students (student_id, name, course_section, department)
        VALUES (?, ?, ?, ?)
        ''', (student_id, name, course_section, dept_val))
        conn.commit()
        success = True
    except Exception:
        success = False
    conn.close()
    return success


def get_departments():
    """Returns official IGNTU departments merged with any custom department in DB, plus student & course counts."""
    conn = get_db_connection()
    cursor = conn.cursor()
    student_rows = cursor.execute('''
    SELECT COALESCE(NULLIF(TRIM(department), ''), 'BCA') as dept, COUNT(*) as cnt
    FROM students
    GROUP BY dept
    ''').fetchall()
    course_rows = cursor.execute('''
    SELECT COALESCE(NULLIF(TRIM(department), ''), 'BCA') as dept, COUNT(*) as cnt
    FROM courses
    GROUP BY dept
    ''').fetchall()
    conn.close()

    student_counts = {r['dept']: int(r['cnt']) for r in student_rows}
    course_counts = {r['dept']: int(r['cnt']) for r in course_rows}
    seen = set()
    catalog = []
    for d in DEFAULT_DEPARTMENTS:
        code = d['code']
        seen.add(code)
        catalog.append({
            'code': code,
            'name': d['name'],
            'faculty': d.get('faculty', 'IGNTU'),
            'student_count': student_counts.get(code, 0),
            'course_count': course_counts.get(code, 0),
        })
    extra_depts = set(student_counts.keys()) | set(course_counts.keys())
    for dept_code in sorted(extra_depts):
        if dept_code not in seen:
            catalog.append({
                'code': dept_code,
                'name': dept_code,
                'faculty': 'Custom',
                'student_count': student_counts.get(dept_code, 0),
                'course_count': course_counts.get(dept_code, 0),
            })
    return catalog


def _normalize_dept_filter(department):
    if not department:
        return None
    d = str(department).strip()
    if not d or d.lower() in ('all', 'all departments'):
        return None
    return d


def get_courses(department=None):
    """Lists courses/semesters from SQLite with live matched student counts."""
    conn = get_db_connection()
    cursor = conn.cursor()
    dept = _normalize_dept_filter(department)

    if dept:
        rows = cursor.execute('''
        SELECT id, department, name, semester, section, created_at
        FROM courses
        WHERE department = ?
        ORDER BY name ASC, semester ASC, section ASC
        ''', (dept,)).fetchall()
        student_rows = cursor.execute('''
        SELECT department, course_section FROM students
        WHERE COALESCE(NULLIF(TRIM(department), ''), 'BCA') = ?
        ''', (dept,)).fetchall()
    else:
        rows = cursor.execute('''
        SELECT id, department, name, semester, section, created_at
        FROM courses
        ORDER BY department ASC, name ASC, semester ASC, section ASC
        ''').fetchall()
        student_rows = cursor.execute('''
        SELECT COALESCE(NULLIF(TRIM(department), ''), 'BCA') as department, course_section FROM students
        ''').fetchall()
    conn.close()

    courses = []
    for r in rows:
        label = format_course_label(r['name'], r['semester'], r['section'])
        c_dept = r['department']
        name_low = (r['name'] or '').strip().lower()
        sem_low = (r['semester'] or '').strip().lower()
        sec_low = (r['section'] or '').strip().lower()
        label_low = label.lower()

        matched = 0
        for sr in student_rows:
            if sr['department'] != c_dept:
                continue
            cs = (sr['course_section'] or '').strip().lower()
            if not cs:
                continue
            if cs == label_low:
                matched += 1
            elif name_low and name_low in cs and (not sem_low or sem_low in cs) and (not sec_low or sec_low.replace('section ', '') in cs):
                matched += 1

        courses.append({
            'id': r['id'],
            'department': c_dept,
            'name': r['name'],
            'semester': r['semester'] or '',
            'section': r['section'] or '',
            'label': label,
            'student_count': matched,
            'created_at': r['created_at'],
        })
    return courses


def add_course(department, name, semester='', section=''):
    """Adds a course/semester manually under a department. Returns (ok, result_or_error)."""
    dept = (department or '').strip()
    name_clean = (name or '').strip()
    sem_clean = (semester or '').strip()
    sec_clean = (section or '').strip()

    if not dept or not name_clean:
        return False, "Department and Course Name are required."

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute('''
        INSERT INTO courses (department, name, semester, section)
        VALUES (?, ?, ?, ?)
        ''', (dept, name_clean, sem_clean, sec_clean))
        cid = cursor.lastrowid
        conn.commit()
        conn.close()
        return True, {
            'id': cid,
            'department': dept,
            'name': name_clean,
            'semester': sem_clean,
            'section': sec_clean,
            'label': format_course_label(name_clean, sem_clean, sec_clean),
            'student_count': 0,
        }
    except sqlite3.IntegrityError:
        conn.close()
        return False, f"'{format_course_label(name_clean, sem_clean, sec_clean)}' already exists in {dept}."
    except Exception as e:
        conn.close()
        return False, str(e)


def delete_course(course_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM courses WHERE id = ?', (int(course_id),))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


def add_manual_student(student_id, name, department, course_section=''):
    """Adds a student manually to a department/course roster without requiring webcam photos yet."""
    sid = (student_id or '').strip()
    name_clean = (name or '').strip()
    dept = (department or '').strip() or infer_department_from_course(course_section)
    cs = (course_section or '').strip() or dept

    if not sid or not name_clean:
        return False, "Student ID / Roll No. and Full Name are required."

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute('SELECT student_id FROM students WHERE student_id = ?', (sid,))
        if cursor.fetchone():
            conn.close()
            return False, f"Student ID '{sid}' already exists."
        cursor.execute('''
        INSERT INTO students (student_id, name, course_section, department)
        VALUES (?, ?, ?, ?)
        ''', (sid, name_clean, cs, dept))
        conn.commit()
        conn.close()
        return True, {
            'student_id': sid,
            'name': name_clean,
            'department': dept,
            'course_section': cs,
            'photo_count': 0,
            'attendance_pct': None,
        }
    except Exception as e:
        conn.close()
        return False, str(e)


def update_student_assignment(student_id, name=None, department=None, course_section=None):
    """Updates an existing student's name, department, and/or course/semester assignment."""
    sid = (student_id or '').strip()
    conn = get_db_connection()
    cursor = conn.cursor()
    row = cursor.execute('SELECT student_id, name, department, course_section FROM students WHERE student_id = ?', (sid,)).fetchone()
    if not row:
        conn.close()
        return False, "Student not found."

    new_name = (name if name is not None and name.strip() else row['name'])
    new_dept = (department.strip() if department is not None and department.strip() else (row['department'] or 'BCA'))
    new_cs = (course_section.strip() if course_section is not None and course_section.strip() else (row['course_section'] or ''))

    cursor.execute('''
    UPDATE students
    SET name = ?, department = ?, course_section = ?
    WHERE student_id = ?
    ''', (new_name, new_dept, new_cs, sid))
    conn.commit()
    conn.close()
    return True, {
        'student_id': sid,
        'name': new_name,
        'department': new_dept,
        'course_section': new_cs,
    }


def delete_student(student_id):
    sid = (student_id or '').strip()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM student_photos WHERE student_id = ?', (sid,))
    cursor.execute('DELETE FROM attendance WHERE student_id = ?', (sid,))
    cursor.execute('DELETE FROM students WHERE student_id = ?', (sid,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    return deleted

def delete_student_photos(student_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('DELETE FROM student_photos WHERE student_id = ?', (student_id,))
    conn.commit()
    conn.close()

def add_student_photo(student_id, photo_path):
    conn = get_db_connection()
    cursor = conn.cursor()
    # Avoid inserting duplicate path entries for the same student
    cursor.execute('SELECT id FROM student_photos WHERE student_id = ? AND photo_path = ?', (student_id, photo_path))
    if not cursor.fetchone():
        cursor.execute('''
        INSERT INTO student_photos (student_id, photo_path)
        VALUES (?, ?)
        ''', (student_id, photo_path))
        conn.commit()
    conn.close()

def get_student_photos(student_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT photo_path FROM student_photos WHERE student_id = ?', (student_id,))
    photos = [row['photo_path'] for row in cursor.fetchall()]
    conn.close()
    return photos

def get_all_student_photos():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('SELECT student_id, photo_path FROM student_photos')
    photos = [{'student_id': row['student_id'], 'photo_path': row['photo_path']} for row in cursor.fetchall()]
    conn.close()
    return photos

def mark_attendance_if_new(student_id, status, time_str=None, confidence=None, date_str=None):
    """
    Inserts attendance for a student on the given day (default: today IST) ONLY if
    they have not already been marked 'Present' or 'Late'.
    Never overwrites an earlier valid Present/Late timestamp.

    Returns: (was_saved: bool, record: dict | None)
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    target_date = date_str or get_ist_today().isoformat()
    if status in ['Present', 'Late'] and time_str is None:
        time_str = get_ist_now().strftime('%H:%M')

    try:
        cursor.execute('''
        SELECT a.id, a.student_id, s.name, s.course_section, a.date, a.time, a.confidence, a.status
        FROM attendance a
        LEFT JOIN students s ON s.student_id = a.student_id
        WHERE a.student_id = ? AND a.date = ?
        ''', (student_id, target_date))
        existing = cursor.fetchone()

        if existing and existing['status'] in ('Present', 'Late'):
            record = {
                'student_id': existing['student_id'],
                'name': existing['name'] or existing['student_id'],
                'course_section': existing['course_section'] or '',
                'date': existing['date'],
                'time': existing['time'] or '—',
                'confidence': f"{round(existing['confidence'], 1)}%" if existing['confidence'] is not None else '—',
                'confidence_value': float(existing['confidence']) if existing['confidence'] is not None else None,
                'status': existing['status'],
                'is_today': (existing['date'] == get_ist_today().isoformat()),
            }
            conn.close()
            return False, record

        if existing:
            cursor.execute('''
            UPDATE attendance
            SET time = ?, confidence = ?, status = ?
            WHERE student_id = ? AND date = ?
            ''', (time_str, confidence, status, student_id, target_date))
        else:
            cursor.execute('''
            INSERT INTO attendance (student_id, date, time, confidence, status)
            VALUES (?, ?, ?, ?, ?)
            ''', (student_id, target_date, time_str, confidence, status))
        conn.commit()

        cursor.execute('SELECT name, course_section FROM students WHERE student_id = ?', (student_id,))
        s_row = cursor.fetchone()
        record = {
            'student_id': student_id,
            'name': (s_row['name'] if s_row else student_id),
            'course_section': (s_row['course_section'] if s_row and s_row['course_section'] else ''),
            'date': target_date,
            'time': time_str or '—',
            'confidence': f"{round(confidence, 1)}%" if confidence is not None else '—',
            'confidence_value': float(confidence) if confidence is not None else None,
            'status': status,
            'is_today': (target_date == get_ist_today().isoformat()),
        }
        conn.close()
        return True, record
    except Exception as e:
        print(f"[database] mark_attendance_if_new error: {e}")
        conn.close()
        return False, None


def mark_attendance(student_id, status, time_str=None, confidence=None):
    """Marks attendance safely without overwriting an existing Present/Late entry for today."""
    if status == 'Absent':
        conn = get_db_connection()
        cursor = conn.cursor()
        today_str = get_ist_today().isoformat()
        try:
            cursor.execute('''
            INSERT OR REPLACE INTO attendance (student_id, date, time, confidence, status)
            VALUES (?, ?, ?, ?, ?)
            ''', (student_id, today_str, time_str, confidence, status))
            conn.commit()
            success = True
        except Exception:
            success = False
        conn.close()
        return success

    _, record = mark_attendance_if_new(student_id, status, time_str=time_str, confidence=confidence)
    return record is not None


def get_today_marked_map(date_str=None):
    """Returns {student_id: {'time': ..., 'status': ..., 'confidence': ...}} for Present/Late rows on date_str."""
    conn = get_db_connection()
    cursor = conn.cursor()
    target_date = date_str or get_ist_today().isoformat()
    cursor.execute('''
    SELECT student_id, time, status, confidence
    FROM attendance
    WHERE date = ? AND status IN ('Present', 'Late')
    ''', (target_date,))
    rows = cursor.fetchall()
    conn.close()
    return {
        r['student_id']: {
            'time': r['time'] or '—',
            'status': r['status'],
            'confidence': f"{round(r['confidence'], 1)}%" if r['confidence'] is not None else '—',
        }
        for r in rows
    }


def get_last_saved_attendance(department=None):
    """
    Returns the most recently saved Present/Late attendance record from SQLite,
    strictly ordered by date DESC, time DESC, id DESC.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    today_str = get_ist_today().isoformat()
    dept = _normalize_dept_filter(department)

    if dept:
        cursor.execute('''
        SELECT a.id, a.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               a.date, a.time, a.confidence, a.status
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE a.status IN ('Present', 'Late')
          AND COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        ORDER BY a.date DESC, a.time DESC, a.id DESC
        LIMIT 1
        ''', (dept,))
    else:
        cursor.execute('''
        SELECT a.id, a.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               a.date, a.time, a.confidence, a.status
        FROM attendance a
        LEFT JOIN students s ON s.student_id = a.student_id
        WHERE a.status IN ('Present', 'Late')
        ORDER BY a.date DESC, a.time DESC, a.id DESC
        LIMIT 1
        ''')
    r = cursor.fetchone()
    conn.close()
    if not r:
        return None
    return {
        'id': r['id'],
        'student_id': r['student_id'],
        'name': r['name'] or r['student_id'],
        'course_section': r['course_section'] or '',
        'department': r['department'] or 'BCA',
        'date': r['date'],
        'time': r['time'] or '—',
        'confidence': f"{round(r['confidence'], 1)}%" if r['confidence'] is not None else '—',
        'confidence_value': float(r['confidence']) if r['confidence'] is not None else None,
        'status': r['status'],
        'is_today': (r['date'] == today_str),
    }


def get_enrolled_students(department=None, course=None):
    """Returns all students with their saved face photo counts, department, course/semester, and attendance %."""
    conn = get_db_connection()
    cursor = conn.cursor()
    dept = _normalize_dept_filter(department)
    course_clean = (course or '').strip()
    if course_clean.lower() in ('', 'all', 'all courses'):
        course_clean = None

    query = '''
    SELECT s.student_id, s.name, s.course_section,
           COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
           (SELECT COUNT(p.id) FROM student_photos p WHERE p.student_id = s.student_id) as photo_count,
           (SELECT CAST(SUM(CASE WHEN a.status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(a.id) * 100
            FROM attendance a WHERE a.student_id = s.student_id) as attendance_pct
    FROM students s
    WHERE 1=1
    '''
    params = []
    if dept:
        query += " AND COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?"
        params.append(dept)
    if course_clean:
        # Match flexibly so 'M.Sc — 1st Sem' matches 'M.Sc 1st Sem' or 'M.Sc — 1st Sem (Section A)'
        parts = [p.strip() for p in course_clean.replace('—', ' ').replace('(', ' ').replace(')', ' ').split() if p.strip() and p.lower() != 'section']
        for part in parts:
            query += " AND LOWER(COALESCE(s.course_section, '')) LIKE ?"
            params.append(f"%{part.lower()}%")

    query += " ORDER BY photo_count DESC, s.name ASC"
    rows = cursor.execute(query, params).fetchall()
    conn.close()
    return [
        {
            'student_id': r['student_id'],
            'name': r['name'],
            'course_section': r['course_section'] or '',
            'department': r['department'] or 'BCA',
            'photo_count': int(r['photo_count']),
            'attendance_pct': int(round(r['attendance_pct'])) if r['attendance_pct'] is not None else None,
        }
        for r in rows
    ]


def get_today_attendance(department=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    today_str = get_ist_today().isoformat()
    dept = _normalize_dept_filter(department)

    if dept:
        cursor.execute('''
        SELECT s.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               a.time, a.confidence, a.status
        FROM students s
        LEFT JOIN attendance a ON s.student_id = a.student_id AND a.date = ?
        WHERE COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        ORDER BY 
          CASE a.status 
            WHEN 'Present' THEN 1 
            WHEN 'Late' THEN 2 
            WHEN 'Absent' THEN 3 
            ELSE 4 
          END,
          a.time DESC,
          s.name ASC
        ''', (today_str, dept))
    else:
        cursor.execute('''
        SELECT s.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               a.time, a.confidence, a.status
        FROM students s
        LEFT JOIN attendance a ON s.student_id = a.student_id AND a.date = ?
        ORDER BY 
          CASE a.status 
            WHEN 'Present' THEN 1 
            WHEN 'Late' THEN 2 
            WHEN 'Absent' THEN 3 
            ELSE 4 
          END,
          a.time DESC,
          s.name ASC
        ''', (today_str,))

    rows = cursor.fetchall()
    conn.close()

    logs = []
    for r in rows:
        status = r['status'] if r['status'] is not None else 'Absent'
        logs.append({
            'student_id': r['student_id'],
            'name': r['name'],
            'course_section': r['course_section'] or '',
            'department': r['department'] or 'BCA',
            'date': today_str,
            'time': r['time'] if r['time'] else '—',
            'confidence': f"{round(r['confidence'], 1)}%" if r['confidence'] is not None else '—',
            'status': status
        })
    return logs


def get_dashboard_stats(department=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    today_str = get_ist_today().isoformat()
    dept = _normalize_dept_filter(department)

    if dept:
        cursor.execute(
            "SELECT COUNT(*) FROM students WHERE COALESCE(NULLIF(TRIM(department), ''), 'BCA') = ?",
            (dept,),
        )
        total_students = cursor.fetchone()[0]

        cursor.execute('''
        SELECT COUNT(*) FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE a.date = ? AND a.status IN ('Present', 'Late')
          AND COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        ''', (today_str, dept))
        present_today = cursor.fetchone()[0]

        cursor.execute('''
        SELECT COUNT(*) FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE a.date = ? AND a.status = 'Absent'
          AND COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        ''', (today_str, dept))
        absent_today = cursor.fetchone()[0]

        cursor.execute('''
        SELECT CAST(SUM(CASE WHEN a.status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100 as rate
        FROM attendance a
        JOIN students s ON s.student_id = a.student_id
        WHERE COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        ''', (dept,))
        avg_row = cursor.fetchone()

        cursor.execute('''
        SELECT s.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               CAST(SUM(CASE WHEN a.status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(a.id) * 100 as rate
        FROM students s
        JOIN attendance a ON s.student_id = a.student_id
        WHERE COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?
        GROUP BY s.student_id
        HAVING rate < 75.0
        ORDER BY rate ASC
        ''', (dept,))
        low_rows = cursor.fetchall()
    else:
        cursor.execute('SELECT COUNT(*) FROM students')
        total_students = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ? AND status IN ('Present', 'Late')", (today_str,))
        present_today = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM attendance WHERE date = ? AND status = 'Absent'", (today_str,))
        absent_today = cursor.fetchone()[0]

        cursor.execute('''
        SELECT CAST(SUM(CASE WHEN status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100 as rate
        FROM attendance
        ''')
        avg_row = cursor.fetchone()

        cursor.execute('''
        SELECT s.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
               CAST(SUM(CASE WHEN a.status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(a.id) * 100 as rate
        FROM students s
        JOIN attendance a ON s.student_id = a.student_id
        GROUP BY s.student_id
        HAVING rate < 75.0
        ORDER BY rate ASC
        ''')
        low_rows = cursor.fetchall()

    if present_today + absent_today < total_students:
        absent_today = total_students - present_today

    avg_attendance = int(round(avg_row['rate'])) if avg_row and avg_row['rate'] is not None else 0

    low_attendance_alerts = []
    for r in low_rows:
        low_attendance_alerts.append({
            'student_id': r['student_id'],
            'name': r['name'],
            'course_section': r['course_section'] if r['course_section'] else '—',
            'department': r['department'] or 'BCA',
            'rate': int(round(r['rate']))
        })

    conn.close()

    return {
        'department': dept or 'All',
        'total_students': total_students,
        'present_today': present_today,
        'absent_today': absent_today,
        'avg_attendance': avg_attendance,
        'low_attendance_alerts': low_attendance_alerts
    }


def get_report_data(date_str, course_filter="All", department=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    dept = _normalize_dept_filter(department)

    query = '''
    SELECT s.student_id, s.name, s.course_section, COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') as department,
           a.time, a.confidence, a.status,
           (SELECT CAST(SUM(CASE WHEN sub_a.status IN ('Present', 'Late') THEN 1 ELSE 0 END) AS REAL) / COUNT(sub_a.id) * 100 
            FROM attendance sub_a WHERE sub_a.student_id = s.student_id) as total_pct
    FROM students s
    LEFT JOIN attendance a ON s.student_id = a.student_id AND a.date = ?
    WHERE 1=1
    '''
    params = [date_str]

    if dept:
        query += " AND COALESCE(NULLIF(TRIM(s.department), ''), 'BCA') = ?"
        params.append(dept)

    if course_filter and course_filter not in ('BCA — All Sections', 'All', 'All Sections'):
        query += ' AND s.course_section LIKE ?'
        params.append(f"%{course_filter}%")

    query += ' ORDER BY s.student_id ASC'

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    report = []
    for r in rows:
        roll = r['student_id'].split('/')[-1] if '/' in r['student_id'] else r['student_id']
        total_pct = int(round(r['total_pct'])) if r['total_pct'] is not None else 0
        status = r['status'] if r['status'] is not None else 'Absent'
        report.append({
            'roll': roll,
            'student_id': r['student_id'],
            'name': r['name'],
            'department': r['department'] or 'BCA',
            'course_section': r['course_section'] or '—',
            'time': r['time'] if r['time'] else '—',
            'confidence': f"{int(round(r['confidence']))}%" if r['confidence'] is not None else '—',
            'total_pct': f"{total_pct}%",
            'status': status
        })
    return report

if __name__ == '__main__':
    # Initialize when run directly
    init_db()
    print("Database initialized successfully at:", DB_FILE)
