// Global State Configuration
const API_URL = ""; // Relative path to backend server
let activeTab = "dashboard";
let activeReportTab = "daily";
let selectedDepartment = localStorage.getItem("igntu_dept") || "All";
let departmentsCatalog = [];
let coursesCatalog = [];
let rosterStudentsCache = [];
let selectedCourseFilter = "All";

// Camera streams & timers
let registrationStream = null;
let attendanceStream = null;
let attendanceInterval = null;
let isHardwareRegRunning = false;
let hardwareRegInterval = null;
let simRegInterval = null;
let isHardwareAttRunning = false;
let hardwareAttInterval = null;
let simAttendanceInterval = null;

// Photo capture state (for student registration)
let capturedPhotos = [];
const TOTAL_PHOTOS_REQUIRED = 5;

// Cached data for instant client-side search & filtering
let todayLogCache = [];
let todayLogFilterStatus = "all";
let reportDataCache = [];

// Live attendance tracking state
let successAlertTimeout = null;
const recentAlerts = new Map();
let todayMarkedCount = 0;
let todayTotalCount = 0;
let liveStatusText = "Waiting for camera";

// =====================================================================
// Shared Utilities
// =====================================================================
function getInitials(name) {
    if (!name) return "--";
    return name.trim().split(/\s+/).map(n => n[0]).join("").substring(0, 2).toUpperCase();
}

function getAvatarToneClass(name) {
    const str = String(name || "");
    let hash = 0;
    for (let i = 0; i < str.length; i++) {
        hash = (hash * 31 + str.charCodeAt(i)) % 997;
    }
    return `av-tone-${Math.abs(hash) % 6}`;
}

function getDeptPillClass(dept) {
    const d = String(dept || "").toUpperCase();
    if (d === "BCA") return "dept-bca";
    if (d === "CSE") return "dept-cse";
    if (d === "MCA") return "dept-mca";
    if (d === "BBA") return "dept-bba";
    if (d.includes("IT")) return "dept-it";
    if (d.includes("PHARM")) return "dept-pharm";
    if (d.includes("B.COM")) return "dept-bcom";
    if (d.includes("B.A")) return "dept-ba";
    return "dept-bca";
}

function animateCount(el, target, suffix = "") {
    if (!el) return;
    const endVal = Number(target) || 0;
    const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced || endVal === 0) {
        el.innerText = `${endVal}${suffix}`;
        return;
    }
    const startTime = performance.now();
    const duration = 420;
    const step = (now) => {
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(endVal * eased);
        el.innerText = `${current}${suffix}`;
        if (progress < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
}

function flashButtonSuccess(btn, labelText) {
    if (!btn) return;
    const prevHTML = btn.innerHTML;
    btn.classList.add("btn-flash-success");
    btn.innerHTML = `<i class="fa-solid fa-check"></i> ${escapeHtml(labelText)}`;
    setTimeout(() => {
        btn.classList.remove("btn-flash-success");
        btn.innerHTML = prevHTML;
    }, 1500);
}

function escapeHtml(str) {
    return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

function getISTIsoDate() {
    const parts = new Intl.DateTimeFormat("en-CA", {
        timeZone: "Asia/Kolkata",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
    }).formatToParts(new Date());
    const map = {};
    parts.forEach(p => { map[p.type] = p.value; });
    return `${map.year}-${map.month}-${map.day}`;
}

function updateHeaderClock() {
    const clockEl = document.getElementById("current-clock-badge");
    const dateEl = document.getElementById("current-date-badge");
    const now = new Date();
    if (dateEl) {
        dateEl.innerText = now.toLocaleDateString("en-IN", {
            timeZone: "Asia/Kolkata",
            weekday: "short",
            day: "numeric",
            month: "short",
        });
    }
    if (clockEl) {
        clockEl.innerText = now.toLocaleTimeString("en-IN", {
            timeZone: "Asia/Kolkata",
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
            hour12: true,
        }).toUpperCase();
    }
}

// Toast Notifications
function showToast(message, type = "success") {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;

    let iconClass = "fa-circle-check";
    if (type === "warning") iconClass = "fa-triangle-exclamation";
    if (type === "error") iconClass = "fa-circle-xmark";
    if (type === "info") iconClass = "fa-circle-info";

    toast.innerHTML = `<i class="fa-solid ${iconClass}"></i><span>${escapeHtml(message)}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(16px)";
        toast.style.transition = "all 0.25s ease";
        setTimeout(() => toast.remove(), 260);
    }, 4000);
}

// =====================================================================
// Navigation Router
// =====================================================================
function getDeptDisplayLabel(dept) {
    if (!dept || dept === "All") return "All Departments";
    return dept;
}

function buildDeptSelectOptions(includeAllLabel = "All Departments") {
    const active = departmentsCatalog.filter(d => d.student_count > 0);
    const others = departmentsCatalog.filter(d => d.student_count === 0);
    const parts = includeAllLabel ? [`<option value="All">${escapeHtml(includeAllLabel)}</option>`] : [];

    if (active.length > 0) {
        parts.push(`<optgroup label="Active Departments">`);
        active.forEach(d => {
            parts.push(`<option value="${escapeHtml(d.code)}">${escapeHtml(d.code)} (${d.student_count})</option>`);
        });
        parts.push(`</optgroup>`);
    }
    if (others.length > 0) {
        parts.push(`<optgroup label="All IGNTU Departments (Amarkantak)">`);
        others.forEach(d => {
            const c = d.course_count > 0 ? ` · ${d.course_count}c` : "";
            parts.push(`<option value="${escapeHtml(d.code)}">${escapeHtml(d.code)}${c}</option>`);
        });
        parts.push(`</optgroup>`);
    }
    return parts.join("");
}

function buildDeptFullOptions() {
    const groups = new Map();
    departmentsCatalog.forEach(d => {
        const key = d.faculty || "IGNTU";
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(d);
    });
    const parts = [];
    groups.forEach((items, facultyName) => {
        parts.push(`<optgroup label="${escapeHtml(facultyName)}">`);
        items.forEach(d => {
            parts.push(`<option value="${escapeHtml(d.code)}">${escapeHtml(d.name)}</option>`);
        });
        parts.push(`</optgroup>`);
    });
    return parts.join("");
}

async function loadDepartments() {
    try {
        const res = await fetch(`${API_URL}/api/departments`);
        if (!res.ok) return;
        const data = await res.json();
        departmentsCatalog = Array.isArray(data.departments) ? data.departments : [];

        const globalSel = document.getElementById("global-department-select");
        const mobileSel = document.getElementById("mobile-department-select");
        const reportSel = document.getElementById("report-dept-filter");
        const fullOpts = buildDeptFullOptions();

        const groupedDesktop = buildDeptSelectOptions("All Departments");
        const groupedMobile = buildDeptSelectOptions("All Depts");

        if (globalSel) {
            globalSel.innerHTML = groupedDesktop;
            globalSel.value = selectedDepartment;
            if (globalSel.value !== selectedDepartment) {
                selectedDepartment = "All";
                globalSel.value = "All";
            }
        }
        if (mobileSel) {
            mobileSel.innerHTML = groupedMobile;
            mobileSel.value = selectedDepartment;
        }
        if (reportSel) {
            reportSel.innerHTML = groupedDesktop;
            reportSel.value = selectedDepartment;
        }

        ["reg-department", "course-dept-select", "manual-dept", "edit-student-dept"].forEach(id => {
            const sel = document.getElementById(id);
            if (!sel || departmentsCatalog.length === 0) return;
            const prev = sel.value;
            sel.innerHTML = fullOpts;
            if (selectedDepartment !== "All" && id !== "edit-student-dept") {
                sel.value = selectedDepartment;
            } else if (prev && [...sel.options].some(o => o.value === prev)) {
                sel.value = prev;
            }
        });

        const totalDeptsEl = document.getElementById("dept-stat-total-depts");
        if (totalDeptsEl) totalDeptsEl.innerText = departmentsCatalog.length;

        updateDepartmentLabels();
        if (activeTab === "departments") {
            renderDepartmentsDirectory();
        }
    } catch (err) {
        console.error("Failed to load departments:", err);
    }
}

function updateDepartmentLabels() {
    const label = getDeptDisplayLabel(selectedDepartment);
    const camName = document.getElementById("camera-section-name");
    if (camName) camName.innerText = label;

    const badge = document.getElementById("course-selected-dept-badge");
    if (badge) badge.innerText = label;
    const rosterHeading = document.getElementById("roster-heading-scope");
    if (rosterHeading) rosterHeading.innerText = label;

    const pageSubtitle = document.getElementById("page-subtitle");
    if (pageSubtitle && activeTab === "dashboard") {
        pageSubtitle.innerText = `IGNTU Amarkantak · ${label} Overview`;
    } else if (pageSubtitle && activeTab === "camera") {
        pageSubtitle.innerText = `Real-time multi-face recognition · ${label}`;
    } else if (pageSubtitle && activeTab === "departments") {
        pageSubtitle.innerText = `IGNTU Amarkantak departments, courses & student rosters · ${label}`;
    } else if (pageSubtitle && activeTab === "reports") {
        pageSubtitle.innerText = `Search, filter, and export verified logs · ${label}`;
    }
}

function onGlobalDepartmentChange(dept) {
    selectedDepartment = dept || "All";
    selectedCourseFilter = "All";
    localStorage.setItem("igntu_dept", selectedDepartment);

    const globalSel = document.getElementById("global-department-select");
    if (globalSel) globalSel.value = selectedDepartment;
    const mobileSel = document.getElementById("mobile-department-select");
    if (mobileSel) mobileSel.value = selectedDepartment;
    const reportSel = document.getElementById("report-dept-filter");
    if (reportSel) reportSel.value = selectedDepartment;

    if (selectedDepartment !== "All") {
        ["reg-department", "course-dept-select", "manual-dept"].forEach(id => {
            const sel = document.getElementById(id);
            if (sel) sel.value = selectedDepartment;
        });
        syncCourseSuggestions(selectedDepartment, "reg-course-suggestions");
        syncCourseSuggestions(selectedDepartment, "manual-course-suggestions");
    }

    updateDepartmentLabels();
    if (activeTab === "dashboard") {
        loadDashboardStats();
        loadLastSavedAttendance();
    } else if (activeTab === "camera") {
        loadLastSavedAttendance();
        loadTodayLog();
    } else if (activeTab === "register") {
        loadEnrolledDirectory();
    } else if (activeTab === "departments") {
        renderDepartmentsDirectory();
        loadCourses().then(() => loadDepartmentRoster());
    } else if (activeTab === "reports") {
        loadReports();
    }
    showToast(`Switched view to ${getDeptDisplayLabel(selectedDepartment)}`, "info");
}

function onReportDeptChange(dept) {
    selectedDepartment = dept || "All";
    localStorage.setItem("igntu_dept", selectedDepartment);
    const globalSel = document.getElementById("global-department-select");
    if (globalSel) globalSel.value = selectedDepartment;
    const mobileSel = document.getElementById("mobile-department-select");
    if (mobileSel) mobileSel.value = selectedDepartment;
    updateDepartmentLabels();
    loadReports();
}

function updateHeaderCta(tabId) {
    const cta = document.getElementById("header-cta-btn");
    if (!cta) return;
    if (tabId === "camera") {
        cta.style.display = "none";
        return;
    }
    cta.style.display = "inline-flex";
    if (tabId === "reports") {
        cta.innerHTML = `<i class="fa-solid fa-file-csv"></i> Export CSV`;
        cta.onclick = () => exportExcel();
    } else if (tabId === "departments") {
        cta.innerHTML = `<i class="fa-solid fa-user-plus"></i> Add Student`;
        cta.onclick = () => toggleManualStudentForm(true);
    } else if (tabId === "settings") {
        cta.innerHTML = `<i class="fa-solid fa-rotate"></i> Retrain Model`;
        cta.onclick = () => retrainModel();
    } else if (tabId === "register") {
        cta.innerHTML = `<i class="fa-solid fa-video"></i> Live Scanner`;
        cta.onclick = () => switchTab("camera");
    } else {
        cta.innerHTML = `<i class="fa-solid fa-camera"></i> Start Scan`;
        cta.onclick = () => switchTab("camera");
    }
}

function switchTab(tabId) {
    stopAllCameras();

    document.querySelectorAll(".nav-item").forEach(el => {
        el.classList.remove("active");
        el.removeAttribute("aria-current");
    });
    document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));

    activeTab = tabId;
    const btnEl = document.getElementById(`btn-${tabId}`);
    if (btnEl) {
        btnEl.classList.add("active");
        btnEl.setAttribute("aria-current", "page");
    }
    const paneEl = document.getElementById(`tab-${tabId}`);
    if (paneEl) paneEl.classList.add("active");

    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");
    updateHeaderCta(tabId);

    const deptLabel = getDeptDisplayLabel(selectedDepartment);

    if (tabId === "dashboard") {
        pageTitle.innerText = "Dashboard";
        pageSubtitle.innerText = `IGNTU Amarkantak · ${deptLabel} Overview`;
        loadDashboardStats();
        loadLastSavedAttendance();
        loadModelStatus();
    } else if (tabId === "register") {
        pageTitle.innerText = "Register Student";
        pageSubtitle.innerText = "Enroll 5 verified face photos for SFace recognition";
        clearRegistrationForm();
        loadEnrolledDirectory();
        const regSel = document.getElementById("reg-department");
        if (regSel) syncCourseSuggestions(regSel.value, "reg-course-suggestions");
    } else if (tabId === "departments") {
        pageTitle.innerText = "Departments & Courses";
        pageSubtitle.innerText = `IGNTU Amarkantak departments, courses & student rosters · ${deptLabel}`;
        loadDepartments().then(() => loadCourses().then(() => loadDepartmentRoster()));
    } else if (tabId === "camera") {
        pageTitle.innerText = "Live Attendance";
        pageSubtitle.innerText = `Real-time multi-face recognition · ${deptLabel}`;
        loadLastSavedAttendance();
        loadTodayLog();
        loadModelStatus();
    } else if (tabId === "reports") {
        pageTitle.innerText = "Reports & Export";
        pageSubtitle.innerText = `Search, filter, and export verified logs · ${deptLabel}`;
        const reportSel = document.getElementById("report-dept-filter");
        if (reportSel) reportSel.value = selectedDepartment;
        loadReports();
    } else if (tabId === "settings") {
        pageTitle.innerText = "Settings & Configuration";
        pageSubtitle.innerText = "Manage the recognition engine, thresholds, and camera source";
        loadSettings();
        loadModelStatus();
    }
    updateDepartmentLabels();
}

function setLiveBadgeState(isLive, labelText) {
    const badge = document.getElementById("live-status-badge");
    const label = document.getElementById("live-status-label");
    if (badge) {
        badge.classList.toggle("active", Boolean(isLive));
        badge.setAttribute("aria-hidden", isLive ? "false" : "true");
    }
    if (label) label.innerText = isLive ? (labelText || "LIVE") : "";
}

function updateCameraButtons() {
    const regActive = Boolean(registrationStream || isHardwareRegRunning);
    const attActive = Boolean(attendanceStream || isHardwareAttRunning);

    const regStart = document.getElementById("btn-reg-start");
    const regStop = document.getElementById("btn-reg-stop");
    if (regStart) regStart.disabled = regActive;
    if (regStop) regStop.disabled = !regActive;

    const attStart = document.getElementById("btn-att-start");
    const attStop = document.getElementById("btn-att-stop");
    if (attStart) attStart.disabled = attActive;
    if (attStop) attStop.disabled = !attActive;

    const guide = document.getElementById("reg-guide-overlay");
    if (guide) guide.style.display = regActive ? "flex" : "none";
}

function stopAllCameras() {
    if (registrationStream) {
        registrationStream.getTracks().forEach(track => track.stop());
        registrationStream = null;
    }
    if (attendanceStream) {
        attendanceStream.getTracks().forEach(track => track.stop());
        attendanceStream = null;
    }
    if (attendanceInterval) {
        clearInterval(attendanceInterval);
        attendanceInterval = null;
    }
    if (hardwareRegInterval) {
        clearInterval(hardwareRegInterval);
        hardwareRegInterval = null;
    }
    if (hardwareAttInterval) {
        clearInterval(hardwareAttInterval);
        hardwareAttInterval = null;
    }
    if (simRegInterval) {
        clearInterval(simRegInterval);
        simRegInterval = null;
    }
    if (simAttendanceInterval) {
        clearInterval(simAttendanceInterval);
        simAttendanceInterval = null;
    }
    isHardwareRegRunning = false;
    isHardwareAttRunning = false;

    const scanOverlay = document.getElementById("scan-overlay");
    if (scanOverlay) scanOverlay.style.display = "none";

    const attPlaceholder = document.getElementById("attendance-camera-placeholder");
    if (attPlaceholder) attPlaceholder.style.display = "flex";

    const regPlaceholder = document.getElementById("reg-camera-placeholder");
    if (regPlaceholder) regPlaceholder.style.display = "flex";

    const attCanvas = document.getElementById("attendance-canvas");
    if (attCanvas) {
        const ctx = attCanvas.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, attCanvas.width, attCanvas.height);
    }

    const regCanvas = document.getElementById("registration-canvas");
    if (regCanvas) regCanvas.style.display = "none";
    const regVideo = document.getElementById("registration-video");
    if (regVideo) regVideo.style.display = "block";

    const captureBtn = document.getElementById("btn-capture");
    if (captureBtn) captureBtn.disabled = true;

    setLiveBadgeState(false, "");
    liveStatusText = "Waiting for camera";
    const pill = document.getElementById("live-face-count-pill");
    if (pill) pill.innerText = "0 faces detected";
    updateLiveSummaryFooter();
    updateCameraButtons();
}

// =====================================================================
// SCREEN 1: DASHBOARD
// =====================================================================
async function loadDashboardStats() {
    try {
        const response = await fetch(`${API_URL}/api/dashboard/stats?department=${encodeURIComponent(selectedDepartment)}`);
        if (!response.ok) throw new Error("Failed to fetch dashboard statistics.");
        const data = await response.json();

        const total = Number(data.total_students || 0);
        const present = Number(data.present_today || 0);
        const absent = Number(data.absent_today || 0);
        const avg = Number(data.avg_attendance || 0);
        const todayPct = total > 0 ? Math.round((present / total) * 100) : 0;
        const absentPct = total > 0 ? Math.max(0, 100 - todayPct) : 0;

        animateCount(document.getElementById("stat-total-students"), total);
        animateCount(document.getElementById("stat-present-today"), present);
        animateCount(document.getElementById("stat-absent-today"), absent);
        animateCount(document.getElementById("stat-avg-attendance"), avg, "%");
        const presentPctEl = document.getElementById("stat-present-pct");
        if (presentPctEl) presentPctEl.innerText = `${todayPct}% of class`;

        const dateChip = document.getElementById("dash-today-date-chip");
        if (dateChip) dateChip.innerText = getISTIsoDate();

        // Animated dual-ring SVG Donut Chart (outer r=54 -> C=339.29, inner r=41 -> C=257.61)
        const outerC = 2 * Math.PI * 54;
        const innerC = 2 * Math.PI * 41;
        const presentLen = outerC * (Math.max(0, Math.min(100, todayPct)) / 100);
        const absentLen = outerC * (Math.max(0, Math.min(100, absentPct)) / 100);
        const avgOffset = innerC * (1 - Math.max(0, Math.min(100, avg)) / 100);

        const ringPresent = document.getElementById("dash-ring-fill");
        const ringAbsent = document.getElementById("dash-ring-absent");
        const ringAvg = document.getElementById("dash-ring-avg");
        const ringPctEl = document.getElementById("dash-ring-pct");
        const ringAvgLabel = document.getElementById("dash-ring-avg-label");

        if (ringPresent && ringAbsent) {
            ringPresent.style.strokeDasharray = `${outerC}`;
            ringAbsent.style.strokeDasharray = `${outerC}`;
            // Reset briefly to replay smooth radial sweep animation on tab/dept switches
            ringPresent.style.transition = "none";
            ringAbsent.style.transition = "none";
            ringPresent.style.strokeDashoffset = `${outerC}`;
            ringAbsent.style.strokeDashoffset = `${outerC}`;
            ringAbsent.style.transform = `rotate(${(todayPct / 100) * 360}deg)`;
            ringAbsent.style.transformOrigin = "70px 70px";
            if (ringAvg) {
                ringAvg.style.strokeDasharray = `${innerC}`;
                ringAvg.style.transition = "none";
                ringAvg.style.strokeDashoffset = `${innerC}`;
            }

            // Trigger smooth animated sweep on next frame
            requestAnimationFrame(() => {
                requestAnimationFrame(() => {
                    ringPresent.style.transition = "stroke-dashoffset 0.95s cubic-bezier(0.16, 1, 0.3, 1)";
                    ringAbsent.style.transition = "stroke-dashoffset 0.95s cubic-bezier(0.16, 1, 0.3, 1) 0.08s";
                    ringPresent.style.strokeDashoffset = `${outerC - presentLen}`;
                    ringAbsent.style.strokeDashoffset = `${outerC - absentLen}`;
                    if (ringAvg) {
                        ringAvg.style.transition = "stroke-dashoffset 1.1s cubic-bezier(0.16, 1, 0.3, 1) 0.16s";
                        ringAvg.style.strokeDashoffset = `${avgOffset}`;
                    }
                });
            });
        }

        animateCount(ringPctEl, todayPct, "%");
        if (ringAvgLabel) ringAvgLabel.innerText = `Avg ${avg}%`;

        const lp = document.getElementById("dash-legend-present");
        const la = document.getElementById("dash-legend-absent");
        if (lp) lp.innerText = present;
        if (la) la.innerText = absent;

        // Low attendance alerts list
        const alertList = document.getElementById("low-attendance-list");
        const alertCountBadge = document.getElementById("alert-count");
        const alerts = Array.isArray(data.low_attendance_alerts) ? data.low_attendance_alerts : [];

        alertList.innerHTML = "";
        alertCountBadge.innerText = `${alerts.length} student${alerts.length !== 1 ? "s" : ""}`;

        if (alerts.length === 0) {
            alertList.innerHTML = `
                <div class="empty-state">
                    <i class="fa-solid fa-circle-check text-green"></i>
                    <span>All students are currently above the 75% attendance threshold.</span>
                </div>
            `;
            return;
        }

        alerts.forEach(student => {
            const initials = getInitials(student.name);
            const isCritical = student.rate < 70;
            const barClass = isCritical ? "bg-red" : "bg-gold";
            const textClass = isCritical ? "text-red" : "text-gold";
            const avatarClass = isCritical ? "avatar-critical" : "avatar-risk";
            const severityBadge = isCritical
                ? `<span class="badge badge-danger">Critical</span>`
                : `<span class="badge badge-warning">At Risk</span>`;

            const safeName = escapeHtml(student.name);
            const safeId = escapeHtml(student.student_id);
            const safeJsName = JSON.stringify(String(student.name));

            alertList.insertAdjacentHTML("beforeend", `
                <div class="alert-item">
                    <div class="student-profile">
                        <div class="avatar ${avatarClass}">${escapeHtml(initials)}</div>
                        <div class="student-details">
                            <h4>${safeName}</h4>
                            <p>${safeId}</p>
                        </div>
                    </div>
                    <div class="alert-progress-wrapper">
                        <div class="progress-info">
                            <span class="${textClass}">${student.rate}%</span>
                        </div>
                        <div class="progress-bar-container">
                            <div class="progress-bar ${barClass}" style="width: ${Math.max(4, Math.min(100, student.rate))}%;"></div>
                        </div>
                    </div>
                    ${severityBadge}
                    <button type="button" class="btn btn-secondary btn-sm" onclick='sendNotification(${safeJsName}, "${student.rate}%")'>
                        <i class="fa-regular fa-paper-plane"></i> Notify
                    </button>
                </div>
            `);
        });
    } catch (err) {
        console.error(err);
        showToast("Error loading dashboard data", "error");
    }
}

function sendNotification(studentName, attendanceRate) {
    showToast(`Alert queued for ${studentName} (Current attendance: ${attendanceRate})`, "info");
}

// =====================================================================
// Camera Permission Helper
// =====================================================================
async function getCameraStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Camera API (getUserMedia) unavailable or requires HTTPS / localhost.");
    }
    const constraintList = [
        { video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" } },
        { video: { width: { ideal: 640 }, height: { ideal: 480 } } },
        { video: true }
    ];
    let lastError = null;
    for (const constraints of constraintList) {
        try {
            return await navigator.mediaDevices.getUserMedia(constraints);
        } catch (err) {
            lastError = err;
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") break;
        }
    }
    throw lastError;
}

// =====================================================================
// SCREEN 2: STUDENT REGISTRATION
// =====================================================================
async function loadEnrolledDirectory() {
    const listEl = document.getElementById("enrolled-students-list");
    const badgeEl = document.getElementById("reg-enrolled-badge");
    if (!listEl) return;

    try {
        const res = await fetch(`${API_URL}/api/students?department=${encodeURIComponent(selectedDepartment)}`);
        if (!res.ok) return;
        const data = await res.json();
        const enrolled = (data.students || []).filter(s => s.model_enrolled || s.photo_count > 0);
        if (badgeEl) badgeEl.innerText = `${data.enrolled_count || 0} active`;

        if (enrolled.length === 0) {
            listEl.innerHTML = `<div class="empty-state"><span>No face profiles enrolled for ${escapeHtml(getDeptDisplayLabel(selectedDepartment))}.</span></div>`;
            return;
        }

        listEl.innerHTML = enrolled.map(s => `
            <div class="enrolled-item">
                <div class="enrolled-item-left">
                    <div class="student-initials ${getAvatarToneClass(s.name)}">${escapeHtml(getInitials(s.name))}</div>
                    <div class="enrolled-item-info">
                        <h4>${escapeHtml(s.name)}</h4>
                        <p>${escapeHtml(s.student_id)} · ${escapeHtml(s.department || 'BCA')} · ${s.embedding_count} enc</p>
                    </div>
                </div>
                <span class="badge ${s.model_enrolled ? "badge-success" : "badge-warning"}">
                    ${s.model_enrolled ? "Verified" : "Unverified"}
                </span>
            </div>
        `).join("");
    } catch (err) {
        console.error("Failed to load student directory:", err);
    }
}

async function startRegistrationCamera() {
    const video = document.getElementById("registration-video");
    const placeholder = document.getElementById("reg-camera-placeholder");
    const captureBtn = document.getElementById("btn-capture");

    try {
        registrationStream = await getCameraStream();
        video.srcObject = registrationStream;
        video.style.display = "block";
        await video.play().catch(() => {});
        placeholder.style.display = "none";
        captureBtn.disabled = (capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED);
        updateCameraButtons();
        showToast("Browser camera active.", "success");
        return;
    } catch (err) {
        console.warn("Browser camera unavailable, trying Native Hardware Camera:", err);
    }

    try {
        const testRes = await fetch(`${API_URL}/api/camera/raw_frame`);
        if (testRes.ok) {
            startHardwareRegistrationFeed();
            showToast("Connected to Native System Camera (OpenCV).", "success");
            return;
        }
    } catch (err) {
        console.warn("Hardware camera check failed:", err);
    }

    showToast("No physical camera detected. Using simulation preview.", "warning");
    simulateRegistrationFeed();
}

function startHardwareRegistrationFeed() {
    const placeholder = document.getElementById("reg-camera-placeholder");
    placeholder.style.display = "none";
    const video = document.getElementById("registration-video");
    video.style.display = "none";
    const canvas = document.getElementById("registration-canvas");
    canvas.style.display = "block";
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext("2d");

    document.getElementById("btn-capture").disabled = (capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED);
    isHardwareRegRunning = true;
    let isFetching = false;

    hardwareRegInterval = setInterval(async () => {
        if (isFetching || !isHardwareRegRunning) return;
        isFetching = true;
        try {
            const res = await fetch(`${API_URL}/api/camera/raw_frame`);
            if (res.ok) {
                const data = await res.json();
                if (data.frame) {
                    const img = new Image();
                    img.onload = () => ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                    img.src = data.frame;
                }
            }
        } catch (e) {
            console.error("Hardware reg stream error:", e);
        } finally {
            isFetching = false;
        }
    }, 150);

    registrationStream = {
        getTracks: () => [{
            stop: () => {
                isHardwareRegRunning = false;
                if (hardwareRegInterval) clearInterval(hardwareRegInterval);
                fetch(`${API_URL}/api/camera/release`, { method: "POST" }).catch(() => {});
                canvas.style.display = "none";
                video.style.display = "block";
            }
        }]
    };
    updateCameraButtons();
}

function simulateRegistrationFeed() {
    const placeholder = document.getElementById("reg-camera-placeholder");
    placeholder.style.display = "none";
    const video = document.getElementById("registration-video");
    video.style.display = "none";
    const canvas = document.getElementById("registration-canvas");
    canvas.style.display = "block";
    canvas.width = 640;
    canvas.height = 400;
    const ctx = canvas.getContext("2d");

    document.getElementById("btn-capture").disabled = (capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED);

    simRegInterval = setInterval(() => {
        ctx.fillStyle = "#080b10";
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.ellipse(canvas.width / 2, canvas.height / 2 - 12, 62, 82, 0, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = "rgba(14, 165, 233, 0.9)";
        ctx.fillRect(14, 14, 144, 24);
        ctx.fillStyle = "#fff";
        ctx.font = "600 11px 'JetBrains Mono', monospace";
        ctx.fillText("SIMULATED CAMERA", 22, 30);
    }, 120);

    registrationStream = {
        getTracks: () => [{
            stop: () => {
                if (simRegInterval) clearInterval(simRegInterval);
                canvas.style.display = "none";
                video.style.display = "block";
            }
        }]
    };
    updateCameraButtons();
}

function capturePhoto() {
    if (capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED) return;

    const video = document.getElementById("registration-video");
    const displayCanvas = document.getElementById("registration-canvas");
    const offscreen = document.createElement("canvas");
    offscreen.width = 640;
    offscreen.height = 480;
    const offCtx = offscreen.getContext("2d");

    let captured = false;
    if (video && video.srcObject && video.readyState >= 2 && video.videoWidth > 0) {
        offCtx.translate(offscreen.width, 0);
        offCtx.scale(-1, 1);
        offCtx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
        offCtx.setTransform(1, 0, 0, 1, 0, 0);
        captured = true;
    } else if (displayCanvas && displayCanvas.width > 0 && displayCanvas.height > 0 && displayCanvas.style.display !== "none") {
        offCtx.drawImage(displayCanvas, 0, 0, offscreen.width, offscreen.height);
        captured = true;
    }

    if (!captured) {
        showToast("Camera feed is not ready. Start the camera and wait a moment.", "error");
        return;
    }

    // Reject completely black frames immediately
    const imgData = offCtx.getImageData(0, 0, offscreen.width, offscreen.height);
    let sum = 0;
    const step = 40;
    for (let i = 0; i < imgData.data.length; i += step) {
        sum += imgData.data[i] + imgData.data[i + 1] + imgData.data[i + 2];
    }
    if (sum / ((imgData.data.length / step) * 3) < 8) {
        showToast("Captured frame is too dark or blank. Check camera lighting.", "error");
        return;
    }

    capturedPhotos.push(offscreen.toDataURL("image/jpeg", 0.92));
    updateCaptureProgress();
    showToast(`Photo ${capturedPhotos.length}/5 captured`, "success");
    if (capturedPhotos.length === TOTAL_PHOTOS_REQUIRED) {
        showToast("5 photos ready! Click Save & Encode.", "info");
    }
}

function removeCapturedPhoto(index) {
    capturedPhotos.splice(index, 1);
    updateCaptureProgress();
}

function handlePhotoUpload(event) {
    const files = Array.from(event.target.files || []);
    event.target.value = "";
    if (files.length === 0) return;

    const remaining = TOTAL_PHOTOS_REQUIRED - capturedPhotos.length;
    if (remaining <= 0) {
        showToast("5 photos already loaded. Remove one or clear to replace.", "info");
        return;
    }

    files.slice(0, remaining).forEach(file => {
        const reader = new FileReader();
        reader.onload = (e) => {
            if (capturedPhotos.length < TOTAL_PHOTOS_REQUIRED) {
                capturedPhotos.push(e.target.result);
                updateCaptureProgress();
                if (capturedPhotos.length === TOTAL_PHOTOS_REQUIRED) {
                    showToast("5 photos loaded! Click Save & Encode.", "success");
                }
            }
        };
        reader.readAsDataURL(file);
    });
}

function updateCaptureProgress() {
    const strip = document.getElementById("thumb-strip");
    const statusText = document.getElementById("capture-status");
    const saveBtn = document.getElementById("btn-save-encode");
    const captureBtn = document.getElementById("btn-capture");

    if (strip) {
        const slots = [];
        for (let i = 0; i < TOTAL_PHOTOS_REQUIRED; i++) {
            if (capturedPhotos[i]) {
                slots.push(`
                    <div class="thumb-slot filled">
                        <img src="${capturedPhotos[i]}" alt="Captured face ${i + 1}">
                        <button type="button" class="thumb-remove-btn" onclick="removeCapturedPhoto(${i})" title="Remove photo ${i + 1}" aria-label="Remove photo ${i + 1}">
                            <i class="fa-solid fa-xmark"></i>
                        </button>
                    </div>
                `);
            } else {
                slots.push(`<div class="thumb-slot"><span>${i + 1}</span></div>`);
            }
        }
        strip.innerHTML = slots.join("");
    }

    if (statusText) statusText.innerText = `${capturedPhotos.length}/5 captured`;
    if (saveBtn) saveBtn.disabled = (capturedPhotos.length !== TOTAL_PHOTOS_REQUIRED);
    if (captureBtn) {
        const camOn = Boolean(registrationStream || isHardwareRegRunning);
        captureBtn.disabled = !camOn || capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED;
    }
}

function clearRegistrationForm() {
    const sid = document.getElementById("reg-student-id");
    const nm = document.getElementById("reg-full-name");
    const cs = document.getElementById("reg-course-section");
    if (sid) sid.value = "";
    if (nm) nm.value = "";
    if (cs) cs.value = "";
    capturedPhotos = [];
    updateCaptureProgress();
}

async function saveAndEncodeStudent() {
    const studentId = document.getElementById("reg-student-id").value.trim();
    const name = document.getElementById("reg-full-name").value.trim();
    const department = (document.getElementById("reg-department")?.value || "BCA").trim();
    const courseSection = document.getElementById("reg-course-section").value.trim();

    if (!studentId || !name) {
        showToast("Student ID and Full Name are required.", "error");
        return;
    }
    if (capturedPhotos.length !== TOTAL_PHOTOS_REQUIRED) {
        showToast("Please capture or upload exactly 5 photos.", "error");
        return;
    }

    const saveBtn = document.getElementById("btn-save-encode");
    const originalHTML = saveBtn.innerHTML;
    saveBtn.disabled = true;
    saveBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Encoding…`;

    try {
        const response = await fetch(`${API_URL}/api/students/register`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                student_id: studentId,
                name,
                department,
                course_section: courseSection,
                photos: capturedPhotos,
            })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Failed to register student.");

        showToast(data.message || "Student registered & encoded!", "success");
        clearRegistrationForm();
        loadDepartments();
        loadEnrolledDirectory();
        loadModelStatus();
    } catch (err) {
        console.error(err);
        showToast(err.message, "error");
    } finally {
        saveBtn.innerHTML = originalHTML;
        updateCaptureProgress();
    }
}

// =====================================================================
// SCREEN 3: LIVE ATTENDANCE
// =====================================================================
async function startAttendanceCamera() {
    const video = document.getElementById("attendance-video");
    const placeholder = document.getElementById("attendance-camera-placeholder");
    const canvas = document.getElementById("attendance-canvas");
    const scanOverlay = document.getElementById("scan-overlay");

    canvas.width = 640;
    canvas.height = 480;

    try {
        attendanceStream = await getCameraStream();
        video.srcObject = attendanceStream;
        await video.play().catch(() => {});
        placeholder.style.display = "none";
        scanOverlay.style.display = "block";
        setLiveBadgeState(true, "LIVE");
        updateCameraButtons();
        startProcessingFrames();
        showToast("Live multi-face scanner started.", "success");
        return;
    } catch (err) {
        console.warn("Browser camera unavailable, trying Native Hardware Camera:", err);
    }

    try {
        const testRes = await fetch(`${API_URL}/api/camera/native_frame`);
        if (testRes.ok) {
            placeholder.style.display = "none";
            scanOverlay.style.display = "block";
            setLiveBadgeState(true, "LIVE");
            startHardwareAttendanceFeed();
            showToast("Connected to Native System Camera (OpenCV).", "success");
            return;
        }
    } catch (err) {
        console.warn("Hardware attendance check failed:", err);
    }

    showToast("No physical camera detected. Running simulation preview.", "warning");
    simulateAttendanceFeed();
}

function startHardwareAttendanceFeed() {
    const canvas = document.getElementById("attendance-canvas");
    const ctx = canvas.getContext("2d");
    isHardwareAttRunning = true;
    let isFetching = false;

    hardwareAttInterval = setInterval(async () => {
        if (isFetching || !isHardwareAttRunning) return;
        isFetching = true;
        try {
            const res = await fetch(`${API_URL}/api/camera/native_frame`);
            if (res.ok) {
                const data = await res.json();
                if (data.annotated_frame) {
                    const img = new Image();
                    img.onload = () => ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                    img.src = data.annotated_frame;
                }
                handleFrameResult(data);
            }
        } catch (e) {
            console.error("Hardware att stream error:", e);
        } finally {
            isFetching = false;
        }
    }, 150);

    attendanceStream = {
        getTracks: () => [{
            stop: () => {
                isHardwareAttRunning = false;
                if (hardwareAttInterval) clearInterval(hardwareAttInterval);
                fetch(`${API_URL}/api/camera/release`, { method: "POST" }).catch(() => {});
            }
        }]
    };
    updateCameraButtons();
}

function startProcessingFrames() {
    const video = document.getElementById("attendance-video");
    const canvas = document.getElementById("attendance-canvas");
    const ctx = canvas.getContext("2d");

    const hiddenCanvas = document.createElement("canvas");
    hiddenCanvas.width = 640;
    hiddenCanvas.height = 480;
    const hCtx = hiddenCanvas.getContext("2d");

    let isProcessing = false;
    let initialDrawDone = false;

    attendanceInterval = setInterval(async () => {
        if (isProcessing) return;
        if (!video || video.readyState < 2 || video.videoWidth === 0) return;

        if (!initialDrawDone) {
            ctx.translate(canvas.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            initialDrawDone = true;
        }

        hCtx.translate(hiddenCanvas.width, 0);
        hCtx.scale(-1, 1);
        hCtx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
        hCtx.setTransform(1, 0, 0, 1, 0, 0);
        const dataURL = hiddenCanvas.toDataURL("image/jpeg", 0.88);

        isProcessing = true;
        try {
            const response = await fetch(`${API_URL}/api/process_frame`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ frame: dataURL })
            });
            const data = await response.json();
            if (data.annotated_frame) {
                const img = new Image();
                img.onload = () => ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                img.src = data.annotated_frame;
            }
            handleFrameResult(data);
        } catch (err) {
            console.error("Frame processing error:", err);
        } finally {
            isProcessing = false;
        }
    }, 120);
}

function simulateAttendanceFeed() {
    const placeholder = document.getElementById("attendance-camera-placeholder");
    placeholder.style.display = "none";
    const canvas = document.getElementById("attendance-canvas");
    const scanOverlay = document.getElementById("scan-overlay");
    scanOverlay.style.display = "block";
    setLiveBadgeState(true, "SIMULATION");

    const ctx = canvas.getContext("2d");
    let frameCount = 0;

    simAttendanceInterval = setInterval(() => {
        frameCount++;
        ctx.fillStyle = "#080b10";
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const offset = Math.sin(frameCount / 12) * 10;
        const bx = canvas.width / 2 - 75 + offset;
        const by = canvas.height / 2 - 90;
        ctx.strokeStyle = "rgba(56, 189, 248, 0.4)";
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, 150, 180);

        ctx.fillStyle = "rgba(241, 245, 249, 0.72)";
        ctx.font = "500 12px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.fillText("Camera offline · Simulation preview", canvas.width / 2, by + 210);
        ctx.textAlign = "left";

        ctx.fillStyle = "rgba(245, 158, 11, 0.92)";
        ctx.fillRect(16, 16, 148, 24);
        ctx.fillStyle = "#0b0e13";
        ctx.font = "700 10px 'JetBrains Mono', monospace";
        ctx.fillText("SIMULATION MODE", 28, 32);
    }, 120);

    attendanceStream = {
        getTracks: () => [{
            stop: () => {
                if (simAttendanceInterval) clearInterval(simAttendanceInterval);
                if (attendanceInterval) clearInterval(attendanceInterval);
            }
        }]
    };
    updateCameraButtons();
}

function updateLiveSummaryFooter() {
    const summaryText = document.getElementById("log-summary-text");
    if (summaryText) {
        summaryText.innerText = `${liveStatusText} · ${todayMarkedCount}/${todayTotalCount} marked today`;
    }
}

function renderLastSavedAttendance(record) {
    // 1. Live Attendance card
    const badgeEl = document.getElementById("last-saved-date-badge");
    const initialsEl = document.getElementById("last-saved-initials");
    const nameEl = document.getElementById("last-saved-name");
    const idEl = document.getElementById("last-saved-id");
    const statusEl = document.getElementById("last-saved-status");
    const timeEl = document.getElementById("last-saved-time");

    // 2. Dashboard summary card
    const dBadge = document.getElementById("dash-last-date-badge");
    const dInit = document.getElementById("dash-last-initials");
    const dName = document.getElementById("dash-last-name");
    const dId = document.getElementById("dash-last-id");
    const dTime = document.getElementById("dash-last-time");
    const dConf = document.getElementById("dash-last-conf");
    const dStatus = document.getElementById("dash-last-status");

    if (!record) {
        if (badgeEl) { badgeEl.innerText = "None"; badgeEl.classList.remove("is-today"); }
        if (initialsEl) initialsEl.innerText = "--";
        if (nameEl) nameEl.innerText = "No saved attendance yet";
        if (idEl) idEl.innerText = "Waiting for first verified scan";
        if (statusEl) { statusEl.className = "status-badge absent"; statusEl.innerText = "—"; }
        if (timeEl) timeEl.innerText = "—";

        if (dBadge) { dBadge.innerText = "None"; dBadge.classList.remove("is-today"); }
        if (dInit) dInit.innerText = "--";
        if (dName) dName.innerText = "No saved attendance yet";
        if (dId) dId.innerText = "Waiting for verified recognition";
        if (dTime) dTime.innerText = "—";
        if (dConf) dConf.innerText = "—";
        if (dStatus) dStatus.innerText = "—";
        return;
    }

    const st = record.status || "Present";
    const dateLabel = record.is_today ? "Today" : record.date;
    const initials = getInitials(record.name);

    if (badgeEl) {
        badgeEl.innerText = dateLabel;
        badgeEl.classList.toggle("is-today", Boolean(record.is_today));
    }
    if (initialsEl) initialsEl.innerText = initials;
    if (nameEl) nameEl.innerText = record.name;
    if (idEl) idEl.innerText = `${record.student_id}${record.confidence && record.confidence !== "—" ? ` · ${record.confidence}` : ""}`;
    if (statusEl) {
        statusEl.className = `status-badge ${st.toLowerCase()}`;
        statusEl.innerText = st;
    }
    if (timeEl) timeEl.innerText = record.time || "—";

    if (dBadge) {
        dBadge.innerText = dateLabel;
        dBadge.classList.toggle("is-today", Boolean(record.is_today));
    }
    if (dInit) dInit.innerText = initials;
    if (dName) dName.innerText = record.name;
    if (dId) dId.innerText = `${record.student_id}${record.course_section ? ` · ${record.course_section}` : ""}`;
    if (dTime) dTime.innerText = record.time || "—";
    if (dConf) dConf.innerText = record.confidence || "—";
    if (dStatus) {
        dStatus.innerText = st;
        dStatus.className = st === "Present" ? "text-green" : (st === "Late" ? "text-gold" : "text-red");
    }
}

async function loadLastSavedAttendance() {
    try {
        const response = await fetch(`${API_URL}/api/attendance/last?department=${encodeURIComponent(selectedDepartment)}`);
        if (!response.ok) return;
        const data = await response.json();
        renderLastSavedAttendance(data.last_saved || null);
    } catch (err) {
        console.error("Failed to fetch last saved attendance:", err);
    }
}

function handleFrameResult(data) {
    if (!data) return;

    const totalFaces = Number(data.faces_count || 0);
    const recCount = Number(data.recognized_count || 0);
    const unkCount = Number(data.unknown_count || 0);

    if (totalFaces === 0) {
        liveStatusText = "No face in view";
    } else {
        liveStatusText = `${totalFaces} face${totalFaces !== 1 ? "s" : ""} (${recCount} matched, ${unkCount} unknown)`;
    }
    const pill = document.getElementById("live-face-count-pill");
    if (pill) pill.innerText = totalFaces === 0 ? "0 faces detected" : liveStatusText;
    updateLiveSummaryFooter();

    if (data.last_saved_attendance !== undefined) {
        renderLastSavedAttendance(data.last_saved_attendance);
    }

    const newlyMarked = Array.isArray(data.newly_marked) ? data.newly_marked : [];
    const allRecs = Array.isArray(data.recognitions) ? data.recognitions : (data.recognition ? [data.recognition] : []);
    const recognizedRecs = allRecs.filter(r => r && r.recognized && r.student_id);

    if (newlyMarked.length > 0) {
        loadTodayLog();
        showAttendanceAlert(newlyMarked, false);
        newlyMarked.forEach(rec => {
            recentAlerts.set(rec.student_id, Date.now());
            showToast(`Attendance saved: ${rec.name} (${rec.status} at ${rec.time})`, "success");
        });
        return;
    }

    if (recognizedRecs.length > 0) {
        const now = Date.now();
        const readyAlready = recognizedRecs.filter(rec => {
            if (!rec.already_marked) return false;
            const lastTime = recentAlerts.get(rec.student_id) || 0;
            return (now - lastTime >= 8000);
        });
        if (readyAlready.length > 0) {
            readyAlready.forEach(rec => recentAlerts.set(rec.student_id, now));
            showAttendanceAlert(readyAlready, true);
        }
    }
}

function showAttendanceAlert(records, alreadyMarked) {
    if (!records || records.length === 0) return;

    const alertBox = document.getElementById("scan-success-alert");
    const nameEl = document.getElementById("success-student-info");
    const metaEl = document.getElementById("success-student-meta");

    if (records.length === 1) {
        const r = records[0];
        const t = r.saved_time || r.time || "—";
        const st = (r.saved_status || r.status || "Present").toLowerCase();
        nameEl.innerText = `${r.name} — ${r.student_id}`;
        metaEl.innerText = alreadyMarked
            ? `Already marked ${st} today at ${t} · Match ${r.confidence}`
            : `Saved ${st} at ${t} · Match ${r.confidence}`;
    } else {
        nameEl.innerText = records.map(r => r.name).join(" & ");
        const verb = alreadyMarked ? "Already marked" : "Saved";
        metaEl.innerText = `${verb}: ` + records.map(r => `${r.name.split(" ")[0]} (${r.saved_time || r.time || "—"}, ${r.confidence})`).join(" · ");
    }

    alertBox.style.display = "flex";
    alertBox.style.opacity = "1";
    alertBox.style.transform = "translateY(0)";

    if (successAlertTimeout) clearTimeout(successAlertTimeout);
    successAlertTimeout = setTimeout(() => {
        alertBox.style.opacity = "0";
        alertBox.style.transform = "translateY(8px)";
        alertBox.style.transition = "all 0.3s ease";
        setTimeout(() => {
            alertBox.style.display = "none";
            alertBox.style.opacity = "1";
            alertBox.style.transform = "translateY(0)";
        }, 300);
    }, 4500);
}

function setTodayLogFilter(status) {
    todayLogFilterStatus = status;
    document.querySelectorAll(".filter-pill").forEach(btn => {
        btn.classList.toggle("active", btn.dataset.status === status);
    });
    renderFilteredTodayLog();
}

function renderFilteredTodayLog() {
    const logList = document.getElementById("today-log-list");
    if (!logList) return;
    const query = (document.getElementById("today-log-search")?.value || "").trim().toLowerCase();

    const filtered = todayLogCache.filter(log => {
        const matchesStatus = todayLogFilterStatus === "all" || log.status.toLowerCase() === todayLogFilterStatus;
        const matchesQuery = !query || log.name.toLowerCase().includes(query) || String(log.student_id).toLowerCase().includes(query);
        return matchesStatus && matchesQuery;
    });

    if (filtered.length === 0) {
        logList.innerHTML = `<div class="empty-state"><span>No matching records found.</span></div>`;
        return;
    }

    logList.innerHTML = filtered.map(log => {
        const initials = escapeHtml(getInitials(log.name));
        const statusClass = escapeHtml(log.status.toLowerCase());
        return `
            <div class="log-item">
                <div class="log-item-left">
                    <div class="student-initials ${getAvatarToneClass(log.name)}">${initials}</div>
                    <div class="log-info-wrapper">
                        <div class="log-name">${escapeHtml(log.name)}</div>
                        <div class="log-sub-id">${escapeHtml(log.student_id)}</div>
                    </div>
                </div>
                <div class="log-badge-time">
                    <span class="status-badge ${statusClass}">${escapeHtml(log.status)}</span>
                    <span class="log-time">${escapeHtml(log.time)}</span>
                </div>
            </div>
        `;
    }).join("");
}

async function loadTodayLog() {
    try {
        const response = await fetch(`${API_URL}/api/attendance/today?department=${encodeURIComponent(selectedDepartment)}`);
        if (!response.ok) throw new Error("Failed to fetch today's logs.");
        const data = await response.json();
        todayLogCache = Array.isArray(data) ? data : [];

        const dateChip = document.getElementById("today-log-date");
        if (dateChip && todayLogCache.length > 0 && todayLogCache[0].date) {
            dateChip.innerText = todayLogCache[0].date;
        }

        todayTotalCount = todayLogCache.length;
        todayMarkedCount = todayLogCache.filter(l => l.status === "Present" || l.status === "Late").length;
        renderFilteredTodayLog();
        updateLiveSummaryFooter();
    } catch (err) {
        console.error(err);
        showToast("Error loading logs", "error");
    }
}

// =====================================================================
// SCREEN 4: REPORTS & EXPORT
// =====================================================================
function switchReportTab(reportType) {
    document.querySelectorAll(".report-tab").forEach(btn => {
        btn.classList.toggle("active", btn.innerText.toLowerCase() === reportType);
    });
    activeReportTab = reportType;
    loadReports();
}

function renderReportRows() {
    const tableBody = document.getElementById("report-table-body");
    if (!tableBody) return;
    const query = (document.getElementById("report-search-input")?.value || "").trim().toLowerCase();

    const rows = reportDataCache.filter(row => {
        if (!query) return true;
        return String(row.roll).toLowerCase().includes(query)
            || String(row.name).toLowerCase().includes(query)
            || String(row.department || '').toLowerCase().includes(query);
    });

    // Update live summary strip
    const pCount = rows.filter(r => r.status === "Present").length;
    const lCount = rows.filter(r => r.status === "Late").length;
    const aCount = rows.filter(r => r.status === "Absent").length;
    const rt = document.getElementById("rep-total-badge");
    const rp = document.getElementById("rep-present-badge");
    const rl = document.getElementById("rep-late-badge");
    const ra = document.getElementById("rep-absent-badge");
    if (rt) rt.innerText = `${rows.length} rows`;
    if (rp) rp.innerText = `${pCount} present`;
    if (rl) rl.innerText = `${lCount} late`;
    if (ra) ra.innerText = `${aCount} absent`;

    if (rows.length === 0) {
        tableBody.innerHTML = `
            <tr>
                <td colspan="7" style="text-align: center; color: var(--text-muted); padding: 36px;">
                    No records match the selected filters.
                </td>
            </tr>
        `;
        return;
    }

    tableBody.innerHTML = rows.map(row => {
        const statusClass = escapeHtml(row.status.toLowerCase());
        const pctVal = Math.max(0, Math.min(100, parseInt(row.total_pct, 10) || 0));
        const fillColor = pctVal >= 75 ? "var(--green)" : (pctVal >= 70 ? "var(--amber)" : "var(--rose)");
        const pctTextClass = pctVal < 75 ? "text-red" : "text-green";

        return `
            <tr>
                <td class="mono" style="font-weight: 600;">${escapeHtml(row.roll)}</td>
                <td>${escapeHtml(row.name)}</td>
                <td><span class="dept-pill ${getDeptPillClass(row.department)}">${escapeHtml(row.department || "BCA")}</span></td>
                <td class="mono" style="color: var(--text-secondary);">${escapeHtml(row.time)}</td>
                <td class="mono" style="color: var(--text-secondary);">${escapeHtml(row.confidence)}</td>
                <td>
                    <div class="table-pct-cell">
                        <div class="table-mini-bar">
                            <div class="table-mini-fill" style="width: ${pctVal}%; background-color: ${fillColor};"></div>
                        </div>
                        <span class="mono ${pctTextClass}" style="font-weight: 600;">${escapeHtml(row.total_pct)}</span>
                    </div>
                </td>
                <td><span class="status-badge ${statusClass}">${escapeHtml(row.status)}</span></td>
            </tr>
        `;
    }).join("");
}

async function loadReports() {
    const filterDate = document.getElementById("report-date-filter").value;
    const filterCourse = document.getElementById("report-course-filter").value;
    const filterDept = document.getElementById("report-dept-filter")?.value || selectedDepartment || "All";

    try {
        const response = await fetch(`${API_URL}/api/reports?date=${encodeURIComponent(filterDate)}&course=${encodeURIComponent(filterCourse)}&department=${encodeURIComponent(filterDept)}`);
        if (!response.ok) throw new Error("Failed to load report data.");
        const data = await response.json();
        reportDataCache = Array.isArray(data) ? data : [];
        renderReportRows();
    } catch (err) {
        console.error(err);
        showToast("Error fetching report rows", "error");
    }
}

function exportExcel() {
    const rows = document.querySelectorAll(".report-table tr");
    let csvContent = "data:text/csv;charset=utf-8,";
    rows.forEach(row => {
        const cols = row.querySelectorAll("td, th");
        const rowData = Array.from(cols).map(col => `"${col.innerText.replace(/"/g, '""').trim()}"`);
        csvContent += rowData.join(",") + "\r\n";
    });
    const dateFilter = document.getElementById("report-date-filter").value;
    const link = document.createElement("a");
    link.setAttribute("href", encodeURI(csvContent));
    link.setAttribute("download", `attendance_report_${dateFilter}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    showToast("CSV report downloaded.", "success");
}

function exportPDF() {
    window.print();
}

// =====================================================================
// SCREEN 5: SETTINGS & MODEL STATUS
// =====================================================================
async function loadSettings() {
    try {
        const response = await fetch(`${API_URL}/api/settings`);
        if (!response.ok) throw new Error("Failed to load settings.");
        const data = await response.json();

        document.getElementById("setting-threshold").value = data.threshold;
        document.getElementById("threshold-display").innerText = parseFloat(data.threshold).toFixed(2);
        document.getElementById("setting-late").value = data.late_threshold;
        document.getElementById("setting-camera").value = data.camera_source;
        document.getElementById("setting-email").checked = data.email_alerts;
        document.getElementById("setting-db").value = data.database_path;
    } catch (err) {
        console.error(err);
        showToast("Error loading system settings", "error");
    }
}

async function saveSettings() {
    try {
        const response = await fetch(`${API_URL}/api/settings`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                threshold: parseFloat(document.getElementById("setting-threshold").value),
                late_threshold: parseInt(document.getElementById("setting-late").value, 10),
                camera_source: document.getElementById("setting-camera").value,
                email_alerts: document.getElementById("setting-email").checked,
                database_path: document.getElementById("setting-db").value,
            })
        });
        if (!response.ok) throw new Error("Failed to update settings.");
        const submitBtn = document.querySelector("#settings-form button[type='submit']");
        flashButtonSuccess(submitBtn, "Saved!");
        showToast("System settings saved.", "success");
    } catch (err) {
        console.error(err);
        showToast(err.message, "error");
    }
}

async function loadModelStatus() {
    try {
        const response = await fetch(`${API_URL}/api/model/status`);
        if (!response.ok) return;
        const data = await response.json();

        const engName = data.engine || "Unknown";
        const enrolled = data.enrolled_count ?? 0;
        const embs = data.total_embeddings ?? 0;

        const engEl = document.getElementById("model-engine-name");
        const detEl = document.getElementById("model-detector-name");
        const cntEl = document.getElementById("model-enrolled-count");
        const embEl = document.getElementById("model-emb-count");
        if (engEl) engEl.innerText = engName;
        if (detEl) detEl.innerText = data.detector || "YuNet";
        if (cntEl) cntEl.innerText = enrolled;
        if (embEl) embEl.innerText = embs;

        const dEnrolled = document.getElementById("dash-legend-enrolled");
        if (dEnrolled) dEnrolled.innerText = enrolled;
        const statMeta = document.getElementById("stat-enrolled-meta");
        if (statMeta) statMeta.innerText = `${enrolled} face profile${enrolled !== 1 ? "s" : ""} active`;
    } catch (err) {
        console.error("Failed to fetch model status:", err);
    }
}

async function retrainModel() {
    const btn = document.getElementById("btn-retrain-model");
    const originalHTML = btn ? btn.innerHTML : "";
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Retraining…`;
    }
    try {
        const response = await fetch(`${API_URL}/api/retrain`, { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Retraining failed.");
        showToast(data.message || "Model retrained successfully.", "success");
        await loadModelStatus();
        loadEnrolledDirectory();
    } catch (err) {
        console.error(err);
        showToast(err.message, "error");
    } finally {
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = originalHTML;
        }
    }
}

// =====================================================================
// Departments, Courses & Student Roster Controller (IGNTU Amarkantak)
// =====================================================================
async function loadCourses() {
    try {
        const res = await fetch(`${API_URL}/api/courses?department=All`);
        if (!res.ok) return;
        const data = await res.json();
        coursesCatalog = Array.isArray(data.courses) ? data.courses : [];

        const totalCoursesEl = document.getElementById("dept-stat-total-courses");
        if (totalCoursesEl) {
            const visibleCount = selectedDepartment === "All"
                ? coursesCatalog.length
                : coursesCatalog.filter(c => c.department === selectedDepartment).length;
            totalCoursesEl.innerText = visibleCount;
            const metaEl = document.getElementById("dept-stat-courses-meta");
            if (metaEl) metaEl.innerText = selectedDepartment === "All" ? `${coursesCatalog.length} across IGNTU` : `In ${selectedDepartment}`;
        }

        const regDeptSel = document.getElementById("reg-department");
        if (regDeptSel) syncCourseSuggestions(regDeptSel.value, "reg-course-suggestions");
        const manualDeptSel = document.getElementById("manual-dept");
        if (manualDeptSel) syncCourseSuggestions(manualDeptSel.value, "manual-course-suggestions");

        if (activeTab === "departments") {
            renderDepartmentCourseChips();
            populateRosterCourseFilter();
        }
    } catch (err) {
        console.error("Failed to load courses:", err);
    }
}

function syncCourseSuggestions(deptCode, datalistId) {
    const dl = document.getElementById(datalistId);
    if (!dl) return;
    const matching = coursesCatalog.filter(c => !deptCode || deptCode === "All" || c.department === deptCode);
    const uniqueLabels = [...new Set(matching.map(c => c.label))];
    dl.innerHTML = uniqueLabels.map(lbl => `<option value="${escapeHtml(lbl)}"></option>`).join("");
}

function renderDepartmentsDirectory() {
    const listEl = document.getElementById("dept-directory-list");
    if (!listEl) return;
    const q = (document.getElementById("dept-directory-search")?.value || "").trim().toLowerCase();

    const filtered = departmentsCatalog.filter(d => {
        if (!q) return true;
        return d.code.toLowerCase().includes(q)
            || d.name.toLowerCase().includes(q)
            || (d.faculty || "").toLowerCase().includes(q);
    });

    if (filtered.length === 0) {
        listEl.innerHTML = `<div class="empty-state"><span>No matching IGNTU department found.</span></div>`;
        return;
    }

    listEl.innerHTML = filtered.map(d => {
        const isActive = selectedDepartment === d.code;
        const sPillCls = d.student_count > 0 ? "mini-count-pill has-students" : "mini-count-pill";
        const cBadge = d.course_count > 0 ? `<span class="mini-count-pill courses-pill">${d.course_count}c</span>` : "";
        return `
            <button type="button" class="dept-dir-item ${isActive ? "active" : ""}" onclick="selectDepartmentFromDirectory('${escapeHtml(d.code)}')">
                <div class="dept-dir-info">
                    <h4>${escapeHtml(d.name)}</h4>
                    <p>${escapeHtml(d.faculty || "IGNTU Amarkantak")} · ${escapeHtml(d.code)}</p>
                </div>
                <div class="dept-dir-counts">
                    ${cBadge}
                    <span class="${sPillCls}">${d.student_count}</span>
                </div>
            </button>
        `;
    }).join("");
}

function selectDepartmentFromDirectory(deptCode) {
    selectedDepartment = deptCode || "All";
    selectedCourseFilter = "All";
    localStorage.setItem("igntu_dept", selectedDepartment);

    const globalSel = document.getElementById("global-department-select");
    if (globalSel) globalSel.value = selectedDepartment;
    const mobileSel = document.getElementById("mobile-department-select");
    if (mobileSel) mobileSel.value = selectedDepartment;
    const reportSel = document.getElementById("report-dept-filter");
    if (reportSel) reportSel.value = selectedDepartment;

    if (selectedDepartment !== "All") {
        const cDept = document.getElementById("course-dept-select");
        if (cDept) cDept.value = selectedDepartment;
        const mDept = document.getElementById("manual-dept");
        if (mDept) mDept.value = selectedDepartment;
        syncCourseSuggestions(selectedDepartment, "manual-course-suggestions");
    }

    updateDepartmentLabels();
    renderDepartmentsDirectory();
    renderDepartmentCourseChips();
    populateRosterCourseFilter();
    loadDepartmentRoster();
}

function applyCoursePreset(courseName) {
    const input = document.getElementById("course-name-input");
    if (input) {
        input.value = courseName;
        input.focus();
    }
}

async function handleAddCourse(event) {
    event.preventDefault();
    const dept = document.getElementById("course-dept-select")?.value;
    const name = (document.getElementById("course-name-input")?.value || "").trim();
    const semester = document.getElementById("course-sem-select")?.value || "";
    const section = (document.getElementById("course-section-input")?.value || "").trim();
    const btn = document.getElementById("btn-add-course");

    if (!dept || !name) {
        showToast("Please select a department and enter a course name.", "warning");
        return;
    }

    if (btn) btn.disabled = true;
    try {
        const res = await fetch(`${API_URL}/api/courses`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ department: dept, name, semester, section }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not add course.");

        document.getElementById("course-name-input").value = "";
        document.getElementById("course-section-input").value = "";
        flashButtonSuccess(btn, "Course Added!");
        showToast(data.message || "Course added.", "success");

        selectedDepartment = dept;
        selectedCourseFilter = "All";
        localStorage.setItem("igntu_dept", selectedDepartment);
        await loadDepartments();
        await loadCourses();
        await loadDepartmentRoster();
    } catch (err) {
        showToast(err.message, "error");
    } finally {
        if (btn) btn.disabled = false;
    }
}

async function handleDeleteCourse(courseId, label, event) {
    if (event) event.stopPropagation();
    if (!confirm(`Remove course "${label}" from the list? Existing students will NOT be deleted.`)) return;
    try {
        const res = await fetch(`${API_URL}/api/courses/${courseId}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to delete course.");
        if (selectedCourseFilter === label) selectedCourseFilter = "All";
        showToast(`Removed "${label}"`, "info");
        await loadDepartments();
        await loadCourses();
        await loadDepartmentRoster();
    } catch (err) {
        showToast(err.message, "error");
    }
}

function renderDepartmentCourseChips() {
    const wrap = document.getElementById("dept-course-chips");
    const countText = document.getElementById("dept-courses-count-text");
    if (!wrap) return;

    const visible = selectedDepartment === "All"
        ? coursesCatalog
        : coursesCatalog.filter(c => c.department === selectedDepartment);

    if (countText) countText.innerText = `${visible.length} course${visible.length !== 1 ? "s" : ""}`;

    const totalCoursesEl = document.getElementById("dept-stat-total-courses");
    if (totalCoursesEl) totalCoursesEl.innerText = visible.length;
    const metaEl = document.getElementById("dept-stat-courses-meta");
    if (metaEl) metaEl.innerText = selectedDepartment === "All" ? `${coursesCatalog.length} across IGNTU` : `In ${selectedDepartment}`;

    if (visible.length === 0) {
        wrap.innerHTML = `<span class="text-muted" style="font-size: 0.79rem;">No courses yet for ${escapeHtml(getDeptDisplayLabel(selectedDepartment))}. Add one above (e.g. M.Sc 1st Sem).</span>`;
        return;
    }

    wrap.innerHTML = visible.map(c => {
        const isAct = selectedCourseFilter === c.label;
        const showDept = selectedDepartment === "All" ? `${c.department} · ` : "";
        return `
            <div class="course-chip ${isAct ? "active" : ""}" onclick="onRosterCourseFilterChange('${escapeHtml(c.label)}')">
                <span>${escapeHtml(showDept + c.label)}</span>
                <span class="course-chip-meta">${c.student_count}</span>
                <button type="button" class="course-chip-del" title="Remove course" aria-label="Remove ${escapeHtml(c.label)}" onclick="handleDeleteCourse(${c.id}, '${escapeHtml(c.label)}', event)">
                    <i class="fa-solid fa-xmark"></i>
                </button>
            </div>
        `;
    }).join("");
}

function populateRosterCourseFilter() {
    const sel = document.getElementById("roster-course-filter");
    if (!sel) return;
    const visible = selectedDepartment === "All"
        ? coursesCatalog
        : coursesCatalog.filter(c => c.department === selectedDepartment);
    const labels = [...new Set(visible.map(c => c.label))];

    sel.innerHTML = [`<option value="All">All Courses & Semesters</option>`].concat(
        labels.map(lbl => `<option value="${escapeHtml(lbl)}">${escapeHtml(lbl)}</option>`)
    ).join("");
    sel.value = labels.includes(selectedCourseFilter) ? selectedCourseFilter : "All";
    selectedCourseFilter = sel.value;
}

function onRosterCourseFilterChange(courseLabel) {
    selectedCourseFilter = courseLabel || "All";
    const sel = document.getElementById("roster-course-filter");
    if (sel) sel.value = selectedCourseFilter;
    renderDepartmentCourseChips();
    loadDepartmentRoster();
}

async function loadDepartmentRoster() {
    try {
        const params = new URLSearchParams({
            department: selectedDepartment || "All",
            course: selectedCourseFilter || "All",
        });
        const res = await fetch(`${API_URL}/api/students?${params.toString()}`);
        if (!res.ok) return;
        const data = await res.json();
        rosterStudentsCache = Array.isArray(data.students) ? data.students : [];

        const totalEl = document.getElementById("dept-stat-total-students");
        if (totalEl) totalEl.innerText = rosterStudentsCache.length;
        const faceEl = document.getElementById("dept-stat-face-enrolled");
        if (faceEl) faceEl.innerText = data.enrolled_count ?? 0;

        renderDepartmentRoster();
    } catch (err) {
        console.error("Failed to load roster:", err);
    }
}

function renderDepartmentRoster() {
    const tbody = document.getElementById("dept-roster-tbody");
    const countBadge = document.getElementById("roster-count-badge");
    const faceBadge = document.getElementById("roster-face-badge");
    if (!tbody) return;

    const q = (document.getElementById("roster-search-input")?.value || "").trim().toLowerCase();
    const filtered = rosterStudentsCache.filter(s => {
        if (!q) return true;
        return (s.student_id || "").toLowerCase().includes(q)
            || (s.name || "").toLowerCase().includes(q)
            || (s.department || "").toLowerCase().includes(q)
            || (s.course_section || "").toLowerCase().includes(q);
    });

    if (countBadge) countBadge.innerText = `${filtered.length} student${filtered.length !== 1 ? "s" : ""}`;
    if (faceBadge) faceBadge.innerText = `${filtered.filter(s => s.model_enrolled).length} face ready`;

    if (filtered.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="7">
                    <div class="empty-state">
                        <i class="fa-solid fa-user-group"></i>
                        <span>No students found in ${escapeHtml(getDeptDisplayLabel(selectedDepartment))}${selectedCourseFilter !== "All" ? ` · ${escapeHtml(selectedCourseFilter)}` : ""}. Click <strong>Add Student Manually</strong> to build this class list.</span>
                    </div>
                </td>
            </tr>
        `;
        return;
    }

    tbody.innerHTML = filtered.map(s => {
        const deptCls = getDeptPillClass(s.department);
        const faceHtml = s.model_enrolled
            ? `<span class="badge badge-success"><i class="fa-solid fa-check"></i> Enrolled (${s.embedding_count || s.photo_count})</span>`
            : `<span class="badge badge-warning">Pending Photo</span>`;
        const pct = s.attendance_pct;
        let pctHtml = `<span class="text-muted mono">—</span>`;
        if (pct !== null && pct !== undefined) {
            const barCol = pct >= 75 ? "var(--green)" : (pct >= 65 ? "var(--amber)" : "var(--red)");
            pctHtml = `
                <div class="table-pct-cell">
                    <div class="table-mini-bar"><div class="table-mini-fill" style="width: ${pct}%; background: ${barCol};"></div></div>
                    <span class="mono" style="font-weight: 600; color: ${barCol};">${pct}%</span>
                </div>
            `;
        }
        return `
            <tr>
                <td class="mono" style="font-weight: 600;">${escapeHtml(s.student_id)}</td>
                <td style="font-weight: 600;">${escapeHtml(s.name)}</td>
                <td><span class="dept-pill ${deptCls}">${escapeHtml(s.department || "BCA")}</span></td>
                <td>${escapeHtml(s.course_section || "—")}</td>
                <td>${faceHtml}</td>
                <td>${pctHtml}</td>
                <td style="text-align: right;">
                    <div class="row-actions">
                        <button type="button" class="icon-action-btn" title="Edit department / course" aria-label="Edit ${escapeHtml(s.name)}" onclick="openEditStudentModal('${escapeHtml(s.student_id)}')">
                            <i class="fa-solid fa-pen"></i>
                        </button>
                        <button type="button" class="icon-action-btn danger" title="Remove student" aria-label="Delete ${escapeHtml(s.name)}" onclick="handleDeleteStudent('${escapeHtml(s.student_id)}', '${escapeHtml(s.name)}')">
                            <i class="fa-solid fa-trash"></i>
                        </button>
                    </div>
                </td>
            </tr>
        `;
    }).join("");
}

function toggleManualStudentForm(forceState) {
    const form = document.getElementById("manual-student-form");
    if (!form) return;
    const shouldShow = typeof forceState === "boolean" ? forceState : form.style.display === "none";
    form.style.display = shouldShow ? "block" : "none";
    if (shouldShow) {
        const mDept = document.getElementById("manual-dept");
        if (mDept && selectedDepartment !== "All") mDept.value = selectedDepartment;
        if (mDept) syncCourseSuggestions(mDept.value, "manual-course-suggestions");
        const mCourse = document.getElementById("manual-course");
        if (mCourse && selectedCourseFilter !== "All") mCourse.value = selectedCourseFilter;
        document.getElementById("manual-sid")?.focus();
    }
}

async function handleAddManualStudent(event) {
    event.preventDefault();
    const student_id = (document.getElementById("manual-sid")?.value || "").trim();
    const name = (document.getElementById("manual-name")?.value || "").trim();
    const department = document.getElementById("manual-dept")?.value || "BCA";
    const course_section = (document.getElementById("manual-course")?.value || "").trim();

    if (!student_id || !name) {
        showToast("Student ID and Full Name are required.", "warning");
        return;
    }

    try {
        const res = await fetch(`${API_URL}/api/students/manual`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ student_id, name, department, course_section }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Failed to add student.");

        showToast(data.message || "Student added.", "success");
        document.getElementById("manual-sid").value = "";
        document.getElementById("manual-name").value = "";
        await loadDepartments();
        await loadCourses();
        await loadDepartmentRoster();
    } catch (err) {
        showToast(err.message, "error");
    }
}

function openEditStudentModal(studentId) {
    const student = rosterStudentsCache.find(s => s.student_id === studentId);
    if (!student) return;
    document.getElementById("edit-student-id").value = student.student_id;
    document.getElementById("edit-student-sid-label").innerText = `Roll ID: ${student.student_id}`;
    document.getElementById("edit-student-name").value = student.name || "";
    const deptSel = document.getElementById("edit-student-dept");
    if (deptSel) {
        deptSel.value = student.department || "BCA";
        syncCourseSuggestions(deptSel.value, "edit-course-suggestions");
    }
    document.getElementById("edit-student-course").value = student.course_section || "";
    document.getElementById("edit-student-modal").style.display = "flex";
}

function closeEditStudentModal() {
    const modal = document.getElementById("edit-student-modal");
    if (modal) modal.style.display = "none";
}

async function handleSaveStudentEdit(event) {
    event.preventDefault();
    const sid = document.getElementById("edit-student-id").value;
    const name = (document.getElementById("edit-student-name").value || "").trim();
    const department = document.getElementById("edit-student-dept").value;
    const course_section = (document.getElementById("edit-student-course").value || "").trim();
    try {
        const res = await fetch(`${API_URL}/api/students/${encodeURIComponent(sid)}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name, department, course_section }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not update student.");
        closeEditStudentModal();
        showToast(data.message || "Student updated.", "success");
        await loadDepartments();
        await loadCourses();
        await loadDepartmentRoster();
    } catch (err) {
        showToast(err.message, "error");
    }
}

async function handleDeleteStudent(studentId, name) {
    if (!confirm(`Remove "${name}" (${studentId}) and their attendance history from the roster?`)) return;
    try {
        const res = await fetch(`${API_URL}/api/students/${encodeURIComponent(studentId)}`, { method: "DELETE" });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Could not remove student.");
        showToast(`Removed ${name}`, "info");
        await loadDepartments();
        await loadCourses();
        await loadDepartmentRoster();
    } catch (err) {
        showToast(err.message, "error");
    }
}

// =====================================================================
// App Initialization
// =====================================================================
function initButtonRipples() {
    document.addEventListener("pointerdown", (e) => {
        const target = e.target.closest(".btn, .nav-item, .filter-pill, .report-tab, .preset-chip");
        if (!target || target.disabled) return;
        const rect = target.getBoundingClientRect();
        const size = Math.max(rect.width, rect.height);
        const ripple = document.createElement("span");
        ripple.className = "ripple-wave";
        ripple.style.width = `${size}px`;
        ripple.style.height = `${size}px`;
        ripple.style.left = `${e.clientX - rect.left - size / 2}px`;
        ripple.style.top = `${e.clientY - rect.top - size / 2}px`;
        target.appendChild(ripple);
        setTimeout(() => ripple.remove(), 580);
    }, { passive: true });
}

window.addEventListener("DOMContentLoaded", async () => {
    initButtonRipples();
    updateHeaderClock();
    setInterval(updateHeaderClock, 1000);

    const reportDateInput = document.getElementById("report-date-filter");
    if (reportDateInput) reportDateInput.value = getISTIsoDate();

    await loadDepartments();
    await loadCourses();
    switchTab("dashboard");
});
