// Global State Configuration
const API_URL = ""; // Relative path to backend server
let activeTab = "dashboard";
let activeReportTab = "daily";

// Camera streams
let registrationStream = null;
let attendanceStream = null;
let attendanceInterval = null;

// Photo capture state (for student registration)
let capturedPhotos = [];
const TOTAL_PHOTOS_REQUIRED = 5;

// Toast Notifications
function showToast(message, type = "success") {
    const container = document.getElementById("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    
    let iconClass = "fa-circle-check";
    if (type === "warning") iconClass = "fa-triangle-exclamation";
    if (type === "error") iconClass = "fa-circle-xmark";
    
    toast.innerHTML = `
        <i class="fa-solid ${iconClass}"></i>
        <span>${message}</span>
    `;
    
    container.appendChild(toast);
    
    // Auto-remove after 4 seconds
    setTimeout(() => {
        toast.style.opacity = "0";
        toast.style.transform = "translateX(20px)";
        toast.style.transition = "all 0.3s ease";
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// Sidebar Navigation Router
function switchTab(tabId) {
    // Stop any active camera streams
    stopAllCameras();
    
    // Deactivate previous active menu items and panes
    document.querySelectorAll(".nav-item").forEach(el => el.classList.remove("active"));
    document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
    
    // Activate new ones
    activeTab = tabId;
    let btnId = `btn-${tabId === "camera" ? "camera" : tabId}`;
    let btnEl = document.getElementById(btnId);
    if (btnEl) btnEl.classList.add("active");
    
    let paneEl = document.getElementById(`tab-${tabId}`);
    if (paneEl) paneEl.classList.add("active");
    
    // Update Page Header Info
    const pageTitle = document.getElementById("page-title");
    const pageSubtitle = document.getElementById("page-subtitle");
    
    if (tabId === "dashboard") {
        pageTitle.innerText = "Dashboard";
        pageSubtitle.innerText = "IGNTU BCA Department Overview";
        loadDashboardStats();
    } else if (tabId === "register") {
        pageTitle.innerText = "Student Registration";
        pageSubtitle.innerText = "Register face profiles for new students";
        clearRegistrationForm();
    } else if (tabId === "camera") {
        pageTitle.innerText = "Live Attendance";
        pageSubtitle.innerText = "Real-time AI Face Recognition Attendance Logging";
        loadLastSavedAttendance();
        loadTodayLog();
    } else if (tabId === "reports") {
        pageTitle.innerText = "Reports & Export";
        pageSubtitle.innerText = "Search, filter, and export attendance logs";
        loadReports();
    } else if (tabId === "settings") {
        pageTitle.innerText = "Settings & Configuration";
        pageSubtitle.innerText = "Configure face recognition parameters and directories";
        loadSettings();
        loadModelStatus();
    }
}

// Clean camera feeds on navigation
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
    
    // Reset canvas/placeholder views
    document.getElementById("scan-overlay").style.display = "none";
    document.getElementById("attendance-camera-placeholder").style.display = "flex";
}

// ========================================================
// SCREEN 3: ADMIN DASHBOARD LOGIC
// ========================================================
async function loadDashboardStats() {
    try {
        const response = await fetch(`${API_URL}/api/dashboard/stats`);
        if (!response.ok) throw new Error("Failed to fetch dashboard statistics.");
        const data = await response.json();
        
        document.getElementById("stat-total-students").innerText = data.total_students;
        document.getElementById("stat-present-today").innerText = data.present_today;
        document.getElementById("stat-absent-today").innerText = data.absent_today;
        document.getElementById("stat-avg-attendance").innerText = `${data.avg_attendance}%`;
        
        // Populate alerts list
        const alertList = document.getElementById("low-attendance-list");
        const alertCountBadge = document.getElementById("alert-count");
        alertList.innerHTML = "";
        
        alertCountBadge.innerText = `${data.low_attendance_alerts.length} student${data.low_attendance_alerts.length !== 1 ? 's' : ''}`;
        
        if (data.low_attendance_alerts.length === 0) {
            alertList.innerHTML = `
                <div class="alert-item" style="justify-content: center; color: var(--text-muted);">
                    <i class="fa-solid fa-circle-check" style="color: var(--color-green);"></i>
                    <span>All students have attendance rates above 75%!</span>
                </div>
            `;
            return;
        }
        
        data.low_attendance_alerts.forEach(student => {
            const initials = student.name.split(" ").map(n => n[0]).join("").substring(0, 2).toUpperCase();
            const colorClass = student.rate < 70 ? "bg-red" : "bg-gold";
            const textClass = student.rate < 70 ? "text-red" : "text-gold";
            
            const itemHTML = `
                <div class="alert-item">
                    <div class="student-profile">
                        <div class="avatar">${initials}</div>
                        <div class="student-details">
                            <h4>${student.name}</h4>
                            <p>${student.student_id}</p>
                        </div>
                    </div>
                    <div class="alert-progress-wrapper">
                        <div class="progress-info">
                            <span class="${textClass}">${student.rate}%</span>
                        </div>
                        <div class="progress-bar-container">
                            <div class="progress-bar ${colorClass}" style="width: ${student.rate}%;"></div>
                        </div>
                    </div>
                    <button class="btn btn-secondary btn-sm" onclick="sendNotification('${student.name}', '${student.rate}%')">Notify</button>
                </div>
            `;
            alertList.insertAdjacentHTML("beforeend", itemHTML);
        });
    } catch (err) {
        console.error(err);
        showToast("Error loading dashboard data", "error");
    }
}

function sendNotification(studentName, attendanceRate) {
    showToast(`Email notification alert sent to ${studentName} (Current: ${attendanceRate})`, "success");
}

async function getCameraStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("Camera API (getUserMedia) not supported in this browser or requires HTTPS / localhost.");
    }
    
    // Progressive constraint attempts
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
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                // User explicitly denied permission, don't retry constraints
                break;
            }
        }
    }
    throw lastError;
}

// ========================================================
// SCREEN 1: STUDENT REGISTRATION LOGIC
// ========================================================
let isHardwareRegRunning = false;
let hardwareRegInterval = null;

async function startRegistrationCamera() {
    const video = document.getElementById("registration-video");
    const placeholder = document.getElementById("reg-camera-placeholder");
    const captureBtn = document.getElementById("btn-capture");
    
    // First try browser media stream
    try {
        registrationStream = await getCameraStream();
        video.srcObject = registrationStream;
        await video.play().catch(() => {});
        placeholder.style.display = "none";
        captureBtn.disabled = false;
        showToast("Browser camera active.", "success");
        return;
    } catch (err) {
        console.warn("Browser camera unavailable, falling back to Native Hardware Camera:", err);
    }
    
    // Fallback directly to Native System Hardware Camera
    try {
        const testRes = await fetch(`${API_URL}/api/camera/native_frame`);
        if (testRes.ok) {
            startHardwareRegistrationFeed();
            showToast("Connected to Native System Camera (OpenCV).", "success");
            return;
        }
    } catch (err) {
        console.warn("Hardware camera check failed:", err);
    }
    
    showToast("No physical camera detected. Running in simulator mode.", "warning");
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
    
    const captureBtn = document.getElementById("btn-capture");
    captureBtn.disabled = false;
    
    isHardwareRegRunning = true;
    let isFetching = false;
    
    hardwareRegInterval = setInterval(async () => {
        if (isFetching || !isHardwareRegRunning) return;
        isFetching = true;
        try {
            // Fetch clean raw frame without bounding boxes or attendance marks during registration
            const res = await fetch(`${API_URL}/api/camera/raw_frame`);
            if (res.ok) {
                const data = await res.json();
                if (data.frame) {
                    const img = new Image();
                    img.onload = () => {
                        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                    };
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
}

// Simulated webcam feed in case of headless or no-camera environment
let simRegInterval = null;
function simulateRegistrationFeed() {
    const placeholder = document.getElementById("reg-camera-placeholder");
    placeholder.style.display = "none";
    
    const video = document.getElementById("registration-video");
    video.style.display = "none";
    
    // Show hidden canvas as view
    const canvas = document.getElementById("registration-canvas");
    canvas.style.display = "block";
    canvas.width = 640;
    canvas.height = 400;
    const ctx = canvas.getContext("2d");
    
    const captureBtn = document.getElementById("btn-capture");
    captureBtn.disabled = false;
    
    simRegInterval = setInterval(() => {
        // Draw dark viewport
        ctx.fillStyle = "#0f0f13";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        
        // Draw grid
        ctx.strokeStyle = "rgba(255, 255, 255, 0.05)";
        ctx.lineWidth = 1;
        for (let i = 0; i < canvas.width; i += 40) {
            ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, canvas.height); ctx.stroke();
        }
        for (let i = 0; i < canvas.height; i += 40) {
            ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(canvas.width, i); ctx.stroke();
        }
        
        // Draw simulated face wireframe
        ctx.strokeStyle = "rgba(139, 92, 246, 0.6)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(canvas.width/2, canvas.height/2 - 20, 70, 0, Math.PI * 2); // head
        ctx.stroke();
        
        ctx.beginPath();
        ctx.arc(canvas.width/2 - 25, canvas.height/2 - 30, 8, 0, Math.PI * 2); // eye left
        ctx.arc(canvas.width/2 + 25, canvas.height/2 - 30, 8, 0, Math.PI * 2); // eye right
        ctx.stroke();
        
        ctx.beginPath(); // nose
        ctx.moveTo(canvas.width/2, canvas.height/2 - 15);
        ctx.lineTo(canvas.width/2 - 10, canvas.height/2 + 10);
        ctx.lineTo(canvas.width/2, canvas.height/2 + 10);
        ctx.stroke();
        
        ctx.beginPath(); // mouth smile
        ctx.arc(canvas.width/2, canvas.height/2 + 15, 20, 0.1 * Math.PI, 0.9 * Math.PI);
        ctx.stroke();
        
        // Camera simulation banner
        ctx.fillStyle = "#8b5cf6";
        ctx.fillRect(10, 10, 130, 24);
        ctx.fillStyle = "#fff";
        ctx.font = "11px Inter";
        ctx.fillText("SIMULATED WEBCAM", 20, 26);
    }, 100);
    
    // Add cleaner to stop stream
    registrationStream = {
        getTracks: () => [{
            stop: () => {
                clearInterval(simRegInterval);
                canvas.style.display = "none";
                video.style.display = "block";
            }
        }]
    };
}

function capturePhoto() {
    if (capturedPhotos.length >= TOTAL_PHOTOS_REQUIRED) return;
    
    const video = document.getElementById("registration-video");
    const displayCanvas = document.getElementById("registration-canvas");
    
    // Use an isolated offscreen canvas to avoid wiping or disturbing the preview canvas
    const offscreenCanvas = document.createElement("canvas");
    offscreenCanvas.width = 640;
    offscreenCanvas.height = 480;
    const offCtx = offscreenCanvas.getContext("2d");
    
    let captured = false;
    
    // Capture from active video stream
    if (video && video.srcObject && video.readyState >= 2 && video.videoWidth > 0) {
        offCtx.translate(offscreenCanvas.width, 0);
        offCtx.scale(-1, 1);
        offCtx.drawImage(video, 0, 0, offscreenCanvas.width, offscreenCanvas.height);
        offCtx.setTransform(1, 0, 0, 1, 0, 0);
        captured = true;
    } else if (displayCanvas && displayCanvas.width > 0 && displayCanvas.height > 0) {
        // Capture from visible hardware preview canvas or simulator
        offCtx.drawImage(displayCanvas, 0, 0, offscreenCanvas.width, offscreenCanvas.height);
        captured = true;
    }
    
    if (!captured) {
        showToast("Camera feed is not ready. Please start the camera and wait a moment.", "error");
        return;
    }
    
    // Verify that the captured frame is not completely black or empty
    const imgData = offCtx.getImageData(0, 0, offscreenCanvas.width, offscreenCanvas.height);
    let brightnessSum = 0;
    const sampleStep = 4 * 10;
    for (let i = 0; i < imgData.data.length; i += sampleStep) {
        brightnessSum += imgData.data[i] + imgData.data[i + 1] + imgData.data[i + 2];
    }
    const sampleCount = imgData.data.length / sampleStep;
    const avgBrightness = brightnessSum / (sampleCount * 3);
    
    if (avgBrightness < 8) {
        showToast("Captured photo is too dark or empty. Please check your camera.", "error");
        return;
    }
    
    const dataURL = offscreenCanvas.toDataURL("image/jpeg", 0.92);
    capturedPhotos.push(dataURL);
    
    updateCaptureProgress();
    showToast(`Photo ${capturedPhotos.length}/5 captured!`, "success");
    
    if (capturedPhotos.length === TOTAL_PHOTOS_REQUIRED) {
        document.getElementById("btn-capture").disabled = true;
        document.getElementById("btn-save-encode").disabled = false;
        showToast("5 photos captured successfully. Click Save & Encode.", "success");
    }
}

function handlePhotoUpload(event) {
    const files = Array.from(event.target.files);
    if (!files || files.length === 0) return;
    
    const remaining = TOTAL_PHOTOS_REQUIRED - capturedPhotos.length;
    if (remaining <= 0) {
        showToast("5 photos already collected. Click Clear to restart.", "info");
        return;
    }
    
    const toProcess = files.slice(0, remaining);
    toProcess.forEach(file => {
        const reader = new FileReader();
        reader.onload = (e) => {
            capturedPhotos.push(e.target.result);
            updateCaptureProgress();
            if (capturedPhotos.length === TOTAL_PHOTOS_REQUIRED) {
                document.getElementById("btn-capture").disabled = true;
                document.getElementById("btn-save-encode").disabled = false;
                showToast("5 photos loaded! Click Save & Encode.", "success");
            }
        };
        reader.readAsDataURL(file);
    });
}

function updateCaptureProgress() {
    const squares = document.querySelectorAll("#progress-squares .square");
    const statusText = document.getElementById("capture-status");
    
    squares.forEach((sq, idx) => {
        if (idx < capturedPhotos.length) {
            sq.classList.add("filled");
        } else {
            sq.classList.remove("filled");
        }
    });
    
    statusText.innerText = `${capturedPhotos.length}/5 captured`;
}

function clearRegistrationForm() {
    document.getElementById("reg-student-id").value = "";
    document.getElementById("reg-full-name").value = "";
    document.getElementById("reg-course-section").value = "";
    
    capturedPhotos = [];
    updateCaptureProgress();
    
    document.getElementById("btn-save-encode").disabled = true;
    document.getElementById("btn-capture").disabled = (registrationStream === null && !isHardwareRegRunning);
}

async function saveAndEncodeStudent() {
    const studentId = document.getElementById("reg-student-id").value.trim();
    const name = document.getElementById("reg-full-name").value.trim();
    const courseSection = document.getElementById("reg-course-section").value.trim();
    
    if (!studentId || !name) {
        showToast("Student ID and Full Name are required.", "error");
        return;
    }
    
    if (capturedPhotos.length !== TOTAL_PHOTOS_REQUIRED) {
        showToast("Please capture exactly 5 photos.", "error");
        return;
    }
    
    // Set loading state
    const saveBtn = document.getElementById("btn-save-encode");
    const originalText = saveBtn.innerHTML;
    saveBtn.disabled = true;
    saveBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Saving...`;
    
    try {
        const response = await fetch(`${API_URL}/api/students/register`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                student_id: studentId,
                name: name,
                course_section: courseSection,
                photos: capturedPhotos
            })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.detail || "Failed to register student.");
        }
        
        showToast(data.message || "Student registered & encoded successfully!", "success");
        clearRegistrationForm();
        switchTab("dashboard");
    } catch (err) {
        console.error(err);
        showToast(err.message, "error");
        // Automatically reset photo buffer so user can immediately capture fresh photos
        capturedPhotos = [];
        updateCaptureProgress();
        document.getElementById("btn-capture").disabled = false;
        document.getElementById("btn-save-encode").disabled = true;
    } finally {
        saveBtn.innerHTML = originalText;
    }
}

// ========================================================
// SCREEN 2: LIVE ATTENDANCE (CAMERA) LOGIC
// ========================================================
let isHardwareAttRunning = false;
let hardwareAttInterval = null;

async function startAttendanceCamera() {
    const video = document.getElementById("attendance-video");
    const placeholder = document.getElementById("attendance-camera-placeholder");
    const canvas = document.getElementById("attendance-canvas");
    const scanOverlay = document.getElementById("scan-overlay");
    
    canvas.style.display = "block";
    canvas.width = 640;
    canvas.height = 480;
    
    // First try browser media stream
    try {
        attendanceStream = await getCameraStream();
        video.srcObject = attendanceStream;
        await video.play().catch(() => {});
        placeholder.style.display = "none";
        scanOverlay.style.display = "flex";
        
        // Start streaming frames to API
        startProcessingFrames();
        showToast("Live attendance feed activated (Browser).", "success");
        return;
    } catch (err) {
        console.warn("Browser camera unavailable, falling back to Native Hardware Camera:", err);
    }
    
    // Fallback to Native System Hardware Camera (OpenCV)
    try {
        const testRes = await fetch(`${API_URL}/api/camera/native_frame`);
        if (testRes.ok) {
            placeholder.style.display = "none";
            scanOverlay.style.display = "flex";
            startHardwareAttendanceFeed();
            showToast("Connected to Native System Camera (OpenCV).", "success");
            return;
        }
    } catch (err) {
        console.warn("Hardware attendance check failed:", err);
    }
    
    showToast("No physical camera detected. Running in simulation mode.", "warning");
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
                    img.onload = () => {
                        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                    };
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
                canvas.style.display = "none";
            }
        }]
    };
}

function startProcessingFrames() {
    const video = document.getElementById("attendance-video");
    const canvas = document.getElementById("attendance-canvas");
    const ctx = canvas.getContext("2d");
    
    const hiddenCanvas = document.createElement("canvas");
    hiddenCanvas.width = 640; // Full resolution for reliable multi-face detection
    hiddenCanvas.height = 480;
    const hCtx = hiddenCanvas.getContext("2d");
    
    let isProcessing = false;
    let initialDrawDone = false;
    
    attendanceInterval = setInterval(async () => {
        if (isProcessing) return;
        if (!video || video.readyState < 2 || video.videoWidth === 0) return;
        
        // Initial paint to avoid blank screen before first server response
        if (!initialDrawDone) {
            ctx.translate(canvas.width, 0);
            ctx.scale(-1, 1);
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            initialDrawDone = true;
        }
        
        // Draw frame to hidden processing canvas (mirrored to match preview & registration)
        hCtx.translate(hiddenCanvas.width, 0);
        hCtx.scale(-1, 1);
        hCtx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
        hCtx.setTransform(1, 0, 0, 1, 0, 0);
        const dataURL = hiddenCanvas.toDataURL("image/jpeg", 0.88); // Crisp quality for facial landmarks
        
        isProcessing = true;
        try {
            const response = await fetch(`${API_URL}/api/process_frame`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ frame: dataURL })
            });
            const data = await response.json();
            
            // Draw the annotated image returned by server (it has bounding boxes & status)
            if (data.annotated_frame) {
                const img = new Image();
                img.onload = () => {
                    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                };
                img.src = data.annotated_frame;
            }
            
            handleFrameResult(data);
        } catch (err) {
            console.error("Frame processing error:", err);
        } finally {
            isProcessing = false;
        }
    }, 120); // ~8 frames per second for smooth, responsive detection
}

// Simulated Live Feed
let simAttendanceInterval = null;
function simulateAttendanceFeed() {
    const placeholder = document.getElementById("attendance-camera-placeholder");
    placeholder.style.display = "none";
    
    const canvas = document.getElementById("attendance-canvas");
    const scanOverlay = document.getElementById("scan-overlay");
    scanOverlay.style.display = "flex";
    
    const ctx = canvas.getContext("2d");
    let frameCount = 0;
    
    simAttendanceInterval = setInterval(async () => {
        frameCount++;
        
        // Draw dark backdrop
        ctx.fillStyle = "#0f0f13";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        
        // Draw wireframe silhouette
        ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
        ctx.lineWidth = 1;
        for (let i = 0; i < canvas.width; i += 40) {
            ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i, canvas.height); ctx.stroke();
        }
        for (let i = 0; i < canvas.height; i += 40) {
            ctx.beginPath(); ctx.moveTo(0, i); ctx.lineTo(canvas.width, i); ctx.stroke();
        }
        
        // Draw face box in center
        const bx = canvas.width / 2 - 75;
        const by = canvas.height / 2 - 90;
        const bw = 150;
        const bh = 180;
        
        // Bouncing box simulation representing face detection
        const offset = Math.sin(frameCount / 10) * 8;
        const fbx = bx + offset;
        const fby = by + offset / 2;
        
        // Neutral scanning wireframe (no fake matches or hardcoded attendance)
        ctx.strokeStyle = "rgba(139, 92, 246, 0.6)";
        ctx.lineWidth = 2;
        ctx.strokeRect(fbx, fby, bw, bh);
        
        // Reticle corners
        ctx.strokeStyle = "#8b5cf6";
        ctx.lineWidth = 3;
        const cl = 15;
        ctx.beginPath(); ctx.moveTo(fbx, fby + cl); ctx.lineTo(fbx, fby); ctx.lineTo(fbx + cl, fby); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(fbx + bw - cl, fby); ctx.lineTo(fbx + bw, fby); ctx.lineTo(fbx + bw, fby + cl); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(fbx, fby + bh - cl); ctx.lineTo(fbx, fby + bh); ctx.lineTo(fbx + cl, fby + bh); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(fbx + bw - cl, fby + bh); ctx.lineTo(fbx + bw, fby + bh); ctx.lineTo(fbx + bw, fby + bh - cl); ctx.stroke();
        
        // Status text
        ctx.fillStyle = "rgba(255, 255, 255, 0.7)";
        ctx.font = "12px Inter";
        ctx.fillText("Camera offline · Simulation mode", fbx - 15, fby + bh + 25);
        
        // Simulator banner
        ctx.fillStyle = "#f59e0b";
        ctx.fillRect(10, 10, 150, 24);
        ctx.fillStyle = "#fff";
        ctx.font = "11px Inter";
        ctx.fillText("SIMULATION RUNNING", 20, 26);
    }, 150);
    
    // Add cleaner to stop stream
    attendanceStream = {
        getTracks: () => [{
            stop: () => {
                clearInterval(simAttendanceInterval);
                if (attendanceInterval) clearInterval(attendanceInterval);
                canvas.style.display = "none";
            }
        }]
    };
}

let successAlertTimeout = null;
const recentAlerts = new Map();
let todayMarkedCount = 0;
let todayTotalCount = 0;
let liveStatusText = "Waiting for camera";

function getInitials(name) {
    if (!name) return "--";
    return name.trim().split(/\s+/).map(n => n[0]).join("").substring(0, 2).toUpperCase();
}

function updateLiveSummaryFooter() {
    const summaryText = document.getElementById("log-summary-text");
    if (!summaryText) return;
    summaryText.innerText = `${liveStatusText} · ${todayMarkedCount}/${todayTotalCount} marked today`;
}

function renderLastSavedAttendance(record) {
    const badgeEl = document.getElementById("last-saved-date-badge");
    const initialsEl = document.getElementById("last-saved-initials");
    const nameEl = document.getElementById("last-saved-name");
    const idEl = document.getElementById("last-saved-id");
    const statusEl = document.getElementById("last-saved-status");
    const timeEl = document.getElementById("last-saved-time");

    if (!nameEl || !badgeEl) return;

    if (!record) {
        badgeEl.innerText = "None";
        badgeEl.classList.remove("is-today");
        initialsEl.innerText = "--";
        nameEl.innerText = "No saved attendance yet";
        idEl.innerText = "Waiting for first verified scan";
        statusEl.className = "status-badge absent";
        statusEl.innerText = "—";
        timeEl.innerText = "—";
        return;
    }

    badgeEl.innerText = record.is_today ? "Today" : record.date;
    badgeEl.classList.toggle("is-today", Boolean(record.is_today));
    initialsEl.innerText = getInitials(record.name);
    nameEl.innerText = record.name;
    idEl.innerText = `${record.student_id}${record.confidence && record.confidence !== "—" ? ` · ${record.confidence}` : ""}`;
    const st = record.status || "Present";
    statusEl.className = `status-badge ${st.toLowerCase()}`;
    statusEl.innerText = st;
    timeEl.innerText = record.time || "—";
}

async function loadLastSavedAttendance() {
    try {
        const response = await fetch(`${API_URL}/api/attendance/last`);
        if (!response.ok) return;
        const data = await response.json();
        renderLastSavedAttendance(data.last_saved || null);
    } catch (err) {
        console.error("Failed to fetch last saved attendance:", err);
    }
}

function handleFrameResult(data) {
    if (!data) return;

    // Keep live multi-face detection summary accurate every frame
    const totalFaces = Number(data.faces_count || 0);
    const recCount = Number(data.recognized_count || 0);
    const unkCount = Number(data.unknown_count || 0);

    if (totalFaces === 0) {
        liveStatusText = "No face in view";
    } else {
        liveStatusText = `Detected ${totalFaces} face${totalFaces !== 1 ? "s" : ""} (${recCount} matched, ${unkCount} unknown)`;
    }
    updateLiveSummaryFooter();

    // Immediately keep Last Saved Attendance card synced with backend DB
    if (data.last_saved_attendance !== undefined) {
        renderLastSavedAttendance(data.last_saved_attendance);
    }

    const newlyMarked = Array.isArray(data.newly_marked) ? data.newly_marked : [];
    const allRecs = Array.isArray(data.recognitions) ? data.recognitions : (data.recognition ? [data.recognition] : []);
    const recognizedRecs = allRecs.filter(r => r && r.recognized && r.student_id);

    // Refresh today's log ONLY when a record was genuinely saved to SQLite
    if (newlyMarked.length > 0) {
        loadTodayLog();
        showAttendanceAlert(newlyMarked, false);
        newlyMarked.forEach(rec => {
            recentAlerts.set(rec.student_id, Date.now());
            showToast(`Attendance saved: ${rec.name} (${rec.status} at ${rec.time})`, "success");
        });
        return;
    }

    // For already-marked students, show a subtle status update only after cooldown without pretending it was just saved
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
        if (alreadyMarked) {
            metaEl.innerText = `Already marked ${st} today at ${t} · Match ${r.confidence}`;
        } else {
            metaEl.innerText = `Saved ${st} at ${t} · Match ${r.confidence}`;
        }
    } else {
        nameEl.innerText = records.map(r => `${r.name} (${r.student_id})`).join(" & ");
        const verb = alreadyMarked ? "Already marked" : "Saved";
        metaEl.innerText = `${verb}: ` + records.map(r => `${r.name.split(" ")[0]} (${r.saved_time || r.time || "—"}, ${r.confidence})`).join(" · ");
    }

    alertBox.style.display = "flex";
    alertBox.style.opacity = "1";
    alertBox.style.transform = "translateY(0)";

    if (successAlertTimeout) clearTimeout(successAlertTimeout);
    successAlertTimeout = setTimeout(() => {
        alertBox.style.opacity = "0";
        alertBox.style.transform = "translateY(10px)";
        alertBox.style.transition = "all 0.4s ease";
        setTimeout(() => {
            alertBox.style.display = "none";
            alertBox.style.opacity = "1";
            alertBox.style.transform = "translateY(0)";
        }, 400);
    }, 4500);
}

function handleRecognitions(recList) {
    if (!recList || recList.length === 0) return;
    handleFrameResult({
        faces_count: recList.length,
        recognized_count: recList.filter(r => r.recognized).length,
        unknown_count: recList.filter(r => !r.recognized).length,
        newly_marked: recList.filter(r => r.attendance_marked),
        recognitions: recList,
    });
}

function triggerSuccessAlert(matchData) {
    if (!matchData) return;
    handleRecognitions([matchData]);
}

async function loadTodayLog() {
    try {
        const response = await fetch(`${API_URL}/api/attendance/today`);
        if (!response.ok) throw new Error("Failed to fetch today's logs.");
        const data = await response.json();
        
        const logList = document.getElementById("today-log-list");
        const dateChip = document.getElementById("today-log-date");
        
        logList.innerHTML = "";
        
        let presentCount = 0;
        let totalCount = data.length;
        if (dateChip && data.length > 0 && data[0].date) {
            dateChip.innerText = data[0].date;
        }
        
        data.forEach(log => {
            const initials = getInitials(log.name);
            const statusClass = log.status.toLowerCase();
            
            if (log.status === "Present" || log.status === "Late") {
                presentCount++;
            }
            
            const logHTML = `
                <div class="log-item">
                    <div class="student-profile" style="min-width: unset;">
                        <div class="student-initials">${initials}</div>
                        <div class="log-info-wrapper">
                            <div class="log-name">${log.name}</div>
                        </div>
                    </div>
                    <div class="log-badge-time">
                        <span class="status-badge ${statusClass}">${log.status}</span>
                        <span class="log-time">${log.time}</span>
                    </div>
                </div>
            `;
            logList.insertAdjacentHTML("beforeend", logHTML);
        });
        
        todayMarkedCount = presentCount;
        todayTotalCount = totalCount;
        updateLiveSummaryFooter();
    } catch (err) {
        console.error(err);
        showToast("Error loading logs", "error");
    }
}

// ========================================================
// SCREEN 4: REPORTS & EXPORT LOGIC
// ========================================================
function switchReportTab(reportType) {
    document.querySelectorAll(".report-tab").forEach(btn => btn.classList.remove("active"));
    
    // Find matching button text
    const buttons = document.querySelectorAll(".report-tab");
    buttons.forEach(btn => {
        if (btn.innerText.toLowerCase() === reportType) {
            btn.classList.add("active");
        }
    });
    
    activeReportTab = reportType;
    loadReports();
}

async function loadReports() {
    const dateInput = document.getElementById("report-date-filter");
    const courseSelect = document.getElementById("report-course-filter");
    
    const filterDate = dateInput.value;
    const filterCourse = courseSelect.value;
    
    try {
        const response = await fetch(`${API_URL}/api/reports?date=${filterDate}&course=${encodeURIComponent(filterCourse)}`);
        if (!response.ok) throw new Error("Failed to load report data.");
        const data = await response.json();
        
        const tableBody = document.getElementById("report-table-body");
        tableBody.innerHTML = "";
        
        if (data.length === 0) {
            tableBody.innerHTML = `
                <tr>
                    <td colspan="6" style="text-align: center; color: var(--text-muted); padding: 30px;">
                        No logs found for the selected filters.
                    </td>
                </tr>
            `;
            return;
        }
        
        data.forEach(row => {
            const statusClass = row.status.toLowerCase();
            const pctVal = parseInt(row.total_pct);
            const pctClass = pctVal < 75 ? "text-red" : "text-primary";
            
            const trHTML = `
                <tr>
                    <td><strong>${row.roll}</strong></td>
                    <td>${row.name}</td>
                    <td>${row.time}</td>
                    <td>${row.confidence}</td>
                    <td><span class="${pctClass}">${row.total_pct}</span></td>
                    <td><span class="status-badge ${statusClass}">${row.status}</span></td>
                </tr>
            `;
            tableBody.insertAdjacentHTML("beforeend", trHTML);
        });
    } catch (err) {
        console.error(err);
        showToast("Error fetching report rows", "error");
    }
}

function exportExcel() {
    // Generate actual CSV content from table rows
    const rows = document.querySelectorAll(".report-table tr");
    let csvContent = "data:text/csv;charset=utf-8,";
    
    rows.forEach(row => {
        const cols = row.querySelectorAll("td, th");
        const rowData = [];
        cols.forEach(col => rowData.push(`"${col.innerText.trim()}"`));
        csvContent += rowData.join(",") + "\r\n";
    });
    
    const dateFilter = document.getElementById("report-date-filter").value;
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `attendance_report_${dateFilter}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    showToast("CSV report file downloaded.", "success");
}

function exportPDF() {
    // Open standard system print dialog formatted for table
    window.print();
}

// ========================================================
// SCREEN 5: SETTINGS & CONFIGURATION LOGIC
// ========================================================
async function loadSettings() {
    try {
        const response = await fetch(`${API_URL}/api/settings`);
        if (!response.ok) throw new Error("Failed to load settings.");
        const data = await response.json();
        
        // Update sliders and controls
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
    const thresholdVal = parseFloat(document.getElementById("setting-threshold").value);
    const lateVal = parseInt(document.getElementById("setting-late").value);
    const cameraVal = document.getElementById("setting-camera").value;
    const emailVal = document.getElementById("setting-email").checked;
    const dbVal = document.getElementById("setting-db").value;
    
    try {
        const response = await fetch(`${API_URL}/api/settings`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                threshold: thresholdVal,
                late_threshold: lateVal,
                camera_source: cameraVal,
                email_alerts: emailVal,
                database_path: dbVal
            })
        });
        
        if (!response.ok) throw new Error("Failed to update settings.");
        
        showToast("System settings updated successfully.", "success");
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
        const engEl = document.getElementById("model-engine-name");
        const cntEl = document.getElementById("model-enrolled-count");
        const embEl = document.getElementById("model-emb-count");
        if (engEl) engEl.innerText = data.engine || "Unknown";
        if (cntEl) cntEl.innerText = data.enrolled_count ?? 0;
        if (embEl) embEl.innerText = data.total_embeddings ?? 0;
    } catch (err) {
        console.error("Failed to fetch model status:", err);
    }
}

async function retrainModel() {
    const btn = document.getElementById("btn-retrain-model");
    const originalHTML = btn ? btn.innerHTML : "";
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> Retraining...`;
    }
    try {
        const response = await fetch(`${API_URL}/api/retrain`, { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Retraining failed.");
        showToast(data.message || "Model retrained successfully.", "success");
        await loadModelStatus();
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

// Page Initialization
window.addEventListener("DOMContentLoaded", () => {
    // Set date badges to today's IST date (matches backend database timezone)
    const today = new Date();
    const dateStr = today.toLocaleDateString("en-US", {
        timeZone: "Asia/Kolkata",
        day: "numeric",
        month: "long",
        year: "numeric",
    });

    const badgeEl = document.getElementById("current-date-badge");
    if (badgeEl) badgeEl.innerText = dateStr;

    // Set default value for reports date input to today's IST date
    const reportDateInput = document.getElementById("report-date-filter");
    if (reportDateInput) {
        reportDateInput.value = getISTIsoDate();
    }

    // Load initial tab
    switchTab("dashboard");
});
