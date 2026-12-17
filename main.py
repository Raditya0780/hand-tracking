import cv2
import mediapipe as mp
import numpy as np
import random
import math

# 1. Inisialisasi MediaPipe Hands
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=6,
    min_detection_confidence=0.75,
    min_tracking_confidence=0.75
)

# Buka kamera dengan ukuran jendela sedang (640x480)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

W, H = 640, 480
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

# --- PERSIAPAN PARTIKEL EFEK ---

# 1. Hujan Deras + Petir
raindrops = [
    [random.randint(0, W + 80), random.randint(0, H), random.randint(18, 30), random.randint(1, 2), random.randint(16, 28)]
    for _ in range(250)
]
splashes = []
lightning_timer = 0
lightning_bolt = []

# 2. Partikel Love (Memancar dari posisi tangan)
love_colors = [
    (147, 20, 255),   # Deep Pink
    (180, 105, 255),  # Hot Pink
    (100, 60, 255),   # Merah Muda Cerah
    (255, 80, 220),   # Magenta
    (210, 180, 255)   # Pastel Pink
]
floating_hearts = []

# 3. Disco / Metal Party
disco_colors = [
    (255, 0, 255),   # Magenta
    (0, 255, 255),   # Kuning Neon
    (255, 255, 0),   # Cyan
    (0, 60, 255),    # Oranye Neon
    (0, 255, 80),    # Hijau Laser
    (255, 40, 120)   # Biru Elektrik
]
confetti = [
    [random.randint(0, W), random.randint(0, H), random.randint(4, 8), random.choice(disco_colors)]
    for _ in range(70)
]

frame_count = 0

def generate_lightning_bolt(w, h):
    points = []
    curr_x = random.randint(int(w * 0.2), int(w * 0.8))
    curr_y = 0
    points.append((curr_x, curr_y))
    while curr_y < h * 0.75:
        curr_x += random.randint(-35, 35)
        curr_y += random.randint(25, 50)
        points.append((curr_x, curr_y))
    return points

def draw_glowing_heart(img, x, y, size, color):
    x, y, size = int(x), int(y), max(4, int(size))
    glow = (min(255, color[0] + 50), min(255, color[1] + 50), min(255, color[2] + 50))
    cv2.circle(img, (x - size // 2, y), size // 2 + 2, glow, -1)
    cv2.circle(img, (x + size // 2, y), size // 2 + 2, glow, -1)

    cv2.circle(img, (x - size // 2, y), size // 2, color, -1)
    cv2.circle(img, (x + size // 2, y), size // 2, color, -1)
    pts = np.array([
        [x - size, y + size // 5],
        [x + size, y + size // 5],
        [x, y + int(size * 1.4)]
    ], np.int32)
    cv2.fillPoly(img, [pts], color)
    cv2.circle(img, (x - size // 2, y - size // 5), max(1, size // 5), (255, 255, 255), -1)

def dist(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)

def classify_single_hand(lm):
    wrist = lm[0]
    thumb_mcp, thumb_ip, thumb_tip = lm[2], lm[3], lm[4]
    index_mcp, index_pip, index_dip, index_tip = lm[5], lm[6], lm[7], lm[8]
    middle_mcp, middle_pip, middle_tip = lm[9], lm[10], lm[12]
    ring_mcp, ring_pip, ring_tip = lm[13], lm[14], lm[16]
    pinky_mcp, pinky_pip, pinky_tip = lm[17], lm[18], lm[20]

    hand_size = dist(wrist, middle_mcp)
    if hand_size < 0.05:
        return None, None

    is_upright = (wrist.y - middle_mcp.y) > (hand_size * 0.45)

    # Status jari terangkat lurus
    index_extended = (index_pip.y - index_tip.y) > (hand_size * 0.22) and (index_mcp.y - index_pip.y) > 0
    middle_extended = (middle_pip.y - middle_tip.y) > (hand_size * 0.22)
    ring_extended = (ring_pip.y - ring_tip.y) > (hand_size * 0.22)
    pinky_extended = (pinky_pip.y - pinky_tip.y) > (hand_size * 0.20) and (pinky_mcp.y - pinky_pip.y) > 0

    # Status jari tertekuk (ujung jari berada di bawah sendi PIP)
    middle_folded = middle_tip.y > middle_pip.y
    ring_folded = ring_tip.y > ring_pip.y
    pinky_folded = pinky_tip.y > pinky_pip.y

    # 1. CEK METAL (Telunjuk & Kelingking naik, Tengah & Manis tertekuk)
    if is_upright and index_extended and pinky_extended and middle_folded and ring_folded:
        return "METAL", (int(middle_pip.x * W), int(middle_pip.y * H))

    # 2. CEK JEMPOL KE BAWAH / SAD (Jempol vertikal ke bawah, 4 jari mengepal)
    thumb_vertical_down = (thumb_tip.y - thumb_mcp.y) > (hand_size * 0.55)
    thumb_is_lowest = (
        thumb_tip.y > wrist.y + (hand_size * 0.2) and
        thumb_tip.y > index_tip.y and
        thumb_tip.y > middle_tip.y and
        thumb_tip.y > ring_tip.y and
        thumb_tip.y > pinky_tip.y
    )
    fist_closed = (
        dist(index_tip, index_mcp) < hand_size * 0.65 and
        dist(middle_tip, middle_mcp) < hand_size * 0.65 and
        dist(ring_tip, ring_mcp) < hand_size * 0.65 and
        dist(pinky_tip, pinky_mcp) < hand_size * 0.65
    )
    if thumb_vertical_down and thumb_is_lowest and fist_closed:
        return "SAD", (int(thumb_tip.x * W), int(thumb_tip.y * H))

    # 3. CEK LOVE / FINGER HEART
    pinch_dist = min(dist(thumb_tip, index_tip), dist(thumb_tip, index_dip))
    thumb_and_index_raised = (thumb_tip.y < middle_mcp.y) and (index_tip.y < middle_mcp.y)
    three_fingers_closed = (
        middle_folded and ring_folded and pinky_folded and
        not middle_extended and not ring_extended and not pinky_extended
    )

    if is_upright and three_fingers_closed and thumb_and_index_raised and pinch_dist < (hand_size * 0.42):
        return "LOVE", (int(thumb_tip.x * W), int(thumb_tip.y * H))

    return None, None

def detect_two_hand_heart(all_landmarks):
    n = len(all_landmarks)
    if n < 2:
        return False, None
    for i in range(n):
        for j in range(i + 1, n):
            lm1 = all_landmarks[i].landmark
            lm2 = all_landmarks[j].landmark
            hand_size = (dist(lm1[0], lm1[9]) + dist(lm2[0], lm2[9])) / 2
            if hand_size < 0.05:
                continue

            # Ujung telunjuk kedua tangan bertemu di atas, ujung jempol bertemu di bawah
            index_dist = dist(lm1[8], lm2[8])
            thumb_dist = dist(lm1[4], lm2[4])
            vertical_gap = lm1[4].y - lm1[8].y

            if (
                index_dist < hand_size * 0.35 and
                thumb_dist < hand_size * 0.35 and
                vertical_gap > hand_size * 0.35
            ):
                cx = int(((lm1[8].x + lm2[8].x + lm1[4].x + lm2[4].x) / 4) * W)
                cy = int(((lm1[8].y + lm2[8].y + lm1[4].y + lm2[4].y) / 4) * H)
                return True, (cx, cy)
    return False, None

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.resize(frame, (W, H))
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    active_effects = set()
    love_points = []

    if results.multi_hand_landmarks:
        # Cek gestur love 2 tangan
        is_big_heart, center_pt = detect_two_hand_heart(results.multi_hand_landmarks)
        if is_big_heart:
            active_effects.add("LOVE")
            love_points.append(center_pt)

        # Cek masing-masing tangan
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(220, 220, 220), thickness=1, circle_radius=2),
                mp_draw.DrawingSpec(color=(180, 180, 180), thickness=1)
            )
            gesture, pt = classify_single_hand(hand_landmarks.landmark)
            if gesture:
                active_effects.add(gesture)
                if gesture == "LOVE" and pt:
                    love_points.append(pt)

    # =========================================================================
    # EFEK 1: HUJAN DERAS + PETIR MENYAMBAR DRAMATIS (SAD)
    # =========================================================================
    if "SAD" in active_effects:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sad_frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        sad_frame[:, :, 0] = np.clip(sad_frame[:, :, 0] * 1.15, 0, 255)
        sad_frame[:, :, 1] = np.clip(sad_frame[:, :, 1] * 0.85, 0, 255)
        sad_frame[:, :, 2] = np.clip(sad_frame[:, :, 2] * 0.65, 0, 255)
        frame = cv2.addWeighted(sad_frame, 0.88, frame, 0.12, -15)

        cloud_overlay = frame.copy()
        cv2.rectangle(cloud_overlay, (0, 0), (W, int(H * 0.22)), (25, 20, 15), -1)
        frame = cv2.addWeighted(cloud_overlay, 0.55, frame, 0.45, 0)

        if lightning_timer <= 0 and random.random() < 0.045:
            lightning_timer = 5
            lightning_bolt = generate_lightning_bolt(W, H)

        if lightning_timer > 0:
            flash_alpha = 0.55 if lightning_timer in [5, 3] else 0.2
            flash = np.full_like(frame, (255, 245, 230))
            frame = cv2.addWeighted(flash, flash_alpha, frame, 1.0 - flash_alpha, 0)

            if len(lightning_bolt) > 1:
                pts = np.array(lightning_bolt, np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [pts], False, (255, 220, 180), 6)
                cv2.polylines(frame, [pts], False, (255, 255, 255), 2)
            lightning_timer -= 1

        for drop in raindrops:
            x, y, speed, thick, length = drop
            end_x = x - int(length * 0.3)
            end_y = y + length
            cv2.line(frame, (x, y), (end_x, end_y), (230, 200, 180), thick)

            drop[0] -= int(speed * 0.3)
            drop[1] += speed

            if drop[1] > H:
                if random.random() < 0.3:
                    splashes.append([x, H - random.randint(4, 15), 5])
                drop[1] = random.randint(-30, 0)
                drop[0] = random.randint(0, W + 80)

        for sp in splashes[:]:
            sx, sy, life = sp
            cv2.ellipse(frame, (sx, sy), (9 - life, 2), 0, 0, 360, (240, 220, 210), 1)
            sp[2] -= 1
            if sp[2] <= 0:
                splashes.remove(sp)

    # =========================================================================
    # EFEK 2: LOVE HEBOH & INTERAKTIF MEMANCAR DARI TANGAN (LOVE)
    # =========================================================================
    if "LOVE" in active_effects:
        pink_glow = np.full_like(frame, (150, 60, 255))
        frame = cv2.addWeighted(pink_glow, 0.22, frame, 0.78, 0)

        for (lx, ly) in love_points:
            pulse_radius = 25 + int(math.sin(frame_count * 0.35) * 8)
            cv2.circle(frame, (lx, ly), pulse_radius, (180, 105, 255), 2)

            for _ in range(3):
                floating_hearts.append({
                    "x": lx + random.randint(-15, 15),
                    "y": ly + random.randint(-10, 10),
                    "vx": random.uniform(-3.0, 3.0),
                    "vy": random.uniform(-6.5, -2.5),
                    "size": random.randint(8, 22),
                    "life": random.randint(35, 65),
                    "color": random.choice(love_colors)
                })

    for h_obj in floating_hearts[:]:
        h_obj["x"] += h_obj["vx"] + math.sin(frame_count * 0.15) * 1.2
        h_obj["y"] += h_obj["vy"]
        h_obj["life"] -= 1
        draw_glowing_heart(frame, h_obj["x"], h_obj["y"], h_obj["size"], h_obj["color"])
        if h_obj["life"] <= 0 or h_obj["y"] < -20:
            floating_hearts.remove(h_obj)

    # =========================================================================
    # EFEK 3: METAL / RAVE CLUB PARTY SUPER HEBOH (METAL)
    # =========================================================================
    if "METAL" in active_effects:
        frame = cv2.convertScaleAbs(frame, alpha=0.55, beta=0)
        party_layer = np.zeros_like(frame)

        spot_x_positions = [int(W * p) for p in [0.1, 0.3, 0.5, 0.7, 0.9]]
        for idx, ox in enumerate(spot_x_positions):
            angle = math.sin(frame_count * 0.16 + idx * 1.3) * 0.75
            tx = int(ox + math.tan(angle) * H)
            bw = int(W * 0.14)
            pts = np.array([[ox - 10, 0], [ox + 10, 0], [tx + bw, H], [tx - bw, H]], np.int32)
            col = disco_colors[(frame_count // 4 + idx) % len(disco_colors)]
            cv2.fillPoly(party_layer, [pts], col)

        for l_idx in range(6):
            start_pt = (0, 0) if l_idx % 2 == 0 else (W, 0)
            end_x = int((W / 2) + math.sin(frame_count * 0.25 + l_idx) * (W * 0.65))
            l_col = disco_colors[(frame_count // 3 + l_idx * 2) % len(disco_colors)]
            cv2.line(party_layer, start_pt, (end_x, H), l_col, 2)

        frame = cv2.addWeighted(frame, 1.0, party_layer, 0.52, 0)

        num_bars = 24
        bar_w = W // num_bars
        for b in range(num_bars):
            bar_h = int((math.sin(frame_count * 0.4 + b * 0.7) + 1.2) * random.randint(15, 42))
            b_col = disco_colors[(b + frame_count // 3) % len(disco_colors)]
            cv2.rectangle(frame, (b * bar_w + 2, H - bar_h), ((b + 1) * bar_w - 2, H), b_col, -1)

        for c in confetti:
            cx, cy, csize, ccol = c
            cv2.rectangle(frame, (cx, cy), (cx + csize, cy + csize // 2), ccol, -1)
            c[1] += random.randint(8, 15)
            c[0] += random.randint(-4, 4)
            if c[1] > H:
                c[1] = 0
                c[0] = random.randint(0, W)

        dx, dy = random.randint(-4, 4), random.randint(-4, 4)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frame = cv2.warpAffine(frame, M, (W, H))

    if active_effects:
        label = " + ".join(sorted(active_effects))
        cv2.rectangle(frame, (10, 10), (20 + len(label) * 15, 42), (0, 0, 0), -1)
        cv2.putText(frame, label, (16, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    frame_count += 1
    cv2.imshow("Hand Gesture FX (Tekan Q untuk Keluar)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()