import cv2
from ultralytics import YOLO
import time
import threading
import csv
import datetime
import os
import numpy as np
import queue
import easyocr
import sqlite3
import psutil
from flask import Flask, render_template, Response, jsonify, request, send_file

os.makedirs("snapshots", exist_ok=True)

app = Flask(__name__)

# ─── MODEL & VİDEO ────────────────────────────────────────────────────────────
model = YOLO("yolov8n.pt")
cap   = cv2.VideoCapture("trafik.mp4")
if not cap.isOpened():
    print("Error: Video not opened")

# ─── VİDEO BİLGİLERİ & OPTİMİZASYON ─────────────────────────────────────────
VIDEO_FPS       = cap.get(cv2.CAP_PROP_FPS) or 30.0
ORIGINAL_HEIGHT = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720
ORIGINAL_WIDTH  = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280
FRAME_TIME      = 1.0 / VIDEO_FPS          # Her frame arası süre (saniye)

# Optimize for Performance: Set target size
TARGET_WIDTH    = 640
TARGET_HEIGHT   = int(TARGET_WIDTH * (ORIGINAL_HEIGHT / max(1, ORIGINAL_WIDTH)))

VIDEO_HEIGHT    = TARGET_HEIGHT
VIDEO_WIDTH     = TARGET_WIDTH

# ─── AYARLAR ──────────────────────────────────────────────────────────────────
LINE_Y1         = int(VIDEO_HEIGHT * 0.45)  # Hız başlangıç çizgisi
LINE_Y2         = int(VIDEO_HEIGHT * 0.65)  # Hız bitiş çizgisi
PHYSICAL_DISTANCE = 10.0                    # İki çizgi arası varsayılan mesafe (metre)
SPEED_LIMIT     = 70.0                      # Hız limiti (Alarm için)
DETECT_EVERY    = 1                         # Yolo takip stabilitesi için 1'e sabitlendi (her frame)
CONFIDENCE      = 0.40                      # Detection algılama hassasiyeti
MIN_BOX_AREA    = 200                       # Gürültü engelleme için min. kutu alanı (px^2)

print(f"[INFO] Video: {VIDEO_WIDTH}x{VIDEO_HEIGHT} @ {VIDEO_FPS:.1f} FPS")
print(f"[INFO] Frame süresi: {FRAME_TIME*1000:.1f}ms")
print(f"[INFO] Çizgiler: Y1={LINE_Y1}, Y2={LINE_Y2}")
print(f"[INFO] YOLO her {DETECT_EVERY}. frame'de çalışacak")

# ─── SAYIM DEĞİŞKENLERİ ───────────────────────────────────────────────────────
car_count        = 0
motorcycle_count = 0
bus_count        = 0
truck_count      = 0
entry_count      = 0
exit_count       = 0

# ─── TRACKING DEĞİŞKENLERİ ────────────────────────────────────────────────────
vehicle_positions = {}
vehicle_last_x    = {} # {track_id: cx}
counted_entry     = set()
counted_exit      = set()

vehicle_entry_times    = {} # {track_id: timestamp_sec}
vehicle_speeds         = {} # {track_id: speed_kmh}
vehicle_directions     = {} # {track_id: "Aşağı" veya "Yukarı"}
vehicle_colors_detected= {} # {track_id: "Kırmızı"}
vehicle_stopped_frames = {} # {track_id: frames}
global_stopped_alert   = False
snapshots_taken        = set()

vehicle_plates         = {} # {track_id: "34ABC123"}
recent_events          = [] # [{"time": ..., "id": ..., "type": ..., "speed": ..., "plate": ..., "status": ...}]
MAX_EVENTS             = 30
ocr_queue              = queue.Queue()

# ─── VERİTABANI BAŞLATMA (SQLite) ─────────────────────────────────────────────
DB_FILE = "traffic_data.db"
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            track_id INTEGER,
            event_time TEXT,
            vehicle_type TEXT,
            speed REAL,
            plate TEXT,
            status TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

def log_to_db(t_id, event_time, v_type, speed, plate, status):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute('''
            INSERT INTO events (track_id, event_time, vehicle_type, speed, plate, status) 
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (t_id, event_time, v_type, speed, plate, status))
        conn.commit()
        conn.close()
    except: pass

def update_db_plate(t_id, event_time, plate):
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute('UPDATE events SET plate = ? WHERE track_id = ? AND event_time = ?', (plate, t_id, event_time))
        conn.commit()
        conn.close()
    except: pass

print("[INFO] OCR Modeli Yükleniyor... (Birkaç saniye sürebilir)")
try:
    ocr_reader = easyocr.Reader(['tr', 'en'], gpu=False) # GPU varsa gpu=True yapılabilir
    print("[INFO] OCR Modeli Yüklendi.")
except Exception as e:
    print(f"[ERR] OCR Başlatılamadı: {e}")
    ocr_reader = None

def ocr_worker():
    while True:
        try:
            t_id, roi, event_time = ocr_queue.get()
            if roi is not None and roi.size > 0 and ocr_reader is not None:
                results = ocr_reader.readtext(roi)
                detected = "OKUNAMADI"
                best_conf = 0.0
                for (bbox, text, prob) in results:
                    # En az 3 karakterli plaka var mi?
                    if prob > best_conf and len(text.strip()) >= 3:
                        best_conf = prob
                        detected = text.strip().upper()
                
                if detected != "OKUNAMADI":
                    vehicle_plates[t_id] = detected
                # Listeyi güncelle
                for ev in recent_events:
                    if ev["id"] == t_id and ev["time"] == event_time:
                        ev["plate"] = detected
                        break
                # Veritabanını kalıcı olarak güncelle
                update_db_plate(t_id, event_time, detected)
            ocr_queue.task_done()
        except Exception as e:
            print("OCR Error:", e)

# ─── UI KUMANDA DEĞİŞKENLERİ ──────────────────────────────────────────────────
UI_SHOW_HEATMAP = True
UI_SHOW_BOXES   = True
UI_NIGHT_MODE   = False

# Analytics & Heatmap
global_total_speed = 0.0
global_speed_count = 0
global_max_speed   = 0.0
global_min_speed   = float('inf')
lane_split_x       = VIDEO_WIDTH // 2
left_lane_count    = 0
right_lane_count   = 0

heatmap_grid = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH), dtype=np.float32)

# Log Init
CSV_FILE = "traffic_log.csv"
if not os.path.exists(CSV_FILE):
    with open(CSV_FILE, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Class", "Speed_kmh", "Direction"])

# ─── GRAFİK VERİSİ ────────────────────────────────────────────────────────────
traffic_history  = []
speed_history    = []
prev_total       = 0
last_record_time = time.time()

# ─── THREAD DEĞİŞKENLERİ ─────────────────────────────────────────────────────
output_frame = None
lock         = threading.Lock()

# ─── SON TESPİT SONUÇLARI (cache) ────────────────────────────────────────────
# YOLO çalışmayan frame'lerde son sonuçları çizmek için
last_detections = []   # [(x1,y1,x2,y2, cx,cy, track_id, cls, is_counted), ...]


# ─── YARDIMCI FONKSİYONLAR ───────────────────────────────────────────────────
VEHICLE_LABELS = {2: "Araba", 3: "Motosiklet", 5: "Otobüs", 7: "Kamyon"}
VEHICLE_COLORS = {
    2: (255, 0, 0),     # Car -> Blue (BGR)
    3: (0, 255, 0),     # Motorcycle -> Green
    5: (0, 255, 255),   # Bus -> Yellow
    7: (0, 0, 255),     # Truck -> Red
}


def increment_class(cls):
    global car_count, motorcycle_count, bus_count, truck_count
    if   cls == 2: car_count        += 1
    elif cls == 3: motorcycle_count += 1
    elif cls == 5: bus_count        += 1
    elif cls == 7: truck_count      += 1

def get_color_name(h, s, v):
    if s < 40 and v > 180: return "Beyaz"
    if v < 50: return "Siyah"
    if s < 40 and 50 <= v <= 180: return "Gri"
    if (0 <= h <= 10) or (160 <= h <= 180): return "Kırmızı"
    if 10 < h <= 25: return "Turuncu"
    if 25 < h <= 35: return "Sarı"
    if 35 < h <= 85: return "Yeşil"
    if 85 < h <= 130: return "Mavi"
    if 130 < h <= 160: return "Mor"
    return ""

def log_data(cls_name, speed, direction, color=""):
    """Araç verilerini CSV dosyasına kaydeder."""
    with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        v_type = f"{color} {cls_name}".strip()
        writer.writerow([timestamp, v_type, round(speed, 1), direction])

def draw_overlay(frame, detections):
    """Tespit sonuçlarını (cache veya yeni) frame üzerine çizer."""
    h, w = frame.shape[:2]

    # ── Gece Görüşü Modu (Night Vision) ───────────────────────────────────
    if UI_NIGHT_MODE:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame[...] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Termal mavi ton efekti
        tint = np.full_like(frame, (50, 20, 10), dtype=np.uint8) # BGR
        frame = cv2.addWeighted(frame, 0.75, tint, 0.25, 0)

    # ── Isı Haritası (Heatmap) ────────────────────────────────────────────
    if UI_SHOW_HEATMAP and np.max(heatmap_grid) > 0:
        norm_heatmap = cv2.normalize(heatmap_grid, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        color_map = cv2.applyColorMap(norm_heatmap, cv2.COLORMAP_HOT)
        mask = norm_heatmap > 0
        frame[mask] = cv2.addWeighted(color_map, 0.4, frame, 0.6, 0)[mask]

    # ── Sayım ve Hız Çizgileri ────────────────────────────────────────────
    cv2.line(frame, (0, LINE_Y1), (w, LINE_Y1), (255, 120, 0), 2)
    cv2.putText(frame, "Giris (Y1)", (w - 100, LINE_Y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 120, 0), 1)
                
    cv2.line(frame, (0, LINE_Y2), (w, LINE_Y2), (0, 200, 255), 2)
    cv2.putText(frame, "Cikis (Y2)", (w - 100, LINE_Y2 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
                
    # ── Şerit Çizgisi ─────────────────────────────────────────────────────
    cv2.line(frame, (lane_split_x, 0), (lane_split_x, h), (255, 255, 255), 1)

    # ── Araç kutuları ──────────────────────────────────────────────────────
    if UI_SHOW_BOXES:
        for det in detections:
            x1, y1, x2, y2, cx, cy, track_id, cls, is_counted = det
            
            base_tag = VEHICLE_LABELS.get(cls, "Obj")
            car_color = vehicle_colors_detected.get(track_id, "")
            tag = f"{car_color} {base_tag}".strip()
            
            plate = vehicle_plates.get(track_id)
            if plate and plate != "OKUNAMADI":
                tag += f" [{plate}]"
            
            speed = vehicle_speeds.get(track_id)
            if speed is not None:
                tag += f" | {speed:.1f}km/h"
                if speed > SPEED_LIMIT:
                    tag += " [ALARM!]"
                    
            color = VEHICLE_COLORS.get(cls, (0, 220, 120))
            box_color = (0, 0, 255) if (speed and speed > SPEED_LIMIT) else ((0, 255, 0) if is_counted else color)
            
            # Duran Araç Uyarısı
            if vehicle_stopped_frames.get(track_id, 0) > 90:
                box_color = (255, 0, 255) # Mor
                tag = f"KAZA! - {tag}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(frame, (cx, cy), 4, box_color, -1)

            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            text_y = max(y1 - 4, th)
            cv2.rectangle(frame, (x1, text_y - th - 3), (x1 + tw + 4, text_y + 2), box_color, -1)
            cv2.putText(frame, tag, (x1 + 2, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0) if (speed and speed > SPEED_LIMIT) else (0, 0, 0), 1)

    return frame


# ─── ANA TESPİT DÖNGÜSÜ ──────────────────────────────────────────────────────
def process():
    global output_frame, last_record_time, prev_total
    global entry_count, exit_count
    global car_count, motorcycle_count, bus_count, truck_count
    global last_detections
    global global_total_speed, global_speed_count, global_max_speed, global_min_speed
    global left_lane_count, right_lane_count, global_stopped_alert
    global current_fps_display

    frame_idx = 0
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps_display = 0

    while True:
        loop_start = time.time()

        ret, frame = cap.read()
        print(ret)
        
        if not ret or frame is None:
            # ── Video döngüsü: Sıfırla ──────────────────────────────────────
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            vehicle_positions.clear()
            vehicle_last_x.clear()
            counted_entry.clear()
            counted_exit.clear()
            vehicle_entry_times.clear()
            vehicle_speeds.clear()
            vehicle_directions.clear()
            vehicle_colors_detected.clear()
            vehicle_stopped_frames.clear()
            snapshots_taken.clear()
            vehicle_plates.clear()
            recent_events.clear()
            global_stopped_alert = False
            heatmap_grid.fill(0)
            car_count = motorcycle_count = bus_count = truck_count = 0
            entry_count = exit_count = left_lane_count = right_lane_count = 0
            prev_total = 0
            traffic_history.clear()
            speed_history.clear()
            last_detections = []
            frame_idx = 0
            print("[INFO] Video döngüsü — sayaçlar sıfırlandı.")
            time.sleep(0.5) # Prevent high CPU usage if loop runs indefinitely
            continue
            
        # ── Frame Boyutlandırma (Performans Optimizasyonu) ──────────────────
        frame = cv2.resize(frame, (TARGET_WIDTH, TARGET_HEIGHT))

        frame_idx += 1
        run_detection = (frame_idx % DETECT_EVERY == 0)

        if run_detection:
            # ── YOLO Tracking (sadece her N. frame'de) ────────────────────
            results = model.track(
                frame,
                persist=True,
                conf=CONFIDENCE,
                classes=[2, 3, 5, 7],
                verbose=False
            )

            new_detections = []

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids   = results[0].boxes.id.cpu().numpy().astype(int)
                clss  = results[0].boxes.cls.cpu().numpy().astype(int)

                for box, track_id, cls in zip(boxes, ids, clss):
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Ignore very small boxes (noise filtering)
                    box_area = (x2 - x1) * (y2 - y1)
                    if box_area < MIN_BOX_AREA:
                        continue
                        
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                    # Renk Bulma (ROI Median)
                    if track_id not in vehicle_colors_detected:
                        ry1, ry2 = max(0, cy - 5), min(VIDEO_HEIGHT, cy + 5)
                        rx1, rx2 = max(0, cx - 5), min(VIDEO_WIDTH, cx + 5)
                        roi = frame[ry1:ry2, rx1:rx2]
                        if roi.size > 0:
                            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                            avg_hsv = np.median(hsv, axis=(0,1))
                            c_name = get_color_name(avg_hsv[0], avg_hsv[1], avg_hsv[2])
                            vehicle_colors_detected[track_id] = c_name

                    # Heatmap'i güncelle
                    if 0 <= cy < VIDEO_HEIGHT and 0 <= cx < VIDEO_WIDTH:
                        heatmap_grid[cy, cx] += 1
                        
                    # ── Hız, Yön ve Çizgi Geçiş Kontrolü ──────────────────────────────
                    previous_y = vehicle_positions.get(track_id)

                    if previous_y is not None:
                        # Duran Araç Testi
                        prev_x = vehicle_last_x.get(track_id, cx)
                        if abs(cy - previous_y) < 2 and abs(cx - prev_x) < 2:
                            vehicle_stopped_frames[track_id] = vehicle_stopped_frames.get(track_id, 0) + 1
                        else:
                            vehicle_stopped_frames[track_id] = 0

                        current_vid_time = frame_idx * FRAME_TIME
                        
                        # AŞAĞI DOĞRU GİDENLER (Y1 -> Y2)
                        if previous_y < LINE_Y1 and cy >= LINE_Y1:
                            vehicle_entry_times[track_id] = current_vid_time
                            vehicle_directions[track_id] = "Aşağı"
                            
                        elif previous_y < LINE_Y2 and cy >= LINE_Y2:
                            if vehicle_directions.get(track_id) == "Aşağı" and track_id in vehicle_entry_times:
                                dt = current_vid_time - vehicle_entry_times[track_id]
                                if dt > 0 and track_id not in counted_exit:
                                    speed = (PHYSICAL_DISTANCE / dt) * 3.6
                                    vehicle_speeds[track_id] = speed
                                    
                                    global_total_speed += speed
                                    global_speed_count += 1
                                    if speed > global_max_speed: global_max_speed = speed
                                    if speed < global_min_speed: global_min_speed = speed
                                    
                                    log_data(VEHICLE_LABELS.get(cls, "Obj"), speed, "Aşağı")
                                    
                                    exit_count += 1
                                    if cx < lane_split_x: left_lane_count += 1
                                    else: right_lane_count += 1
                                    increment_class(cls)
                                    counted_exit.add(track_id)
                                    
                        # YUKARI DOĞRU GİDENLER (Y2 -> Y1)
                        if previous_y > LINE_Y2 and cy <= LINE_Y2:
                            vehicle_entry_times[track_id] = current_vid_time
                            vehicle_directions[track_id] = "Yukarı"
                            
                        elif previous_y > LINE_Y1 and cy <= LINE_Y1:
                            if vehicle_directions.get(track_id) == "Yukarı" and track_id in vehicle_entry_times:
                                dt = current_vid_time - vehicle_entry_times[track_id]
                                if dt > 0 and track_id not in counted_entry:
                                    speed = (PHYSICAL_DISTANCE / dt) * 3.6
                                    vehicle_speeds[track_id] = speed
                                    
                                    global_total_speed += speed
                                    global_speed_count += 1
                                    if speed > global_max_speed: global_max_speed = speed
                                    if speed < global_min_speed: global_min_speed = speed
                                    
                                    log_data(VEHICLE_LABELS.get(cls, "Obj"), speed, "Yukarı")
                                    
                                    entry_count += 1
                                    if cx < lane_split_x: left_lane_count += 1
                                    else: right_lane_count += 1
                                    increment_class(cls)
                                    counted_entry.add(track_id)

                    # Görsellik için herhangi bir sayımda mı sayıldı kontrolü
                    is_counted = (track_id in counted_entry) or (track_id in counted_exit)
                    
                    # Update position after check
                    vehicle_positions[track_id] = cy
                    vehicle_last_x[track_id] = cx
                    new_detections.append((x1, y1, x2, y2, cx, cy,
                                          track_id, cls, is_counted))

            # Alarm Durum Kontrolü (Global) ve SNAPSHOT Çekimi
            any_stopped = False
            for det in new_detections:
                x1, y1, x2, y2, cx, cy, t_id, cls, is_counted = det
                speed = vehicle_speeds.get(t_id, 0)
                is_stopped = vehicle_stopped_frames.get(t_id, 0) > 90
                
                if is_stopped:
                    any_stopped = True
                
                # Her sayılan araç için VEYA kaza durumunda OCR başlat
                if (is_counted or is_stopped) and (t_id not in snapshots_taken):
                    snapshots_taken.add(t_id)
                    ry1, ry2 = max(0, y1 - 15), min(VIDEO_HEIGHT, y2 + 15)
                    rx1, rx2 = max(0, x1 - 15), min(VIDEO_WIDTH, x2 + 15)
                    roi = frame[ry1:ry2, rx1:rx2]
                    
                    if roi.size > 0:
                        reason = "KAZA" if is_stopped else ("HIZ IHLALI" if speed > SPEED_LIMIT else "NORMAL")
                        ts_raw = datetime.datetime.now()
                        ts_str = ts_raw.strftime("%H%M%S")
                        filename = f"snapshots/{reason}_id{t_id}_{ts_str}.jpg"
                        cv2.imwrite(filename, roi)
                        
                        event_time = ts_raw.strftime("%H:%M:%S")
                        c_name = vehicle_colors_detected.get(t_id, "")
                        v_name = VEHICLE_LABELS.get(cls, "Araç")
                        
                        ev = {
                            "time": event_time,
                            "id": int(t_id),
                            "type": f"{c_name} {v_name}".strip(),
                            "speed": round(speed, 1),
                            "plate": "Okunuyor...",
                            "status": reason
                        }
                        recent_events.insert(0, ev)
                        if len(recent_events) > MAX_EVENTS:
                            recent_events.pop()
                            
                        # Veritabanına kaydet
                        log_to_db(t_id, event_time, ev["type"], speed, "Okunuyor...", reason)
                            
                        # ROI'nin alt yarısını kırpmak plakayı bulmayı kolaylaştırabilir ama YOLO zaten crop yapıyor, tümünü atalım:
                        ocr_queue.put((t_id, roi.copy(), event_time))
                        
            global_stopped_alert = any_stopped

            last_detections = new_detections

        # ── Her frame'i çiz (YOLO çalışsın çalışmasın) ────────────────────
        annotated = frame.copy()
        annotated = draw_overlay(annotated, last_detections)

        # ── Anlık Yoğunluk Verisi ─────────────────────────────────────────
        current_time = time.time()
        if current_time - last_record_time >= 1.0:
            total_now = entry_count + exit_count
            vehicles_this_sec = total_now - prev_total
            traffic_history.append(max(vehicles_this_sec, 0))
            if len(traffic_history) > 60:
                traffic_history.pop(0)
                
            current_avg = 0
            if global_speed_count > 0:
                current_avg = global_total_speed / global_speed_count
            speed_history.append(round(current_avg, 1))
            if len(speed_history) > 30:
                speed_history.pop(0)

            prev_total       = total_now
            last_record_time = current_time

        with lock:
            output_frame = annotated

        # ── FPS Hesaplama ──────────────────────────────────────────────────
        fps_frame_count += 1
        fps_elapsed = time.time() - fps_start_time
        if fps_elapsed >= 1.0:
            current_fps_display = fps_frame_count / fps_elapsed
            fps_frame_count = 0
            fps_start_time = time.time()

        # ── FPS ZAMANLAMA: Orijinal video hızını koru ─────────────────────
        elapsed = time.time() - loop_start
        wait = FRAME_TIME - elapsed
        if wait > 0:
            time.sleep(wait)


# ─── MJPEG STREAM ─────────────────────────────────────────────────────────────
def generate():
    """Her zaman en son frame'i gönderir — bekleme yapmaz."""
    prev_frame_bytes = None
    while True:
        with lock:
            if output_frame is None:
                time.sleep(0.01)
                continue
            _, buffer = cv2.imencode('.jpg', output_frame,
                                     [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

        # Stream tarafında da FPS'e uygun gönder
        time.sleep(FRAME_TIME)


# ─── FLASK ROUTE'LARI ─────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template("index.html")


@app.route('/video_feed')
def video_feed():
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/count')
def count():
    return jsonify({
        "total":      entry_count + exit_count,
        "car":        car_count,
        "motorcycle": motorcycle_count,
        "bus":        bus_count,
        "truck":      truck_count,
        "entry":      entry_count,
        "exit":       exit_count,
    })


@app.route('/traffic_data')
def traffic_data():
    return jsonify(traffic_history[-30:])


@app.route('/settings', methods=['POST'])
def ui_settings():
    global UI_SHOW_HEATMAP, UI_SHOW_BOXES, UI_NIGHT_MODE
    req = request.json
    if req is not None:
        if 'heatmap' in req: UI_SHOW_HEATMAP = bool(req['heatmap'])
        if 'boxes' in req:   UI_SHOW_BOXES   = bool(req['boxes'])
        if 'night' in req:   UI_NIGHT_MODE   = bool(req['night'])
    return jsonify({"success": True})


@app.route('/download_report')
def download_report():
    if os.path.exists(CSV_FILE):
        return send_file(CSV_FILE, as_attachment=True, download_name="traffic_report.csv")
    return "Rapor henüz oluşturulmadı", 404


@app.route('/advanced_analytics')
def advanced_analytics():
    avg = 0
    if global_speed_count > 0:
        avg = global_total_speed / global_speed_count
        
    flow_rate = sum(traffic_history)
    v_min = global_min_speed if global_min_speed != float('inf') else 0.0
    
    return jsonify({
        "avg_speed": round(avg, 1),
        "max_speed": round(global_max_speed, 1),
        "min_speed": round(v_min, 1),
        "flow_rate": flow_rate,
        "left_lane": left_lane_count,
        "right_lane": right_lane_count,
        "active_vehicles": len(last_detections),
        "speed_history": speed_history,
        "stopped_alert": global_stopped_alert,
        "sys_fps": round(current_fps_display, 1) if 'current_fps_display' in globals() else 0,
        "sys_cpu": psutil.cpu_percent(interval=None),
        "sys_ram": psutil.virtual_memory().percent
    })

@app.route('/recent_events')
def recent_events_api():
    return jsonify(recent_events)

# ─── UYGULAMA BAŞLATMA ────────────────────────────────────────────────────────
if __name__ == "__main__":
    t_ocr = threading.Thread(target=ocr_worker, daemon=True)
    t_ocr.start()
    
    t = threading.Thread(target=process, daemon=True)
    t.start()
    app.run(debug=True, use_reloader=False)