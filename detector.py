import cv2
import numpy as np
import time
import os
import io
import psycopg2
import requests
from datetime import datetime, timedelta
from ultralytics import YOLO
from minio import Minio

# --- КОНФИГУРАЦИЯ СИСТЕМЫ ---
os.environ['QT_QPA_FONTDIR'] = '/home/user/anaconda3/envs/spark_env/fonts/'
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# --- ИСПРАВЛЕННАЯ КОНФИГУРАЦИЯ БАЗЫ (Локальная) ---
# Используем f-строку для чистоты символов
DB_NAME, DB_USER, DB_PASS, DB_HOST = "user02", "postgres", "root", "127.0.0.1"
DB_URL = f"dbname={DB_NAME} user={DB_USER} password={DB_PASS} host={DB_HOST} port=5432"

RTMP_URL = "rtmp://195.122.224.227:6666/live/test"
WEATHER_UPDATE_INTERVAL = 900

# --- ГЕОМЕТРИЧЕСКИЕ КОНСТАНТЫ ---
ROI_PERCENT_POINTS = [(0, 0.55), (0.8, 0.2), (1, 1), (0, 1)]
LINE_START_PCT = [(0.3, 0.42), (0.67, 0.75)]
LINE_END_PCT = [(0.45, 0.35), (0.8, 0.55)]
REAL_DIST_M = 3.0
LINE_THRESHOLD = 10


# --- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ---

def get_weather(lat=55.75, lon=37.61):
    """Получение погоды без ключа API"""
    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
        resp = requests.get(url, timeout=5)
        if resp.status_code == 200:
            w = resp.json()['current_weather']
            return {"temp": w['temperature'], "hum": 50, "desc": "Current"}
    except:
        pass
    return {"temp": 0, "hum": 0, "desc": "N/A"}


def get_pixel_coords(pts, w, h):
    return np.array([(int(p[0] * w), int(p[1] * h)) for p in pts], np.int32)


def point_line_distance(px, py, x1, y1, x2, y2):
    line_vec = np.array([x2 - x1, y2 - y1])
    p_vec = np.array([px - x1, py - y1])
    line_len_sq = np.sum(line_vec ** 2)
    if line_len_sq == 0: return np.linalg.norm(p_vec)
    t = np.clip(np.dot(p_vec, line_vec) / line_len_sq, 0, 1)
    return np.linalg.norm(p_vec - (line_vec * t))


def log_event(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# --- ОСНОВНОЙ ЦИКЛ ---

def run_detector():
    log_event("🚀 Запуск системы...")
    model = YOLO("yolo11s.pt").to('cpu')

    # Пытаемся открыть поток
    cap = cv2.VideoCapture(RTMP_URL)

    weather_data = {"temp": 0, "hum": 0, "desc": "Loading..."}
    last_weather_update = 0

    # Подключение к БД с принудительной кодировкой
    db_conn, cursor, db_active = None, None, False
    try:
        db_conn = psycopg2.connect(DB_URL, connect_timeout=5)
        db_conn.set_client_encoding('UTF8')
        db_conn.autocommit = True
        cursor = db_conn.cursor()
        db_active = True
        log_event("✅ БД подключена (Localhost)")
    except Exception as e:
        log_event(f"⚠️ БД ошибка: {e}")

    entry_frames, processed_ids = {}, set()
    final_speeds, speed_display_times = {}, {}
    frame_counter = 0

    try:
        while True:
            current_ts = time.time()

            # Обновление погоды
            if current_ts - last_weather_update > WEATHER_UPDATE_INTERVAL:
                weather_data = get_weather()
                last_weather_update = current_ts
                log_event(f"☁️ Погода обновлена: {weather_data['temp']}°C")

            success, frame = cap.read()
            if not success or frame is None:
                log_event("⚠️ Поток прерван, переподключение...")
                time.sleep(2)
                cap.release()
                cap = cv2.VideoCapture(RTMP_URL)
                continue

            frame_counter += 1
            h, w = frame.shape[:2]
            roi_pixels = get_pixel_coords(ROI_PERCENT_POINTS, w, h)
            l_start = get_pixel_coords(LINE_START_PCT, w, h)
            l_end = get_pixel_coords(LINE_END_PCT, w, h)

            results = model.track(frame, persist=True, verbose=False, classes=[2, 3, 5, 7])

            if results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                ids = results[0].boxes.id.cpu().numpy().astype(int)
                clss = results[0].boxes.cls.cpu().numpy().astype(int)

                for i in range(len(ids)):
                    x1, y1, x2, y2 = boxes[i]
                    t_id, cx, cy = ids[i], (x1 + x2) / 2, (y1 + y2) / 2

                    if cv2.pointPolygonTest(roi_pixels, (int(cx), int(cy)), False) < 0:
                        continue

                    # Расчет скорости[cite: 3]
                    d_start = point_line_distance(cx, cy, *l_start.flatten())
                    d_end = point_line_distance(cx, cy, *l_end.flatten())

                    if d_start < LINE_THRESHOLD and t_id not in entry_frames:
                        entry_frames[t_id] = frame_counter

                    if d_end < LINE_THRESHOLD and t_id in entry_frames and t_id not in processed_ids:
                        frames_elapsed = frame_counter - entry_frames[t_id]
                        if frames_elapsed > 3:
                            speed_val = (REAL_DIST_M / (frames_elapsed / 25.0)) * 3.6
                            final_speeds[t_id] = round(speed_val, 1)
                            processed_ids.add(t_id)
                            speed_display_times[t_id] = current_ts

                            # ЗАПИСЬ В БД ПРИ ДЕТЕКЦИИ ФИНИША
                            if db_active:
                                try:
                                    cursor.execute("""
                                        INSERT INTO full_tracking_data 
                                        (video_id, track_id, object_type, speed_km_h, 
                                         temperature, humidity, weather_desc, detection_time)
                                        VALUES (12, %s, %s, %s, %s, %s, %s, NOW())
                                    """, (int(t_id), model.names[clss[i]], float(final_speeds[t_id]),
                                          float(weather_data['temp']), float(weather_data['hum']),
                                          weather_data['desc']))
                                except Exception as e:
                                    log_event(f"❌ Ошибка вставки: {e}")

                    # Визуализация
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{t_id} {final_speeds.get(t_id, '')}", (int(x1), int(y1) - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Вывод погоды и интерфейса[cite: 3]
            cv2.putText(frame, f"Weather: {weather_data['temp']}C", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
            cv2.imshow('Traffic Detector', cv2.resize(frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        if db_conn: db_conn.close()


if __name__ == "__main__":
    run_detector()