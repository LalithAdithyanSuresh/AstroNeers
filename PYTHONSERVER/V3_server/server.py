import socket
import struct
import json
import threading
import time
import numpy as np
import cv2
import base64
import math
from flask import Flask, render_template
from flask_socketio import SocketIO

# --- CONFIGURATION ---
HOST = '127.0.0.1'
PORTS = {
    'camera': 5000,
    'lidar': 6000,
    'telemetry': 7000,
    'rocks': 8000  # NEW PORT
}

# --- GLOBAL SLAM STATE ---
MAP_SIZE = 800  
MAP_SCALE = 5   
car_pose = {'x': 0.0, 'z': 0.0, 'yaw': 0.0} 
global_map_img = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.uint8)
last_telemetry_time = time.time()

# --- FLASK ---
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')
running = True

def receive_all(sock, n):
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet: return None
            data += packet
        except: return None
    return data

# ... [KEEP PREVIOUS ODOMETRY/MAP FUNCTIONS HERE] ...
# (Functions update_odometry and update_map_image remain exactly the same as previous step)
def update_odometry(telemetry_data):
    global car_pose, last_telemetry_time
    current_time = time.time()
    dt = current_time - last_telemetry_time
    last_telemetry_time = current_time
    vel_fwd = telemetry_data.get('imu', {}).get('vel_z', 0)
    yaw_rate = telemetry_data.get('imu', {}).get('ang_y', 0)
    car_pose['yaw'] += yaw_rate * dt
    car_pose['x'] += vel_fwd * math.sin(car_pose['yaw']) * dt
    car_pose['z'] += vel_fwd * math.cos(car_pose['yaw']) * dt

def update_map_image(lidar_points):
    global global_map_img
    cx, sz = math.cos(car_pose['yaw']), math.sin(car_pose['yaw'])
    center_offset = MAP_SIZE // 2
    for p in lidar_points:
        lx, lz = p[0], p[2] 
        gx = (lx * cx + lz * sz) + car_pose['x']
        gz = (-lx * sz + lz * cx) + car_pose['z']
        px = int(gx * MAP_SCALE) + center_offset
        py = int(-gz * MAP_SCALE) + center_offset
        if 0 <= px < MAP_SIZE and 0 <= py < MAP_SIZE:
            global_map_img[py, px] = (255, 255, 255) 
    car_px = int(car_pose['x'] * MAP_SCALE) + center_offset
    car_py = int(-car_pose['z'] * MAP_SCALE) + center_offset
    if 0 <= car_px < MAP_SIZE and 0 <= car_py < MAP_SIZE:
        cv2.circle(global_map_img, (car_px, car_py), 1, (0, 0, 255), -1)

# --- THREADS ---
def camera_thread():
    # ... (Same as before) ...
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORTS['camera']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                header = receive_all(conn, 8)
                if not header: break
                cid, length = struct.unpack('<ii', header)
                data = receive_all(conn, length)
                if not data: break
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    _, buf = cv2.imencode('.jpg', frame)
                    b64 = base64.b64encode(buf).decode('utf-8')
                    socketio.emit('video_frame', {'cam_id': cid, 'image': b64})
            conn.close()
        except: time.sleep(1)

def lidar_thread():
    # ... (Same as before) ...
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORTS['lidar']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                lb = receive_all(conn, 4)
                if not lb: break
                length = struct.unpack('<i', lb)[0]
                data = receive_all(conn, length)
                if not data: break
                obj = json.loads(data.decode('utf-8'))
                socketio.emit('lidar_update', obj)
                update_map_image(obj['points'])
                _, buf = cv2.imencode('.jpg', global_map_img)
                b64 = base64.b64encode(buf).decode('utf-8')
                socketio.emit('map_update', {'image': b64})
            conn.close()
        except: time.sleep(1)

def telemetry_thread():
    # ... (Same as before) ...
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORTS['telemetry']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                lb = receive_all(conn, 4)
                if not lb: break
                length = struct.unpack('<i', lb)[0]
                data = receive_all(conn, length)
                if not data: break
                obj = json.loads(data.decode('utf-8'))
                update_odometry(obj) 
                socketio.emit('telemetry_update', obj)
            conn.close()
        except: time.sleep(1)

# --- NEW WORKER: ROCK DETECTOR ---
def rocks_thread():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORTS['rocks']))
    s.listen(1)
    print(f"🪨 Rock Thread listening on {PORTS['rocks']}")

    while running:
        try:
            conn, _ = s.accept()
            print("🪨 Rock Detector Connected")
            while running:
                lb = receive_all(conn, 4)
                if not lb: break
                length = struct.unpack('<i', lb)[0]
                data = receive_all(conn, length)
                if not data: break
                
                # Forward to Web
                obj = json.loads(data.decode('utf-8'))
                socketio.emit('rocks_update', obj)
            conn.close()
        except: time.sleep(1)

@app.route('/')
def index(): return render_template('dashboard.html')

if __name__ == "__main__":
    print("🚀 Unified Server Starting...")
    t1=threading.Thread(target=camera_thread,daemon=True); t1.start()
    t2=threading.Thread(target=lidar_thread,daemon=True); t2.start()
    t3=threading.Thread(target=telemetry_thread,daemon=True); t3.start()
    t4=threading.Thread(target=rocks_thread,daemon=True); t4.start() # New Thread
    socketio.run(app, host='0.0.0.0', port=8080, debug=False)