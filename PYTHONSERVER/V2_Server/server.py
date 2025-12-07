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
PORTS = {'camera': 5000, 'lidar': 6000, 'telemetry': 7000}

# --- GLOBAL SLAM STATE ---
MAP_SIZE = 800  # Pixels
MAP_SCALE = 5   # Pixels per meter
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

# --- SLAM LOGIC ---
def update_odometry(telemetry_data):
    global car_pose, last_telemetry_time
    current_time = time.time()
    dt = current_time - last_telemetry_time
    last_telemetry_time = current_time

    # Unity Z=Forward, X=Right, Y=Up. Yaw is Rotation Y.
    vel_fwd = telemetry_data.get('imu', {}).get('vel_z', 0)
    yaw_rate = telemetry_data.get('imu', {}).get('ang_y', 0)

    # Dead Reckoning
    car_pose['yaw'] += yaw_rate * dt
    car_pose['x'] += vel_fwd * math.sin(car_pose['yaw']) * dt
    car_pose['z'] += vel_fwd * math.cos(car_pose['yaw']) * dt

def update_map_image(lidar_points):
    global global_map_img
    
    cx, sz = math.cos(car_pose['yaw']), math.sin(car_pose['yaw'])
    center_offset = MAP_SIZE // 2

    # Draw Points
    for p in lidar_points:
        lx, lz = p[0], p[2] # Local X, Z
        
        # Rotate & Translate to Global Map Space
        gx = (lx * cx + lz * sz) + car_pose['x']
        gz = (-lx * sz + lz * cx) + car_pose['z']

        px = int(gx * MAP_SCALE) + center_offset
        py = int(-gz * MAP_SCALE) + center_offset

        if 0 <= px < MAP_SIZE and 0 <= py < MAP_SIZE:
            global_map_img[py, px] = (255, 255, 255) # White dot

    # Draw Car Trail (Red)
    car_px = int(car_pose['x'] * MAP_SCALE) + center_offset
    car_py = int(-car_pose['z'] * MAP_SCALE) + center_offset
    if 0 <= car_px < MAP_SIZE and 0 <= car_py < MAP_SIZE:
        cv2.circle(global_map_img, (car_px, car_py), 1, (0, 0, 255), -1)

# --- THREADS ---
def camera_thread():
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
                
                # Decode & Send
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    # No flip here (CSS handles it), send as base64
                    _, buf = cv2.imencode('.jpg', frame)
                    b64 = base64.b64encode(buf).decode('utf-8')
                    socketio.emit('video_frame', {'cam_id': cid, 'image': b64})
            conn.close()
        except: time.sleep(1)

def lidar_thread():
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
                
                # Parse
                obj = json.loads(data.decode('utf-8'))
                points = obj['points']

                # 1. Emit Raw Points for 3D View (Left Bottom)
                socketio.emit('lidar_update', obj)

                # 2. Update & Emit Global Map (Right Bottom)
                update_map_image(points)
                _, buf = cv2.imencode('.jpg', global_map_img)
                b64 = base64.b64encode(buf).decode('utf-8')
                socketio.emit('map_update', {'image': b64})
            conn.close()
        except: time.sleep(1)

def telemetry_thread():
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
                update_odometry(obj) # Update global position
                socketio.emit('telemetry_update', obj)
            conn.close()
        except: time.sleep(1)

@app.route('/')
def index(): return render_template('dashboard.html')

if __name__ == "__main__":
    print("🚀 SLAM Dashboard running at http://127.0.0.1:8080")
    t1=threading.Thread(target=camera_thread,daemon=True); t1.start()
    t2=threading.Thread(target=lidar_thread,daemon=True); t2.start()
    t3=threading.Thread(target=telemetry_thread,daemon=True); t3.start()
    socketio.run(app, host='0.0.0.0', port=8080, debug=False)