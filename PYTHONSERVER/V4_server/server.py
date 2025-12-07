import socket
import struct
import json
import threading
import time
import numpy as np
import cv2
import base64
import math
import os
import config
from flask import Flask, render_template
from flask_socketio import SocketIO

# --- STATE MANAGEMENT ---
# Buffers to hold the latest data from other threads
shared_state = {
    'lidar': [],
    'telemetry': {},
    'images': {}
}
state_lock = threading.Lock()

dataset_frame_count = 0
running = True

# --- FLASK SETUP ---
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

def receive_all(sock, n):
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet: return None
            data += packet
        except: return None
    return data

# --- DATASET SAVING ---
def save_dataset_frame(rock_data_obj):
    global dataset_frame_count
    
    if not config.ENABLE_DATA_RECORDING:
        return

    dataset_frame_count += 1
    current_frame_idx = dataset_frame_count
    
    # Get Seed from Rock Packet (or default to 0)
    current_seed = rock_data_obj.get('seed', 0)

    if not os.path.exists(config.OUTPUT_DIRECTORY):
        os.makedirs(config.OUTPUT_DIRECTORY)

    # --- 1. SAVE IMAGES ---
    for cam_info in rock_data_obj.get('cameras', []):
        cam_id = cam_info['id']
        
        raw_img_data = None
        with state_lock:
            if cam_id in shared_state['images']:
                raw_img_data = shared_state['images'][cam_id]
        
        if raw_img_data is None: continue

        # Folder: Output/Camera_X
        cam_folder = os.path.join(config.OUTPUT_DIRECTORY, f"Camera_{cam_id}")
        if not os.path.exists(cam_folder): os.makedirs(cam_folder)

        # Filename: Camera_X_Seed_Y_Frame_Z.jpg
        img_filename = f"Camera_{cam_id}_Seed_{current_seed}_Frame_{current_frame_idx}.jpg"
        img_path = os.path.join(cam_folder, img_filename)
        
        nparr = np.frombuffer(raw_img_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is not None:
            cv2.imwrite(img_path, img)

    # --- 2. SAVE METADATA (Rocks + Lidar + Telemetry) ---
    meta_folder = os.path.join(config.OUTPUT_DIRECTORY, "Metadata")
    if not os.path.exists(meta_folder): os.makedirs(meta_folder)

    # Filename: data_Seed_Y_Frame_Z.json
    json_filename = f"data_Seed_{current_seed}_Frame_{current_frame_idx}.json"
    json_path = os.path.join(meta_folder, json_filename)

    # Snapshot current state safely
    with state_lock:
        current_lidar = shared_state['lidar']
        current_telemetry = shared_state['telemetry']

    combined_data = {
        "frame_id": current_frame_idx,
        "seed": current_seed,
        "timestamp": time.time(),
        "rock_annotations": rock_data_obj.get('cameras', []),
        "telemetry": current_telemetry,
        "lidar_points": current_lidar
    }
    
    with open(json_path, 'w') as f:
        json.dump(combined_data, f)

    if dataset_frame_count % 10 == 0:
        print(f"💾 Saved Frame #{dataset_frame_count} (Seed: {current_seed})")

# --- SLAM HELPERS (Keep existing logic) ---
MAP_SIZE = 800; MAP_SCALE = 5; car_pose = {'x':0.0,'z':0.0,'yaw':0.0}; last_tel_time = time.time()
global_map = np.zeros((MAP_SIZE, MAP_SIZE, 3), dtype=np.uint8)

def update_odometry(tel):
    global car_pose, last_tel_time
    cur_time = time.time(); dt = cur_time - last_tel_time; last_tel_time = cur_time
    vf = tel.get('imu',{}).get('vel_z',0); yr = tel.get('imu',{}).get('ang_y',0)
    car_pose['yaw']+=yr*dt; car_pose['x']+=vf*math.sin(car_pose['yaw'])*dt; car_pose['z']+=vf*math.cos(car_pose['yaw'])*dt

def update_map(pts):
    global global_map
    cx, sz = math.cos(car_pose['yaw']), math.sin(car_pose['yaw']); off = MAP_SIZE//2
    for p in pts:
        gx=(p[0]*cx + p[2]*sz)+car_pose['x']; gz=(-p[0]*sz + p[2]*cx)+car_pose['z']
        px=int(gx*MAP_SCALE)+off; py=int(-gz*MAP_SCALE)+off
        if 0<=px<MAP_SIZE and 0<=py<MAP_SIZE: global_map[py,px]=(255,255,255)
    cx=int(car_pose['x']*MAP_SCALE)+off; cy=int(-car_pose['z']*MAP_SCALE)+off
    if 0<=cx<MAP_SIZE and 0<=cy<MAP_SIZE: cv2.circle(global_map,(cx,cy),1,(0,0,255),-1)

# --- THREADS ---
def camera_thread():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((config.HOST, config.PORTS['camera']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                h = receive_all(conn, 8)
                if not h: break
                cid, l = struct.unpack('<ii', h)
                d = receive_all(conn, l)
                if not d: break
                
                with state_lock: shared_state['images'][cid] = d
                
                f = cv2.imdecode(np.frombuffer(d, np.uint8), cv2.IMREAD_COLOR)
                if f is not None:
                    _, b = cv2.imencode('.jpg', f)
                    socketio.emit('video_frame', {'cam_id': cid, 'image': base64.b64encode(b).decode('utf-8')})
            conn.close()
        except: time.sleep(1)

def lidar_thread():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((config.HOST, config.PORTS['lidar']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                lb = receive_all(conn, 4); 
                if not lb: break
                l = struct.unpack('<i', lb)[0]
                d = receive_all(conn, l)
                if not d: break
                obj = json.loads(d.decode('utf-8'))
                
                with state_lock: shared_state['lidar'] = obj.get('points', [])

                socketio.emit('lidar_update', obj)
                update_map(obj['points'])
                _, b = cv2.imencode('.jpg', global_map)
                socketio.emit('map_update', {'image': base64.b64encode(b).decode('utf-8')})
            conn.close()
        except: time.sleep(1)

def telemetry_thread():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((config.HOST, config.PORTS['telemetry']))
    s.listen(1)
    while running:
        try:
            conn, _ = s.accept()
            while running:
                lb = receive_all(conn, 4); 
                if not lb: break
                l = struct.unpack('<i', lb)[0]
                d = receive_all(conn, l)
                if not d: break
                obj = json.loads(d.decode('utf-8'))
                
                with state_lock: shared_state['telemetry'] = obj

                update_odometry(obj)
                socketio.emit('telemetry_update', obj)
            conn.close()
        except: time.sleep(1)

def rocks_thread():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((config.HOST, config.PORTS['rocks']))
    s.listen(1)
    print(f"🪨 Rock Thread listening on {config.PORTS['rocks']}")
    while running:
        try:
            conn, _ = s.accept()
            while running:
                lb = receive_all(conn, 4)
                if not lb: break
                l = struct.unpack('<i', lb)[0]
                d = receive_all(conn, l)
                if not d: break
                
                obj = json.loads(d.decode('utf-8'))
                socketio.emit('rocks_update', obj)
                
                # TRIGGER SAVE
                if config.ENABLE_DATA_RECORDING:
                    save_dataset_frame(obj)
            conn.close()
        except: time.sleep(1)

@app.route('/')
def index(): return render_template('dashboard.html')

if __name__ == "__main__":
    print(f"🚀 Server Starting... Recording: {config.ENABLE_DATA_RECORDING}")
    t1=threading.Thread(target=camera_thread,daemon=True); t1.start()
    t2=threading.Thread(target=lidar_thread,daemon=True); t2.start()
    t3=threading.Thread(target=telemetry_thread,daemon=True); t3.start()
    t4=threading.Thread(target=rocks_thread,daemon=True); t4.start()
    socketio.run(app, host='0.0.0.0', port=config.WEB_PORT, debug=config.DEBUG_MODE)