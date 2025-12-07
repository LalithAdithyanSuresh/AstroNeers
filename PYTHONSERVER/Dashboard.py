import socket
import struct
import json
import threading
import time
import numpy as np
import cv2
import base64
from flask import Flask, render_template
from flask_socketio import SocketIO

# --- CONFIGURATION ---
HOST = '127.0.0.1'
PORTS = {
    'camera': 5000,
    'lidar': 6000,
    'telemetry': 7000
}

# --- FLASK SETUP ---
app = Flask(__name__)
# threading_mode is important for background socket listeners
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

running = True

# --- HELPER: Receive Exact Bytes ---
def receive_all(sock, n):
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet: return None
            data += packet
        except: return None
    return data

# --- WORKER: Camera Receiver ---
def camera_thread():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORTS['camera']))
    server.listen(1)
    print(f"📸 Camera Thread listening on {PORTS['camera']}")
    
    while running:
        try:
            conn, addr = server.accept()
            print("📸 Camera Connected")
            while running:
                # Header
                header = receive_all(conn, 8)
                if not header: break
                cam_id, img_len = struct.unpack('<ii', header)
                
                # Payload
                img_data = receive_all(conn, img_len)
                if not img_data: break
                
                # Decode & Web Encode
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if frame is not None:
                    # Convert to Base64 for Web Display
                    # We skip cv2.flip here because CSS can flip it easier if needed, 
                    # but keeping consistency with previous Unity setup:
                    frame = cv2.flip(frame, 0) 
                    
                    _, buffer = cv2.imencode('.jpg', frame)
                    b64_str = base64.b64encode(buffer).decode('utf-8')
                    
                    # Emit to Web Client
                    socketio.emit('video_frame', {'cam_id': cam_id, 'image': b64_str})
            conn.close()
        except Exception as e:
            # print(f"Camera Error: {e}")
            time.sleep(1)

# --- WORKER: LiDAR Receiver ---
def lidar_thread():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORTS['lidar']))
    server.listen(1)
    print(f"📡 LiDAR Thread listening on {PORTS['lidar']}")

    while running:
        try:
            conn, addr = server.accept()
            print("📡 LiDAR Connected")
            while running:
                # Length
                len_bytes = receive_all(conn, 4)
                if not len_bytes: break
                msg_len = struct.unpack('<i', len_bytes)[0]
                
                # Payload
                json_bytes = receive_all(conn, msg_len)
                if not json_bytes: break
                
                # Forward raw JSON data to Web Client
                # (Parsing in JS is faster for UI than parsing in Python then re-dumping)
                data_str = json_bytes.decode('utf-8')
                data_obj = json.loads(data_str)
                
                # Optimize: Convert complex array to simple list of lists if not already
                # Unity sends {"points": [[x,y,z], ...]} which is perfect for Plotly
                socketio.emit('lidar_update', data_obj)
            conn.close()
        except:
            time.sleep(1)

# --- WORKER: Telemetry Receiver ---
def telemetry_thread():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORTS['telemetry']))
    server.listen(1)
    print(f"🏎️ Telemetry Thread listening on {PORTS['telemetry']}")

    while running:
        try:
            conn, addr = server.accept()
            print("🏎️ Telemetry Connected")
            while running:
                # Length
                len_bytes = receive_all(conn, 4)
                if not len_bytes: break
                msg_len = struct.unpack('<i', len_bytes)[0]
                
                # Payload
                json_bytes = receive_all(conn, msg_len)
                if not json_bytes: break
                
                # Forward to Web
                data_str = json_bytes.decode('utf-8')
                data_obj = json.loads(data_str)
                socketio.emit('telemetry_update', data_obj)
            conn.close()
        except:
            time.sleep(1)

# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template('dashboard.html')

# --- MAIN ---
if __name__ == "__main__":
    print("🚀 Web Server Starting...")
    print("👉 Open http://127.0.0.1:8080 in your browser")
    
    # Start Background Listeners
    t1 = threading.Thread(target=camera_thread, daemon=True)
    t2 = threading.Thread(target=lidar_thread, daemon=True)
    t3 = threading.Thread(target=telemetry_thread, daemon=True)
    t1.start(); t2.start(); t3.start()

    # Start Web Server
    # debug=False is important when using threading mode with sockets
    socketio.run(app, host='0.0.0.0', port=8080, debug=False)