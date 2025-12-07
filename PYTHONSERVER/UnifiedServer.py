import socket
import struct
import json
import threading
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from collections import deque

# --- CONFIGURATION ---
HOST = '127.0.0.1'
PORTS = {
    'camera': 5000,
    'lidar': 6000,
    'telemetry': 7000
}

# --- SHARED DATA STORE ---
# Threads write to these, Main Loop reads from them
shared_data = {
    'image': None,
    'lidar_points': None,
    'telemetry': {}
}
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
                # Header: CamID (4b) + Length (4b)
                header = receive_all(conn, 8)
                if not header: break
                
                cam_id, img_len = struct.unpack('<ii', header)
                
                # Payload
                img_data = receive_all(conn, img_len)
                if not img_data: break
                
                # Decode
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is not None:
                    # Update shared state (Thread-safe assignment)
                    shared_data['image'] = cv2.flip(frame, 0)
            conn.close()
        except Exception as e:
            # print(f"Camera Error: {e}")
            pass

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
                # Length (4b)
                len_bytes = receive_all(conn, 4)
                if not len_bytes: break
                msg_len = struct.unpack('<i', len_bytes)[0]
                
                # Payload
                json_bytes = receive_all(conn, msg_len)
                if not json_bytes: break
                
                # Parse
                data_str = json_bytes.decode('utf-8')
                data_obj = json.loads(data_str)
                # Store as numpy array
                shared_data['lidar_points'] = np.array(data_obj['points'])
            conn.close()
        except:
            pass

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
                # Length (4b)
                len_bytes = receive_all(conn, 4)
                if not len_bytes: break
                msg_len = struct.unpack('<i', len_bytes)[0]
                
                # Payload
                json_bytes = receive_all(conn, msg_len)
                if not json_bytes: break
                
                # Parse
                data_str = json_bytes.decode('utf-8')
                shared_data['telemetry'] = json.loads(data_str)
            conn.close()
        except:
            pass

# --- MAIN: Visualization Loop ---
def main():
    global running
    
    # Start Threads
    t1 = threading.Thread(target=camera_thread, daemon=True)
    t2 = threading.Thread(target=lidar_thread, daemon=True)
    t3 = threading.Thread(target=telemetry_thread, daemon=True)
    t1.start(); t2.start(); t3.start()

    # Setup Matplotlib (LiDAR)
    plt.ion()
    fig = plt.figure(figsize=(10, 5))
    
    # Subplot 1: LiDAR
    ax = fig.add_subplot(121, projection='3d')
    ax.view_init(elev=30, azim=45)
    
    # Subplot 2: Telemetry Text (Placeholder for now, printed to console mostly)
    ax2 = fig.add_subplot(122)
    ax2.axis('off')
    text_handle = ax2.text(0.1, 0.5, "Waiting for data...", fontsize=10)

    print("🚀 Server Started. Press Ctrl+C to stop.")

    try:
        while True:
            # 1. Update Camera Window (OpenCV)
            if shared_data['image'] is not None:
                cv2.imshow("Rover Camera", shared_data['image'])
            
            # 2. Update LiDAR Plot (Matplotlib)
            # Clearing axes is slow, ideally use set_data/set_3d_properties but clear is simpler
            if shared_data['lidar_points'] is not None:
                points = shared_data['lidar_points']
                if len(points) > 0:
                    ax.clear()
                    ax.set_xlim3d(-30, 30); ax.set_ylim3d(-30, 30); ax.set_zlim3d(-10, 10)
                    ax.set_title("LiDAR Point Cloud (Local)")
                    
                    # Unity (X, Y, Z) -> Plot (X, Z, Y) typically, depends on preference
                    # Unity Y is Up. Matplotlib Z is Up.
                    xs = points[:, 0]
                    ys = points[:, 2] # Unity Z -> Plot Y
                    zs = points[:, 1] # Unity Y -> Plot Z
                    
                    ax.scatter(xs, ys, zs, c='r', marker='.', s=1, alpha=0.5)
                    # Draw Car
                    ax.scatter([0], [0], [0], c='b', marker='^', s=50, label="Car")

            # 3. Update Telemetry Text
            tel = shared_data['telemetry']
            if tel:
                status_text = (
                    f"SPEED: {tel.get('speed_kmh', 0)} km/h\n"
                    f"STEER: {tel.get('steering_angle', 0)} deg\n"
                    f"IMU LOCAL VEL: {tel.get('imu', {}).get('vel_z', 0)} m/s\n"
                    f"WHEEL RPM (FL): {tel.get('wheels', {}).get('fl_rpm', 0)}\n"
                )
                text_handle.set_text(status_text)

            # Refresh Plot
            plt.pause(0.01)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        running = False
        cv2.destroyAllWindows()
        plt.close()

if __name__ == "__main__":
    main()