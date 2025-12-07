import socket
import struct
import json
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import time

HOST = '127.0.0.1'
PORT = 6000

def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"Lidar Server listening on {HOST}:{PORT}")
    except Exception as e:
        print(f"Bind error: {e}")
        return

    # Setup Plot
    plt.ion() # Interactive mode
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=30, azim=45)
    
    # Initial empty plot
    scatter = ax.scatter([], [], [], c='r', marker='.', s=1)
    
    conn, addr = server.accept()
    print(f"Lidar Client connected: {addr}")

    try:
        while True:
            # 1. Read Length (4 bytes)
            len_bytes = receive_all(conn, 4)
            if not len_bytes: break
            
            msg_len = struct.unpack('<i', len_bytes)[0]
            
            # 2. Read JSON Payload
            json_bytes = receive_all(conn, msg_len)
            if not json_bytes: break

            try:
                # 3. Parse JSON
                data_str = json_bytes.decode('utf-8')
                data_obj = json.loads(data_str)
                points = np.array(data_obj['points'])

                if len(points) > 0:
                    # Update Plot
                    # In Unity: Y is up. In Matplotlib: Z is usually up.
                    # Mapping: Unity X -> Plot X, Unity Y -> Plot Z, Unity Z -> Plot Y
                    xs = points[:, 0]
                    ys = points[:, 2] # Swap Y and Z for better top-down view
                    zs = points[:, 1]

                    ax.clear()
                    ax.set_xlim3d(-30, 30)
                    ax.set_ylim3d(-30, 30)
                    ax.set_zlim3d(-10, 10)
                    ax.set_xlabel('X')
                    ax.set_ylabel('Z (Forward)')
                    ax.set_zlabel('Y (Up)')
                    
                    # Plot Car Center
                    ax.scatter([0], [0], [0], c='blue', marker='^', s=50, label="Car")
                    
                    # Plot Cloud
                    ax.scatter(xs, ys, zs, c='red', marker='.', s=2, alpha=0.5)
                    
                    plt.pause(0.001)
                    
            except json.JSONDecodeError:
                print("JSON Error")
            except Exception as e:
                print(f"Vis Error: {e}")

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        conn.close()
        server.close()

def receive_all(sock, n):
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet: return None
            data += packet
        except: return None
    return data

if __name__ == "__main__":
    start_server()