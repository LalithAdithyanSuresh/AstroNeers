import socket
import struct
import cv2
import numpy as np
import traceback
import os
import time

# Configuration
HOST = '127.0.0.1'
PORT = 5000
OUTPUT_FOLDER = "D:\\TEMPCAMFEED"  # Base folder for images

def ensure_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    
    # Create base output folder
    ensure_directory(OUTPUT_FOLDER)
    
    try:
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"DEBUG: Server socket created. Listening on {HOST}:{PORT}...")
        print(f"DEBUG: Images will be saved to '{os.path.abspath(OUTPUT_FOLDER)}'")
        print("Press 'q' in the image window to quit.")
    except Exception as e:
        print(f"DEBUG: Failed to bind server: {e}")
        return

    print("DEBUG: Waiting for Unity client to connect...")
    conn, addr = server.accept()
    print(f"DEBUG: Client connected from {addr}")

    try:
        frame_count = 0
        while True:
            # 1. Read Protocol Header
            header_data = receive_all(conn, 8)
            if not header_data:
                break

            # Unpack
            try:
                cam_id, img_len = struct.unpack('<ii', header_data)
            except struct.error:
                break

            if img_len <= 0 or img_len > 10000000:
                break

            # 2. Read Image Data
            img_data = receive_all(conn, img_len)
            if not img_data:
                break

            # 3. Decode
            try:
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception:
                continue

            # 4. Save and Display
            if frame is not None:
                # Flip vertically to match Unity's coordinate system
                frame = cv2.flip(frame, 0)
                
                # --- SAVE LOGIC ---
                # 1. Create specific folder for this camera ID
                cam_folder = os.path.join(OUTPUT_FOLDER, f"Camera_{cam_id}")
                ensure_directory(cam_folder)

                # 2. Generate unique filename (using timestamp)
                timestamp = int(time.time() * 1000) # Milliseconds
                filename = f"{cam_folder}/frame_{timestamp}.jpg"

                # 3. Save the file
                cv2.imwrite(filename, frame)
                # ------------------

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"DEBUG: Saved 30 frames (Last: {filename})")

                # Show window
                window_name = f"Camera {cam_id}"
                cv2.imshow(window_name, frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("DEBUG: Quit signal received.")
                    break

    except KeyboardInterrupt:
        print("\nDEBUG: Server stopped by User (Ctrl+C).")
    except Exception as e:
        print(f"DEBUG: Critical loop error: {e}")
        traceback.print_exc()
    finally:
        print("DEBUG: Cleaning up connection.")
        if 'conn' in locals(): conn.close()
        server.close()
        cv2.destroyAllWindows()

def receive_all(sock, n):
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet:
                return None
            data += packet
        except socket.error:
            return None
    return data

if __name__ == "__main__":
    start_server()