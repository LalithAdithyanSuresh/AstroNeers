import socket
import struct
import cv2
import numpy as np
import traceback # Added for detailed error tracking

# Configuration
HOST = '127.0.0.1'
PORT = 5000

def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    # Prevent "Address already in use" errors if you restart quickly
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1) 
    
    try:
        server.bind((HOST, PORT))
        server.listen(1)
        print(f"DEBUG: Server socket created. Listening on {HOST}:{PORT}...")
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
            # 1. Read Protocol Header: CameraID (4 bytes) + ImageLength (4 bytes) = 8 bytes
            print("DEBUG: Waiting for 8-byte header from Unity...") # ADDED DEBUG
            header_data = receive_all(conn, 8)
            
            if not header_data:
                print("DEBUG: Connection closed by client or empty header received.")
                break
            
            # print(f"DEBUG: Header received (Hex): {header_data.hex()}") # Uncomment for raw bytes debug

            # Unpack: 'i' = int (4 bytes), 'i' = int (4 bytes) (Little Endian)
            try:
                cam_id, img_len = struct.unpack('<ii', header_data)
                print(f"DEBUG: Packet Header parsed -> CamID: {cam_id}, Image Size: {img_len} bytes") 
            except struct.error as e:
                print(f"DEBUG: Struct unpack error: {e}. Raw data: {header_data}")
                break

            if img_len <= 0 or img_len > 10000000: # Sanity check (e.g., max 10MB)
                print(f"DEBUG: Suspicious image length: {img_len}. Possible protocol mismatch.")
                break

            # 2. Read the Image Data based on the length we just received
            print(f"DEBUG: Waiting for {img_len} bytes of image payload...") # ADDED DEBUG
            img_data = receive_all(conn, img_len)
            
            if not img_data:
                print("DEBUG: Failed to receive full image payload.")
                break
            
            print(f"DEBUG: Image payload received ({len(img_data)} bytes). Decoding...") # ADDED DEBUG

            # 3. Decode image from bytes (JPG) to a numpy array
            try:
                nparr = np.frombuffer(img_data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"DEBUG: Numpy/CV2 conversion error: {e}")
                continue

            # 4. Display
            if frame is not None:
                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"DEBUG: Successfully displayed 30 frames (Last CamID: {cam_id})")

                # Flip vertically because Unity coordinates are different from OpenCV
                frame = cv2.flip(frame, 0)
                
                window_name = f"Camera {cam_id}"
                cv2.imshow(window_name, frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("DEBUG: Quit signal received from user.")
                    break
            else:
                print(f"DEBUG: cv2.imdecode returned None. Raw data length: {len(img_data)}")
                if len(img_data) > 4:
                    # Print first 4 bytes to check for JPG header (FF D8 FF ...)
                    print(f"DEBUG: First 4 bytes hex: {img_data[:4].hex()}")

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
    """Helper to ensure we get exactly n bytes from the stream"""
    data = b''
    while len(data) < n:
        try:
            packet = sock.recv(n - len(data))
            if not packet:
                print(f"DEBUG: Socket closed mid-stream. Expected {n}, got {len(data)}.")
                return None
            data += packet
        except socket.error as e:
            print(f"DEBUG: Socket receive error: {e}")
            return None
    return data

if __name__ == "__main__":
    start_server()