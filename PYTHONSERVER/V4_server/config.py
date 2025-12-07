import os

# --- NETWORK SETTINGS ---
HOST = '127.0.0.1'
PORTS = {
    'camera': 5000,
    'lidar': 6000,
    'telemetry': 7000,
    'rocks': 8000
}

# --- WEB SERVER SETTINGS ---
WEB_PORT = 8080
DEBUG_MODE = False

# --- DATA RECORDING SETTINGS ---
ENABLE_DATA_RECORDING = True  # Set to False to stop saving files
OUTPUT_DIRECTORY = r"D:\Astroneer\AstroNeers\PYTHONSERVER\Ouputs"

# If True, it splits the main Rock JSON into individual JSON files for each camera
# Structure: Output/Camera_0/frame_1.json
SPLIT_JSON_BY_CAMERA = True 

# If False, it saves one big JSON in the root and images in subfolders
# Structure: Output/all_data_frame_1.json