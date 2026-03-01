import base64
import cv2
import numpy as np
from werkzeug.utils import secure_filename

def allowed_file(filename, allowed_extensions):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_extensions

def encode_image_to_base64(image_array):
    """Encodes an OpenCV image array (BGR) to a base64 string."""
    _, buffer = cv2.imencode('.png', image_array)
    encoded_string = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{encoded_string}"

def decode_image_from_bytes(file_bytes):
    """Decodes raw file bytes uploaded from request into an OpenCV image array (BGR)."""
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img
