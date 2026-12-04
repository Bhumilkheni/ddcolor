import io
import cv2
import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps
from app import config

class ImageValidationError(Exception):
    status_code = 400

class FileTooLargeError(ImageValidationError):
    status_code = 413

async def read_upload(file: UploadFile) -> bytes:
    chunks, total = [], 0
    while chunk := await file.read(1024 * 1024):
        total += len(chunk)
        if total > config.MAX_UPLOAD_BYTES:
            raise FileTooLargeError("File exceeds the 10 MB limit")
        chunks.append(chunk)
    if total == 0:
        raise ImageValidationError("Uploaded file is empty")
    return b"".join(chunks)

def decode_image(data: bytes) -> np.ndarray:
    try:
        probe = Image.open(io.BytesIO(data))
        if probe.format not in config.ALLOWED_FORMATS:
            raise ImageValidationError(
                f"Unsupported format '{probe.format}'. Allowed: JPEG, PNG, WEBP"
            )
        probe.verify()  # cheap integrity check (verify() invalidates the object)
        img = Image.open(io.BytesIO(data))  # re-open for the real decode
        img = ImageOps.exif_transpose(img).convert("RGB")
    except ImageValidationError:
        raise
    except Exception as exc:  # truncated, corrupt, not an image, decompression bomb...
        raise ImageValidationError(f"Invalid or corrupted image: {exc}") from exc
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)  # OpenCV works in BGR


def encode_jpeg(bgr: np.ndarray, quality: int = 95) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
