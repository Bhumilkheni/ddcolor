import base64
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response

from app import config, db
from app.image_utils import ImageValidationError, decode_image, encode_jpeg, read_upload
from app.model import ColorizerModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("colorizer")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    colorizer = ColorizerModel()
    colorizer.load()
    app.state.colorizer = colorizer
    logger.info("DDColor loaded on %s", colorizer.device)
    yield
    await db.close_client()


app = FastAPI(title="DDColor Colorization API", version="1.0.0", lifespan=lifespan)


def get_client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def save_output(jpeg: bytes, original_name: str) -> str:
    stem = Path(original_name or "image").stem or "image"
    safe = "".join(c for c in stem if c.isalnum() or c in "-_")[:60] or "image"
    path = Path(config.OUTPUT_DIR) / f"{uuid.uuid4().hex[:8]}_{safe}_colorized.jpg"
    path.write_bytes(jpeg)
    return str(path)


async def process_upload(request: Request, file: UploadFile, endpoint: str):
    start = time.perf_counter()
    meta = {"filename": file.filename, "file_size_bytes": None,
            "original_width": None, "original_height": None}
    status_code, summary = 200, {"status": "success", "output_format": "image/jpeg",
                                 "message": "Image colorized successfully"}
    error = None
    result = None
    try:
        data = await read_upload(file)
        meta["file_size_bytes"] = len(data)
        bgr = decode_image(data)
        meta["original_height"], meta["original_width"] = bgr.shape[:2]

        # Inference is CPU/GPU-bound: run in a worker thread to keep the event loop free.
        t0 = time.perf_counter()
        out = await run_in_threadpool(request.app.state.colorizer.colorize, bgr)
        jpeg = encode_jpeg(out)
        infer_ms = (time.perf_counter() - t0) * 1000
        await run_in_threadpool(save_output, jpeg, file.filename)
        result = (jpeg, meta["original_width"], meta["original_height"], infer_ms, file.filename)
    except ImageValidationError as exc:
        status_code = exc.status_code
        summary = {"status": "error", "output_format": None, "message": str(exc)}
        error = HTTPException(status_code=status_code, detail=str(exc))
    except Exception as exc:  # unexpected failure -> 500, still logged
        logger.exception("Colorization failed")
        status_code = 500
        summary = {"status": "error", "output_format": None, "message": "Internal server error"}
        error = HTTPException(status_code=500, detail="Internal server error")

    total_ms = (time.perf_counter() - start) * 1000
    await db.log_request(
        endpoint=endpoint, method=request.method, client_ip=get_client_ip(request),
        request_metadata=meta, response_summary=summary,
        status_code=status_code, response_time_ms=total_ms,
    )
    if error:
        raise error
    return result


@app.post("/api/v1/colorize")
async def colorize(request: Request, file: UploadFile = File(...)):
    """Return the colourised image as a binary JPEG (previewable in Postman).

    Why: the primary endpoint; metadata is exposed through custom headers so
    the body can stay a pure image stream.
    """
    jpeg, w, h, ms, _ = await process_upload(request, file, "/api/v1/colorize")
    return Response(
        content=jpeg, media_type="image/jpeg",
        headers={"X-Processing-Time-Ms": f"{ms:.2f}", "X-Original-Resolution": f"{w}x{h}",
                 "Content-Disposition": 'inline; filename="colorized.jpg"'},
    )


@app.post("/api/v1/colorize/base64")
async def colorize_base64(request: Request, file: UploadFile = File(...)):
    """Return a JSON payload with the Base64 data-URI of the colourised image.

    Why: convenient for frontends that want to drop the result straight into
    an <img src> without handling binary responses.
    """
    jpeg, w, h, ms, name = await process_upload(request, file, "/api/v1/colorize/base64")
    b64 = base64.b64encode(jpeg).decode("ascii")
    return JSONResponse({
        "status": "success",
        "filename": name,
        "original_dimensions": {"width": w, "height": h},
        "colorized_image_base64": f"data:image/jpeg;base64,{b64}",
        "processing_time_ms": round(ms, 2),
    })


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": app.state.colorizer.model is not None}
