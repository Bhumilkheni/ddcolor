import os

from dotenv import load_dotenv

# Load .env so local development needs no exported variables.
load_dotenv()

MODEL_PATH = os.getenv("MODEL_PATH", "models/ddcolor_modelscope.pth")
DDCOLOR_REPO_PATH = os.getenv("DDCOLOR_REPO_PATH", "DDColor")
MODEL_SIZE = os.getenv("MODEL_SIZE", "large")
INPUT_SIZE = int(os.getenv("INPUT_SIZE", "224"))
DEVICE = os.getenv("DEVICE", "auto")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "colorization_db")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "api_logs")

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB hard limit from the spec
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
