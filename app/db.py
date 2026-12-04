import logging
from datetime import datetime, timezone

from motor.motor_asyncio import AsyncIOMotorClient

from app import config

log = logging.getLogger("colorizer.db")
_client = None


def get_collection():
    global _client
    if _client is None:
        _client = AsyncIOMotorClient(config.MONGO_URI, serverSelectionTimeoutMS=3000)
    return _client[config.MONGO_DB][config.MONGO_COLLECTION]


async def log_request(*, endpoint, method, client_ip, request_metadata,
                      response_summary, status_code, response_time_ms) -> None:
    
    doc = {
        "endpoint": endpoint,
        "method": method,
        "client_ip": client_ip,
        "request_metadata": request_metadata,
        "response_summary": response_summary,
        "status_code": status_code,
        "response_time_ms": round(float(response_time_ms), 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),  # ISO-8601, UTC
    }
    try:
        await get_collection().insert_one(doc)
    except Exception as exc:
        log.error("Failed to write api_logs entry: %s", exc)


async def close_client() -> None:
    """Close the Mongo client on shutdown to release connections cleanly."""
    global _client
    if _client is not None:
        _client.close()
        _client = None
