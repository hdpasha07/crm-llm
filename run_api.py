"""Launch the Local AI CRM API on its dedicated port."""

import os

import uvicorn

from app import app


if __name__ == "__main__":
    host = os.getenv("LOCAL_AI_API_HOST", "127.0.0.1")
    port = int(os.getenv("LOCAL_AI_API_PORT", "8001"))
    uvicorn.run(app, host=host, port=port)
