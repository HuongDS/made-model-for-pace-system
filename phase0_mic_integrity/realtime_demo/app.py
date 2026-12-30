"""Entrypoint for Hugging Face Spaces (Free Gradio SDK).

Runs our FastAPI + WebSocket realtime demo directly on port 7860.
"""

import os
import uvicorn

from server import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
