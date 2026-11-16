"""
Production entrypoint for Drug-Drug Interaction Service.
Compatible with standard WSGI servers (Gunicorn, Waitress, uWSGI).
"""
import sys
import os
from pathlib import Path

# Ensure root directory is on PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.api.app_factory import create_app
from src.config.config import HOST, PORT, DEBUG

app = create_app()

if __name__ == '__main__':
    print(f"Starting DDI Checker Server on http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=DEBUG)
