"""
Vercel Serverless WSGI Entrypoint for the HAR Django Web Application.
"""

import os
import sys
import traceback

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBSITE_DIR = os.path.join(BASE_DIR, "har_website")
SRC_DIR = os.path.join(BASE_DIR, "src")

for p in (WEBSITE_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "har_website.settings")

try:
    from django.core.wsgi import get_wsgi_application
    application = get_wsgi_application()
    app = application
except Exception:
    _startup_err = traceback.format_exc()

    def _error_app(environ, start_response):
        body = f"HAR Startup Error:\n{_startup_err}".encode("utf-8")
        start_response("500 Internal Server Error", [("Content-Type", "text/plain; charset=utf-8")])
        return [body]

    application = _error_app
    app = _error_app
