"""
Vercel Serverless WSGI Entrypoint for the HAR Django Web Application.
"""

import os
import sys
import threading

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEBSITE_DIR = os.path.join(BASE_DIR, "har_website")
SRC_DIR = os.path.join(BASE_DIR, "src")

for p in (WEBSITE_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "har_website.settings")

from django.core.wsgi import get_wsgi_application
from django.core.management import call_command
from django.db import connection

application = get_wsgi_application()

_INIT_LOCK = threading.Lock()
_DB_READY = False


def _ensure_database_migrated():
    global _DB_READY
    if _DB_READY:
        return
    with _INIT_LOCK:
        if _DB_READY:
            return
        try:
            tables = connection.introspection.table_names()
            if "core_activityprediction" not in tables or "auth_user" not in tables:
                call_command("migrate", "--noinput", verbosity=0)
        except Exception:
            try:
                call_command("migrate", "--noinput", verbosity=0)
            except Exception as exc:
                print("Auto-migrate warning:", exc)
        _DB_READY = True


def app(environ, start_response):
    _ensure_database_migrated()
    return application(environ, start_response)
