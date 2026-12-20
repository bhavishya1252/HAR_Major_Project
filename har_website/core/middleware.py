import os
import threading
from django.core.management import call_command
from django.db import connection

_INIT_LOCK = threading.Lock()
_DB_READY = False


class VercelAutoMigrateMiddleware:
    """Run migrations once per cold start on Vercel serverless environments."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if os.environ.get("VERCEL") and not _DB_READY:
            self._ensure_migrated()
        return self.get_response(request)

    @staticmethod
    def _ensure_migrated():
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
            except Exception as exc:
                print("Auto-migrate warning:", exc)
            _DB_READY = True
