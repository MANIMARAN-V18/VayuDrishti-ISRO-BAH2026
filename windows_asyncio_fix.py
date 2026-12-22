# Workaround (Windows only): ignore ConnectionResetError (WinError
# 10054) during asyncio socket teardown when a browser tab closes.
# Seen with Python 3.14 on Windows. Safe to remove if not needed.

import sys

if sys.platform == "win32":
    try:
        import asyncio.proactor_events

        _orig_call_connection_lost = asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost

        def _safe_call_connection_lost(self, exc):
            try:
                _orig_call_connection_lost(self, exc)
            except (ConnectionResetError, OSError):
                pass

        asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost = _safe_call_connection_lost
    except Exception:
        pass
