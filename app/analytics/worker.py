"""Private subprocess entry point for bounded analytics computation."""

import sys

from app.analytics.service import calculate_analytics
from app.schemas.analytics_request import AnalyticsRequestInput


def main() -> int:
    try:
        request = AnalyticsRequestInput.model_validate_json(sys.stdin.buffer.read())
        response = calculate_analytics(request)
        sys.stdout.write(response.model_dump_json())
        return 0
    except Exception:
        # Never emit exception text, request data, or a traceback.
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
