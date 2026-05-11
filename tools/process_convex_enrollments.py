from __future__ import annotations

import argparse
import os
import time

from smartcampus.hosted_enrollment import HostedEnrollmentPuller
from smartcampus.runtime import SmartCampusRuntime


def main() -> None:
    parser = argparse.ArgumentParser(description="Process hosted Convex/R2 student enrollment sessions into the local SmartCampus registry.")
    parser.add_argument("--convex-url", default=os.getenv("CONVEX_URL") or os.getenv("VITE_CONVEX_URL"), help="Convex deployment URL, e.g. https://name.convex.cloud")
    parser.add_argument("--worker-token", default=os.getenv("MODEL_WORKER_TOKEN"), help="Token matching Convex MODEL_WORKER_TOKEN")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="Polling interval for uploaded sessions")
    parser.add_argument("--limit", type=int, default=3, help="Maximum uploaded sessions to process per poll")
    parser.add_argument("--once", action="store_true", help="Process currently uploaded sessions and exit")
    args = parser.parse_args()

    if not args.convex_url:
        raise SystemExit("Set CONVEX_URL or VITE_CONVEX_URL to your Convex deployment URL.")

    runtime = SmartCampusRuntime()
    puller = HostedEnrollmentPuller(
        runtime=runtime,
        convex_url=args.convex_url,
        worker_token=args.worker_token,
        poll_seconds=args.poll_seconds,
        limit=args.limit,
    )

    if args.once:
        print(f"[convex-enrollment] connected to {args.convex_url}")
        puller.poll_once()
        return

    puller.start()
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        puller.stop()


if __name__ == "__main__":
    main()
