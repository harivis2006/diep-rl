"""Start the diep-rl web app: training monitor + game viewer.

    make serve                 # or: PYTHONPATH=python:. python -m app --port 8000
    open http://localhost:8000
"""
import argparse

import uvicorn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only on a trusted network")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--runs", default="runs", help="directory holding training runs")
    args = ap.parse_args()
    from . import server
    server.configure(args.runs)
    print(f"diep-rl monitor: http://{args.host}:{args.port}")
    uvicorn.run(server.app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
