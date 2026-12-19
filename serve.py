"""Run the Inkling OpenAI-compatible server."""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--model-path",
        default=os.environ.get("INKLING_MODEL_PATH"),
        help="Path to the Inkling model directory",
    )
    args = parser.parse_args()

    if args.model_path:
        os.environ["INKLING_MODEL_PATH"] = os.path.abspath(args.model_path)

    uvicorn.run(
        "inkling_openai_server:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
