"""Reproduce Member 6 XAI checks and optionally launch the dashboard."""

from __future__ import annotations

import argparse
import importlib.metadata
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PACKAGES = (
    "streamlit",
    "shap",
    "torch",
    "stable-baselines3",
    "sb3-contrib",
)


def check_packages() -> bool:
    print("\n===== MEMBER 6 PACKAGE CHECK =====")
    all_found = True

    for package in REQUIRED_PACKAGES:
        try:
            version = importlib.metadata.version(package)
            print(f"[OK] {package}: {version}")
        except importlib.metadata.PackageNotFoundError:
            print(f"[MISSING] {package}")
            all_found = False

    return all_found


def run_tests() -> bool:
    print("\n===== MEMBER 6 TEST SUITE =====")

    command = [
        sys.executable,
        "-m",
        "pytest",
        "tests/m6",
        "-q",
        "-s",
        "--confcutdir=tests/m6",
    ]

    result = subprocess.run(command, cwd=ROOT)
    return result.returncode == 0


def launch_dashboard(host: str, port: int) -> None:
    print("\n===== LAUNCHING MEMBER 6 DASHBOARD =====")
    print(f"URL: http://{host}:{port}")

    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app/streamlit_app.py",
        "--server.address",
        host,
        "--server.port",
        str(port),
    ]

    subprocess.run(command, cwd=ROOT, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Member 6 XAI tests and launch the dashboard."
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        help="Launch the Streamlit dashboard after successful tests.",
    )
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    print("Member 6 - XAI Reproducibility")
    print(f"Project root: {ROOT}")

    if not check_packages():
        print("\nSome required packages are missing.")
        return 1

    if not run_tests():
        print("\nMember 6 tests failed.")
        return 1

    print("\n[PASS] Member 6 package and test checks completed.")

    if args.dashboard:
        launch_dashboard(args.host, args.port)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
