"""Check whether SAM's configured TCP port is available without killing processes."""
import socket
import sys


def main(port: int) -> int:
    if not 1 <= port <= 65535:
        print(f"Invalid TCP port: {port}")
        return 2
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            print(f"Cannot bind localhost:{port}: {exc}")
            return 1
    print(f"Localhost port {port} is available.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 8899))
