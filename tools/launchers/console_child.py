"""Run a SAM component in its own Windows console and mirror output to a log."""
import subprocess
import sys
from pathlib import Path


def main():
    label, log_name, *command = sys.argv[1:]
    log_path = Path(__file__).resolve().parents[2] / 'data' / 'logs' / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f'{label} | log: {log_path}', flush=True)
    with log_path.open('w', encoding='utf-8') as log:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for raw in process.stdout:
            line = raw.decode('utf-8', errors='replace')
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        code = process.wait()
    if code:
        print(f'\n{label} exited with code {code}. See launcher for recovery.', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
