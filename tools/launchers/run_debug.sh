#!/bin/bash
cd "$(dirname "$0")/../.."
# Start SAM backend in the background
python3 sam.py --headless &
BACKEND_PID=$!

# Wait for backend to start
sleep 5

# Start the Debug UI
python3 tools/ui/debug_ui.py

# Kill backend on exit
kill $BACKEND_PID
