#!/bin/bash
cd "$(dirname "$0")/../.."
# SAM Debug Console Launcher (Flet 0.85.3)
# Starts SAM backend and the debug UI together

set -e

echo "═══════════════════════════════════════════════════════════"
echo "  SAM Debug Console (Flet 0.85.3)"
echo "═══════════════════════════════════════════════════════════"
echo ""

# Check dependencies
echo "Checking dependencies..."
python3 -c "import flet; print(f'✓ Flet {flet.__version__}')" || {
    echo "✗ Flet not installed. Installing..."
    pip install "flet==0.85.3"
}

python3 -c "import websockets; print('✓ websockets installed')" || {
    echo "✗ websockets not installed. Installing..."
    pip install websockets
}

echo ""
echo "Starting SAM backend in background..."
python3 sam.py --headless &
BACKEND_PID=$!
echo "  Backend PID: $BACKEND_PID"

# Wait for backend to initialize
echo "Waiting for backend to initialize (5 seconds)..."
sleep 5

echo ""
echo "Starting Debug UI..."
python3 tools/ui/debug_ui.py

# Cleanup
echo ""
echo "Shutting down backend..."
kill $BACKEND_PID 2>/dev/null || true
wait $BACKEND_PID 2>/dev/null || true

echo "Done."
