"""Autonomous demo script for SAM.
This script performs the following steps directly in the SAM environment:
1. Ensure a workspace directory exists under the Antigravity scratch area.
2. Create a simple Python script `hello.py` that prints a greeting.
3. Launch VS Code opening `hello.py`.
4. Install `pygame` if not already present.
5. Create a tiny pygame demo `game.py` and run it.
6. (Optionally) launch Blender.
The script is intended to be executed with `python autonomous_demo.py` from the SAM root.
"""
import os, subprocess, sys, time, shutil

# 1. Workspace path
workspace_root = os.path.expanduser(r"C:\Users\PARTH\.gemini\antigravity\scratch\jarvis_workspace")
src_dir = os.path.join(workspace_root, "src")
os.makedirs(src_dir, exist_ok=True)

# Helper to run a command and wait
def run_cmd(cmd, shell=False):
    print(f"Executing: {cmd}")
    try:
        result = subprocess.run(cmd, shell=shell, check=True, capture_output=True, text=True)
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"Command failed with code {e.returncode}", file=sys.stderr)
        print(e.stdout)
        print(e.stderr, file=sys.stderr)

# 2. Create hello.py
hello_path = os.path.join(src_dir, "hello.py")
with open(hello_path, "w", encoding="utf-8") as f:
    f.write("print('Hello from SAM autonomous mode!')\n")
print(f"Created {hello_path}")

# 3. Launch VS Code opening the file (if `code` CLI is available)
code_cmd = shutil.which('code')
if code_cmd:
    run_cmd([code_cmd, hello_path])
else:
    print('VS Code command-line tool not found (code). Skipping VS Code launch.')

# 4. Ensure pygame is installed
try:
    import pygame
except ImportError:
    print('pygame not found, installing via pip...')
    run_cmd([sys.executable, '-m', 'pip', 'install', '--user', 'pygame'])
    import pygame

# 5. Create a simple pygame demo
game_path = os.path.join(src_dir, "game.py")
with open(game_path, "w", encoding="utf-8") as f:
    f.write('''
import pygame, sys
pygame.init()
size = (400, 200)
screen = pygame.display.set_mode(size)
pygame.display.set_caption('SAM Demo')
font = pygame.font.SysFont(None, 36)
text = font.render('SAM says hi', True, (255, 255, 255))
clock = pygame.time.Clock()
start = pygame.time.get_ticks()
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()
    screen.fill((0, 0, 128))
    screen.blit(text, (50, 80))
    pygame.display.flip()
    if pygame.time.get_ticks() - start > 5000:  # run for 5 seconds
        break
    clock.tick(30)
pygame.quit()
''')
print(f"Created {game_path}")

# 6. Run the pygame demo
run_cmd([sys.executable, game_path])

# 7. (Optional) launch Blender if installed
blender_path = shutil.which('blender')
if blender_path:
    print('Launching Blender...')
    run_cmd([blender_path])
else:
    print('Blender not found in PATH. Skipping.')

print('Autonomous demo completed.')
