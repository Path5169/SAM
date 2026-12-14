"""
Test Playground HTTP API & FLUX Generation via Gradio Client
"""
import sys
import json
import time
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gradio_client import Client

REPORT_FILE = REPO_ROOT / "experiments" / "image_generation" / "reports" / "FLUX_PLAYGROUND_AUDIT.json"
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


def main():
    print("[*] Connecting to Gradio Client at http://127.0.0.1:7860/...")
    client = Client("http://127.0.0.1:7860/")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "server_url": "http://127.0.0.1:7860/",
        "tests": []
    }

    # 1. Hardware Status
    print("[*] Testing /get_hardware_status...")
    hw = client.predict(api_name="/get_hardware_status")
    print(f"    Hardware status: {hw}")
    report["tests"].append({
        "name": "get_hardware_status",
        "result": hw,
        "status": "PASS"
    })

    # 2. Architecture Change Reconfiguration
    print("[*] Testing /on_model_arch_change for FLUX...")
    arch_flux = "FLUX.1 [schnell] (12B Flow Transformer, SOTA Precision ~60s, 768-1024px)"
    reconfig = client.predict(arch=arch_flux, api_name="/on_model_arch_change")
    print(f"    Reconfigured outputs: {reconfig}")

    def get_val(item):
        return item.get("value") if isinstance(item, dict) else item

    arch_pass = (
        get_val(reconfig[0]) == "768x768 (FLUX 1:1 Fast)"
        and get_val(reconfig[1]) == 4
        and get_val(reconfig[2]) == 0.0
    )

    report["tests"].append({
        "name": "on_model_arch_change_flux",
        "result": str(reconfig),
        "status": "PASS" if arch_pass else "FAIL"
    })

    # 3. Generate Single Image via FLUX
    print("[*] Testing /generate_single_image with FLUX.1 [schnell]...")
    prompt = "an elegant crystal prism reflecting a rainbow beam across obsidian floor, photorealistic, 8k"
    t0 = time.perf_counter()
    gen_result = client.predict(
        prompt=prompt,
        negative_prompt="",
        model_arch=arch_flux,
        selected_adapter_name="None (Base Stable Diffusion 1.5)",
        enable_adapter=False,
        adapter_scale=0.0,
        enable_preprocessing=True,
        enable_director=True,
        director_mode="Heuristic (Instant <5ms)",
        director_style="Auto-Detect",
        enable_hires=False,
        hires_denoise=0.4,
        resolution_str="768x768 (FLUX 1:1 Fast)",
        steps=4,
        cfg=0.0,
        seed_input=777,
        random_seed=False,
        api_name="/generate_single_image"
    )
    duration = time.perf_counter() - t0
    print(f"[+] Generation call returned in {duration:.2f}s!")

    # gen_result is a tuple: (generated_output, telemetry, status_msg, saved_path)
    img_filepath = gen_result[0]
    telemetry = gen_result[1]
    status_msg = gen_result[2]
    saved_path = gen_result[3]

    print(f"    Status msg: {status_msg}")
    print(f"    Saved path: {saved_path}")

    # Verify generated image
    img = Image.open(saved_path)
    img.verify()
    img = Image.open(saved_path)
    w, h = img.size
    print(f"    Image verified: format={img.format}, size=({w}, {h}), mode={img.mode}")

    report["tests"].append({
        "name": "generate_single_image_flux",
        "prompt": prompt,
        "seed": 777,
        "steps": 4,
        "guidance_scale": 0.0,
        "dimensions": f"{w}x{h}",
        "duration_seconds": round(duration, 2),
        "telemetry": telemetry,
        "status_message": status_msg,
        "saved_path": saved_path,
        "image_format": img.format,
        "status": "PASS" if w == 768 and h == 768 and img.format == "PNG" else "FAIL"
    })

    all_passed = all(t.get("status") == "PASS" for t in report["tests"])
    report["verdict"] = "VERIFIED" if all_passed else "FAILED"
    print(f"\n>>> PLAYGROUND AUDIT VERDICT: {report['verdict']} <<<")

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[+] Saved playground audit to: {REPORT_FILE.resolve()}")


if __name__ == "__main__":
    main()
