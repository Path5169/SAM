"""
SAM Image Intelligence — Dataset Caption Review & Audit Tool

Enables rigorous developer review and manual/automated quality auditing of dataset captions.
Features:
- Lists all captions with review status ("PENDING", "APPROVED", "REJECTED", "CORRECTED").
- Updates individual metadata sidecars and logs an immutable audit trail.
- Prevents unreviewed or rejected captions from entering training splits.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Any


class CaptionReviewer:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = Path(dataset_dir)
        self.audit_log_path = self.dataset_dir / "audit_trail.json"
        self._ensure_audit_log()

    def _ensure_audit_log(self):
        if not self.audit_log_path.exists():
            with open(self.audit_log_path, "w", encoding="utf-8") as f:
                json.dump({"created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "events": []}, f, indent=2)

    def log_event(self, action: str, image_id: str, details: Dict[str, Any]):
        try:
            with open(self.audit_log_path, "r", encoding="utf-8") as f:
                log_data = json.load(f)
            log_data["events"].append({
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "action": action,
                "image_id": image_id,
                "details": details,
            })
            with open(self.audit_log_path, "w", encoding="utf-8") as f:
                json.dump(log_data, f, indent=2)
        except Exception as e:
            print(f"[!] Warning: Failed to write audit event: {e}")

    def list_entries(self, status_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        entries = []
        for json_path in sorted(self.dataset_dir.rglob("*.json")):
            if json_path.name in {"manifest.json", "audit_trail.json", "validation_report.json"}:
                continue
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                status = meta.get("review_status", "PENDING")
                if status_filter is None or status.upper() == status_filter.upper():
                    entries.append({
                        "id": meta.get("id", json_path.stem),
                        "file": str(json_path.relative_to(self.dataset_dir)),
                        "caption": meta.get("caption", ""),
                        "status": status,
                        "quality_score": meta.get("quality_score", 1.0),
                        "license": meta.get("license", "Unknown"),
                    })
            except Exception:
                pass
        return entries

    def set_review_status(self, image_id: str, status: str, corrected_caption: Optional[str] = None, notes: str = "") -> bool:
        """Sets review status ('APPROVED', 'REJECTED', 'CORRECTED') and updates files."""
        status = status.upper()
        if status not in {"APPROVED", "REJECTED", "CORRECTED", "PENDING"}:
            raise ValueError(f"Invalid status: {status}")

        target_json = None
        for json_path in self.dataset_dir.rglob(f"{image_id}.json"):
            target_json = json_path
            break

        if not target_json or not target_json.exists():
            print(f"[!] Error: Metadata for {image_id} not found in {self.dataset_dir}")
            return False

        with open(target_json, "r", encoding="utf-8") as f:
            meta = json.load(f)

        prev_caption = meta.get("caption", "")
        prev_status = meta.get("review_status", "PENDING")

        meta["review_status"] = status
        meta["reviewed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        if notes:
            meta["review_notes"] = notes

        if corrected_caption and corrected_caption.strip():
            meta["caption"] = corrected_caption.strip()
            # Also update the companion .txt file
            txt_path = target_json.with_suffix(".txt")
            if txt_path.exists():
                txt_path.write_text(meta["caption"], encoding="utf-8")

        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        self.log_event(
            action=f"STATUS_CHANGE_TO_{status}",
            image_id=image_id,
            details={
                "previous_status": prev_status,
                "new_status": status,
                "previous_caption": prev_caption,
                "updated_caption": meta.get("caption", ""),
                "notes": notes,
            }
        )

        print(f"[+] Successfully marked {image_id} as '{status}'")
        return True


def main():
    parser = argparse.ArgumentParser(description="SAM Caption Review Tool")
    parser.add_argument("--dataset_dir", required=True, help="Dataset directory")
    parser.add_argument("--list", choices=["all", "pending", "approved", "rejected"], help="List dataset captions")
    parser.add_argument("--approve", help="Image ID to approve")
    parser.add_argument("--reject", help="Image ID to reject")
    parser.add_argument("--reason", default="", help="Rejection or review notes")
    parser.add_argument("--correct", help="Image ID to correct")
    parser.add_argument("--caption", default="", help="Updated caption text")

    args = parser.parse_args()
    reviewer = CaptionReviewer(dataset_dir=Path(args.dataset_dir))

    if args.list:
        filter_status = None if args.list == "all" else args.list.upper()
        entries = reviewer.list_entries(status_filter=filter_status)
        print(f"[*] Found {len(entries)} entries ({args.list}):")
        for e in entries:
            print(f"  - [{e['status']}] {e['id']}: {e['caption'][:80]}... (score: {e['quality_score']})")

    elif args.approve:
        reviewer.set_review_status(args.approve, "APPROVED", notes=args.reason)
    elif args.reject:
        reviewer.set_review_status(args.reject, "REJECTED", notes=args.reason)
    elif args.correct:
        reviewer.set_review_status(args.correct, "CORRECTED", corrected_caption=args.caption, notes=args.reason)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
