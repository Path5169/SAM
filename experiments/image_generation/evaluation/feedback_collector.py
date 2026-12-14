"""
SAM Image Intelligence — Human Feedback and Qualitative Rating System

Captures and analyzes structured human evaluation data:
- Prompt Adherence (1-5)
- Composition & Spatial Accuracy (1-5)
- Photorealism & Naturalism (1-5)
- Fine Detail & Texture Fidelity (1-5)
- Lighting & Material Coherence (1-5)
- Overall Aesthetic Rating (1-5)
- Comparative Preference Ranking (Best / Runner-Up / Rejected)
- Qualitative Review Comments & Anomaly Tagging
"""

import os
import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Optional, Any


FEEDBACK_DIR = Path("experiments/image_generation/outputs/feedback")
FEEDBACK_FILE = FEEDBACK_DIR / "human_ratings.jsonl"


class SAMFeedbackCollector:
    def __init__(self, feedback_file: Optional[Path] = None):
        self.feedback_file = feedback_file or FEEDBACK_FILE
        self.feedback_file.parent.mkdir(parents=True, exist_ok=True)

    def record_rating(
        self,
        prompt: str,
        model_variant: str,
        adherence_score: int,
        composition_score: int,
        realism_score: int,
        detail_score: int,
        lighting_score: int,
        overall_score: int,
        prompt_id: Optional[str] = None,
        image_path: Optional[str] = None,
        preference_choice: Optional[str] = None,
        notes: str = "",
        reviewer: str = "Developer",
    ) -> Dict[str, Any]:
        """Appends a validated rating record to the feedback ledger."""
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "reviewer": reviewer,
            "prompt_id": prompt_id or "interactive_custom",
            "prompt": prompt,
            "model_variant": model_variant,
            "image_path": str(image_path) if image_path else None,
            "scores": {
                "adherence": max(1, min(5, int(adherence_score))),
                "composition": max(1, min(5, int(composition_score))),
                "realism": max(1, min(5, int(realism_score))),
                "detail": max(1, min(5, int(detail_score))),
                "lighting": max(1, min(5, int(lighting_score))),
                "overall": max(1, min(5, int(overall_score))),
            },
            "preference_choice": preference_choice,
            "notes": notes.strip(),
        }

        # Calculate composite score (unweighted mean)
        score_vals = list(record["scores"].values())
        record["composite_mean"] = round(sum(score_vals) / len(score_vals), 2)

        with open(self.feedback_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        return record

    def load_all_ratings(self) -> List[Dict[str, Any]]:
        if not self.feedback_file.exists():
            return []
        ratings = []
        with open(self.feedback_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        ratings.append(json.loads(line))
                    except Exception:
                        pass
        return ratings

    def get_summary(self) -> Dict[str, Any]:
        ratings = self.load_all_ratings()
        if not ratings:
            return {"total_reviews": 0, "variants": {}}

        by_variant: Dict[str, List[Dict[str, Any]]] = {}
        for r in ratings:
            variant = r.get("model_variant", "unknown")
            by_variant.setdefault(variant, []).append(r)

        variant_summaries = {}
        for var, items in by_variant.items():
            count = len(items)
            avg_adherence = sum(it["scores"]["adherence"] for it in items) / count
            avg_composition = sum(it["scores"]["composition"] for it in items) / count
            avg_realism = sum(it["scores"]["realism"] for it in items) / count
            avg_detail = sum(it["scores"]["detail"] for it in items) / count
            avg_lighting = sum(it["scores"]["lighting"] for it in items) / count
            avg_overall = sum(it["scores"]["overall"] for it in items) / count
            avg_composite = sum(it["composite_mean"] for it in items) / count

            variant_summaries[var] = {
                "sample_count": count,
                "adherence": round(avg_adherence, 2),
                "composition": round(avg_composition, 2),
                "realism": round(avg_realism, 2),
                "detail": round(avg_detail, 2),
                "lighting": round(avg_lighting, 2),
                "overall": round(avg_overall, 2),
                "composite_mean": round(avg_composite, 2),
            }

        return {
            "total_reviews": len(ratings),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "variants": variant_summaries,
        }
