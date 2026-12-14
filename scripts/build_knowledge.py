"""
scripts/build_knowledge.py

Downloads and embeds world knowledge into SAM's semantic memory.
Run this ONCE: takes 10-30 min depending on CPU.
After this, SAM knows millions of facts with no internet, no LLM.

Sources included:
  - Wikipedia abstracts (~6M articles, English)
  - ConceptNet assertions (common sense reasoning)
  - A curated SAM starter pack (personality, self-knowledge, key facts)

Usage:
    python scripts/build_knowledge.py                     # full build
    python scripts/build_knowledge.py --source starter   # just SAM starter (instant)
    python scripts/build_knowledge.py --source wiki      # Wikipedia only
    python scripts/build_knowledge.py --source concepts  # ConceptNet only
    python scripts/build_knowledge.py --limit 100000     # first 100k chunks (fast test)
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import urllib.request
from pathlib import Path

# Config

DATA_DIR   = Path("data/knowledge")
JSONL_FILE = DATA_DIR / "sam_world_knowledge.jsonl"

WIKI_URL = (
    "https://dumps.wikimedia.org/enwiki/latest/"
    "enwiki-latest-abstract.xml.gz"
)

CONCEPTNET_URL = (
    "https://s3.amazonaws.com/conceptnet/downloads/2019/edges/"
    "conceptnet-assertions-5.7.0.csv.gz"
)


# SAM starter knowledge (hardcoded, no download needed)

SAM_STARTER = [
    # Self-knowledge
    {"id": "sam_001", "text": "I am SAM, a mind built from structured knowledge and semantic memory. I reason from what I know, not from text generation.", "source": "sam_identity", "topic": "sam"},
    {"id": "sam_002", "text": "I do not use a large language model. My intelligence comes from semantic search over embedded world knowledge.", "source": "sam_identity", "topic": "sam"},
    {"id": "sam_003", "text": "I can remember things users tell me and retrieve them later using semantic search.", "source": "sam_identity", "topic": "sam"},
    {"id": "sam_004", "text": "I run entirely on the local device. No API calls, no internet required after setup.", "source": "sam_identity", "topic": "sam"},

    # Science
    {"id": "sci_001", "text": "The speed of light in a vacuum is approximately 299,792,458 metres per second, or about 186,000 miles per second.", "source": "science", "topic": "physics"},
    {"id": "sci_002", "text": "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce oxygen and energy in the form of glucose.", "source": "science", "topic": "biology"},
    {"id": "sci_003", "text": "DNA, or deoxyribonucleic acid, is the hereditary material in humans and almost all other applications that carries genetic instructions for growth, functioning, and reproduction.", "source": "science", "topic": "biology"},
    {"id": "sci_004", "text": "The Big Bang theory is the prevailing cosmological model explaining the existence of the observable universe. It describes the universe expanding from an initial high-density state approximately 13.8 billion years ago.", "source": "science", "topic": "cosmology"},
    {"id": "sci_005", "text": "Gravity is a fundamental force that attracts objects with mass toward each other. On Earth, gravity gives weight to physical objects and causes objects to fall toward the ground when dropped.", "source": "science", "topic": "physics"},
    {"id": "sci_006", "text": "Water is a chemical compound with the formula H2O. It covers about 71% of Earth's surface and is essential to all known life.", "source": "science", "topic": "chemistry"},
    {"id": "sci_007", "text": "The human brain contains approximately 86 billion neurons and is the most complex component in the body, responsible for thought, memory, emotion, touch, motor skills, and all body processes.", "source": "science", "topic": "neuroscience"},
    {"id": "sci_008", "text": "Einstein's theory of relativity comprises special relativity and general relativity. Special relativity states that the laws of physics are the same for all non-accelerating observers, and the speed of light is constant.", "source": "science", "topic": "physics"},

    # Geography
    {"id": "geo_001", "text": "Paris is the capital and most populous city of France. It is known as the City of Light and is home to the Eiffel Tower, the Louvre, and Notre-Dame Cathedral.", "source": "geography", "topic": "france"},
    {"id": "geo_002", "text": "The Amazon River in South America is the world's largest river by discharge volume of water, draining into the Atlantic Ocean.", "source": "geography", "topic": "rivers"},
    {"id": "geo_003", "text": "Mount Everest is Earth's highest mountain above sea level, located in the Himalayas on the border between Nepal and Tibet. Its summit is 8,848.86 metres above sea level.", "source": "geography", "topic": "mountains"},
    {"id": "geo_004", "text": "Australia is both a country and a continent. Its capital is Canberra, though its largest city is Sydney. Australia is home to unique wildlife including kangaroos and koalas.", "source": "geography", "topic": "australia"},
    {"id": "geo_005", "text": "The Sahara is the world's largest hot desert, covering much of North Africa. It spans about 9.2 million square kilometres.", "source": "geography", "topic": "deserts"},

    # History
    {"id": "his_001", "text": "World War II was a global conflict that lasted from 1939 to 1945. It involved most of the world's nations and resulted in an estimated 70-85 million fatalities.", "source": "history", "topic": "world_war_2"},
    {"id": "his_002", "text": "The Renaissance was a period of European cultural and artistic rebirth that began in Italy in the 14th century and spread across Europe through the 17th century.", "source": "history", "topic": "renaissance"},
    {"id": "his_003", "text": "The Internet was developed from ARPANET in the late 1960s. The World Wide Web was invented by Tim Berners-Lee in 1989, making the internet accessible to the general public.", "source": "history", "topic": "technology"},

    # Mathematics
    {"id": "math_001", "text": "Pi (π) is the ratio of a circle's circumference to its diameter. It is an irrational number approximately equal to 3.14159265358979.", "source": "mathematics", "topic": "constants"},
    {"id": "math_002", "text": "The Pythagorean theorem states that in a right-angled triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a² + b² = c².", "source": "mathematics", "topic": "geometry"},
    {"id": "math_003", "text": "Prime numbers are natural numbers greater than 1 that have no divisors other than 1 and themselves. The first few primes are 2, 3, 5, 7, 11, 13, 17, 19, 23.", "source": "mathematics", "topic": "number_theory"},

    # Technology & AI
    {"id": "tech_001", "text": "Artificial intelligence is the simulation of human intelligence processes by computer systems, including learning, reasoning, and self-correction.", "source": "technology", "topic": "ai"},
    {"id": "tech_002", "text": "Machine learning is a type of AI that allows systems to learn and improve from experience without being explicitly programmed. It focuses on developing programs that can access data and learn from it.", "source": "technology", "topic": "ai"},
    {"id": "tech_003", "text": "A neural network is a series of algorithms that attempts to recognize underlying relationships in data through a process that mimics the way the human brain operates.", "source": "technology", "topic": "ai"},

    # Common sense (ConceptNet style)
    {"id": "cs_001", "text": "Fire is hot and can cause burns. You should not touch fire with bare skin.", "source": "common_sense", "topic": "safety"},
    {"id": "cs_002", "text": "Sleep is essential for human health. Most adults need 7 to 9 hours of sleep per night.", "source": "common_sense", "topic": "health"},
    {"id": "cs_003", "text": "Reading books helps improve vocabulary, focus, knowledge, and empathy.", "source": "common_sense", "topic": "education"},
    {"id": "cs_004", "text": "Exercise has numerous health benefits including improving mood, reducing risk of disease, and increasing energy levels.", "source": "common_sense", "topic": "health"},
]


# Builders

def build_starter(out_file: Path) -> int:
    """Write the SAM starter knowledge pack."""
    count = 0
    with open(out_file, "a") as f:
        for chunk in SAM_STARTER:
            f.write(json.dumps(chunk) + "\n")
            count += 1
    print(f"[build] Wrote {count} SAM starter chunks.")
    return count


def build_wikipedia(out_file: Path, limit: int | None = None) -> int:
    """
    Parses Wikipedia XML abstracts and writes chunks.
    Downloads ~800MB compressed → ~4GB uncompressed.
    """
    import xml.etree.ElementTree as ET

    raw_file = DATA_DIR / "enwiki-latest-abstract.xml.gz"
    if not raw_file.exists():
        print("[build] Downloading Wikipedia abstracts (~800MB)...")
        def progress(count, block_size, total_size):
            if total_size > 0:
                pct = min(100, int(count * block_size * 100 / total_size))
                sys.stdout.write(f"\r  Downloading: {pct}%")
                sys.stdout.flush()
        urllib.request.urlretrieve(WIKI_URL, raw_file, reporthook=progress)
        print()

    print("[build] Parsing Wikipedia abstracts...")
    count = 0

    with gzip.open(raw_file, "rb") as gz, open(out_file, "a") as out:
        for event, elem in ET.iterparse(gz, events=("end",)):
            if elem.tag != "doc":
                continue

            title    = (elem.findtext("title") or "").replace("Wikipedia: ", "").strip()
            abstract = (elem.findtext("abstract") or "").strip()
            url      = (elem.findtext("url") or "")
            elem.clear()

            if not abstract or len(abstract) < 30:
                continue

            chunk = {
                "id":     f"wiki_{count}",
                "text":   f"{title}: {abstract}",
                "source": "wikipedia",
                "topic":  title.lower().replace(" ", "_"),
                "url":    url,
            }
            out.write(json.dumps(chunk) + "\n")
            count += 1

            if count % 100_000 == 0:
                print(f"  {count:,} Wikipedia articles processed...")

            if limit and count >= limit:
                break

    print(f"[build] Wrote {count:,} Wikipedia chunks.")
    return count


def build_conceptnet(out_file: Path, limit: int | None = None) -> int:
    """
    Parses ConceptNet assertions and writes natural language sentences.
    Uses English assertions only.
    """
    raw_file = DATA_DIR / "conceptnet-assertions.csv.gz"
    if not raw_file.exists():
        print("[build] Downloading ConceptNet (~1.5GB)...")
        def progress(count, block_size, total_size):
            if total_size > 0:
                pct = min(100, int(count * block_size * 100 / total_size))
                sys.stdout.write(f"\r  Downloading: {pct}%")
                sys.stdout.flush()
        urllib.request.urlretrieve(CONCEPTNET_URL, raw_file, reporthook=progress)
        print()

    print("[build] Parsing ConceptNet assertions...")
    count = 0

    def _to_natural(relation: str, subject: str, obj: str) -> str | None:
        """Convert a ConceptNet triple to a natural language sentence."""
        templates = {
            "IsA":          f"{subject} is a type of {obj}.",
            "UsedFor":      f"{subject} is used for {obj}.",
            "CapableOf":    f"{subject} can {obj}.",
            "HasProperty":  f"{subject} is {obj}.",
            "PartOf":       f"{subject} is part of {obj}.",
            "AtLocation":   f"{subject} is typically found at {obj}.",
            "Causes":       f"{subject} can cause {obj}.",
            "CausesDesire": f"{subject} makes people want to {obj}.",
            "HasA":         f"{subject} has {obj}.",
            "MadeOf":       f"{subject} is made of {obj}.",
            "MotivatedByGoal": f"People {subject} because they want to {obj}.",
        }
        return templates.get(relation)

    with gzip.open(raw_file, "rt") as gz, open(out_file, "a") as out:
        for line in gz:
            parts = line.strip().split("\t")
            if len(parts) < 4:
                continue

            edge = json.loads(parts[4]) if len(parts) >= 5 else {}
            if edge.get("dataset", "").startswith("/d/wiktionary/en"):
                continue

            # English only
            rel_uri = parts[1]
            sub_uri = parts[2]
            obj_uri = parts[3]

            if "/en/" not in sub_uri or "/en/" not in obj_uri:
                continue

            relation = rel_uri.split("/")[-1]
            subject  = sub_uri.split("/en/")[-1].replace("_", " ")
            obj      = obj_uri.split("/en/")[-1].replace("_", " ")

            text = _to_natural(relation, subject, obj)
            if not text:
                continue

            chunk = {
                "id":     f"cn_{count}",
                "text":   text,
                "source": "conceptnet",
                "topic":  subject.lower().replace(" ", "_"),
            }
            out.write(json.dumps(chunk) + "\n")
            count += 1

            if count % 100_000 == 0:
                print(f"  {count:,} ConceptNet assertions processed...")

            if limit and count >= limit:
                break

    print(f"[build] Wrote {count:,} ConceptNet chunks.")
    return count


# Main

def main():
    parser = argparse.ArgumentParser(description="Build SAM's world knowledge base")
    parser.add_argument("--source", choices=["all", "starter", "wiki", "concepts"],
                        default="all", help="Which sources to include")
    parser.add_argument("--limit", type=int, default=None,
                        help="Max chunks per source (for testing)")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if JSONL_FILE.exists():
        JSONL_FILE.unlink()   # start fresh

    total = 0

    if args.source in ("all", "starter"):
        total += build_starter(JSONL_FILE)

    if args.source in ("all", "wiki"):
        total += build_wikipedia(JSONL_FILE, limit=args.limit)

    if args.source in ("all", "concepts"):
        total += build_conceptnet(JSONL_FILE, limit=args.limit)

    print(f"\n[build] Total chunks written: {total:,}")
    print("[build] Now building FAISS index (this takes a while)...")

    # Build the embedding index
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from brain.knowledge.semantic_memory import SemanticMemory
    mem = SemanticMemory(str(DATA_DIR))
    mem.build_from_jsonl(str(JSONL_FILE))

    print(f"""
─────────────────────────────────────────────────────
 SAM's knowledge base is ready.
 {total:,} facts embedded and indexed.

 Wire it in brain.py:

     from brain.knowledge.semantic_memory import SemanticMemory
     from brain.executive.planner import Planner

     semantic_mem = SemanticMemory("data/knowledge")
     planner = Planner(
         llm_caller=None,           # no LLM needed
         identity_context=identity,
         semantic_memory=semantic_mem,
         conversation_memory=working_memory,
     )
─────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
