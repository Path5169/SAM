"""Draft-only check of SAM's connected mailbox. Sends nothing."""
import asyncio
import os
import sys
from pathlib import Path

os.environ["SAM_DATA_DIR"] = str(Path(os.environ["LOCALAPPDATA"]) / "SAM")  # same data as SAM.exe
sys.path.insert(0, ".")

from config.sam_config import sam_mailbox_address
from integrations.manager import IntegrationManager


async def main() -> None:
    result = await IntegrationManager().create_sam_mail_draft(
        to=sam_mailbox_address(), subject="SAM draft check", body="Test draft. Safe to delete.")
    print({k: result.get(k) for k in ("state", "verified", "error")})


asyncio.run(main())
