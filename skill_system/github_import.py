"""Import one inert SKILL.md package from a public GitHub repository archive."""
from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .errors import SkillInstallError

MAX_ARCHIVE_BYTES = 30 * 1024 * 1024


def install_github_skill(manager, repo_url: str):
    parsed = urlparse(repo_url.strip())
    parts = [part for part in parsed.path.strip('/').split('/') if part]
    if parsed.scheme != 'https' or parsed.hostname != 'github.com' or len(parts) != 2:
        raise SkillInstallError('Use a public GitHub repository URL such as https://github.com/owner/repo')
    owner, repo = parts[0], parts[1].removesuffix('.git')
    if not all(part.replace('-', '').replace('_', '').isalnum() for part in (owner, repo)):
        raise SkillInstallError('Invalid GitHub repository name')
    url = f'https://github.com/{owner}/{repo}/archive/HEAD.zip'
    request = Request(url, headers={'User-Agent': 'SAM-Skill-Importer'})
    with urlopen(request, timeout=30) as response:
        if urlparse(response.geturl()).hostname not in {'github.com', 'codeload.github.com'}:
            raise SkillInstallError('GitHub archive redirected to an unexpected host')
        blob = response.read(MAX_ARCHIVE_BYTES + 1)
    if len(blob) > MAX_ARCHIVE_BYTES:
        raise SkillInstallError('GitHub skill archive exceeds 30 MB')
    with tempfile.TemporaryDirectory(prefix='sam_github_skill_') as directory:
        archive = Path(directory) / 'skill.zip'
        archive.write_bytes(blob)
        return manager.install_from_zip(archive)
