# FIX-002 — Stop committing runtime data and secrets

- Bug ID: BUG-022 (Critical, open)
- Files: `.gitignore`, Git index (untracking only — no history rewrite)
- Patch: **none.** See "Why no patch".

## Symptom

`data/` is not ignored and holds live credentials and databases:

| File | Contents |
|---|---|
| `data/hub_master.key` | 64-byte master key for the device hub |
| `data/vault.dpapi.json` | DPAPI-encrypted vault (bindable to this Windows user only, but still sensitive) |
| `data/google_oauth_client.json` | OAuth client config |
| `data/memory.db`, `sessions.db`, `tasks.db`, `curation.db` | personal data and conversation history |
| `data/sessions.json`, `notifications.json`, `intelligence_feed.json` | conversation and inbox content |

The current `.gitignore` has a section "Logs and runtime data" that ignores
`data/logs/` and `*.log` only. The database/key files are not covered.

Previous audit chunks recorded that these files are tracked and pushed to
`https://github.com/Path5169/SAM.git`. This chunk did not run `git ls-files`
(no index reads required) and did not verify the remote's visibility.

## Why no patch

`.gitignore` has CRLF line endings, so a hand-written diff would be fragile.
The change is three lines; apply it directly.

## Exact change (for you to apply)

1. Append to `.gitignore`:

```
# Runtime data: credentials, vault, databases, session state
data/
```

2. Untrack the files already in the index (this changes the index, not history):

```bash
git rm -r --cached data
```

3. Commit the ignore rule and the removals together, so the next commit stops
   tracking the data. **This does not remove the files from earlier commits.**
   Anything ever pushed must be treated as leaked.

4. Rotate the exposed secrets:
   - new `hub_master.key`;
   - re-encrypt the vault with the new key;
   - revoke and re-issue the Google OAuth client secret;
   - assume conversation and mail data in `memory.db`/`sessions.db` is public.

5. Optional, only if you accept a history rewrite: use `git filter-repo` on a
   fresh clone. That is destructive and is **outside this audit's scope**.

## Verify

```bash
git status --porcelain data        # should show nothing after the untrack step
git check-ignore -v data/memory.db # should report .gitignore:NN:data/
```

## Risk

`git rm --cached` is safe for the working tree (files stay on disk), but run it
only after a backup copy of `data/` exists. Nothing was run by this audit.
