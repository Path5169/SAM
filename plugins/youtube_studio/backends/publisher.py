from __future__ import annotations

from pathlib import Path


class YouTubePublisher:
    """Official YouTube Data API v3 adapter.

    The Google client is optional so SAM can run without publishing dependencies. A
    caller must supply an OAuth credential/token compatible with the Google API client.
    """

    def __init__(self, credentials_file: str | Path | None = None, token_file: str | Path | None = None):
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload
        except ImportError as exc:
            raise RuntimeError("YouTube publishing requires google-api-python-client, google-auth-oauthlib and google-auth-httplib2") from exc
        self._Request = Request
        self._Credentials = Credentials
        self._Flow = InstalledAppFlow
        self._build = build
        self._MediaFileUpload = MediaFileUpload
        self.credentials_file = Path(credentials_file) if credentials_file else None
        self.token_file = Path(token_file) if token_file else None

    def _service(self):
        scopes = ["https://www.googleapis.com/auth/youtube.upload"]
        creds = None
        if self.token_file and self.token_file.exists():
            creds = self._Credentials.from_authorized_user_file(str(self.token_file), scopes)
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(self._Request())
        if not creds or not creds.valid:
            if not self.credentials_file:
                raise RuntimeError("YouTube OAuth credentials_file is required for first authorization")
            flow = self._Flow.from_client_secrets_file(str(self.credentials_file), scopes)
            creds = flow.run_local_server(port=0)
            if self.token_file:
                self.token_file.parent.mkdir(parents=True, exist_ok=True)
                self.token_file.write_text(creds.to_json(), encoding="utf-8")
        return self._build("youtube", "v3", credentials=creds)

    def upload(self, *, video_path: Path, title: str, description: str, tags: list[str] | tuple[str, ...] = (), visibility: str = "private", category_id: str = "22") -> dict:
        service = self._service()
        body = {"snippet": {"title": title, "description": description, "tags": list(tags), "categoryId": category_id},
                "status": {"privacyStatus": visibility}}
        request = service.videos().insert(part="snippet,status", body=body,
            media_body=self._MediaFileUpload(str(video_path), chunksize=-1, resumable=True))
        response = None
        while response is None:
            _, response = request.next_chunk()
        return response

    def stats(self, video_id: str) -> dict:
        service = self._service()
        response = service.videos().list(part="statistics,snippet,status", id=video_id).execute()
        items = response.get("items", [])
        return items[0] if items else {}
