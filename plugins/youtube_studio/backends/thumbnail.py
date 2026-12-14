from __future__ import annotations

from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = ImageDraw = ImageFont = None


class ThumbnailBackend:
    """Deterministic local thumbnail generator. It creates an original image from text;
    it does not copy third-party thumbnails or claim to be an image model."""

    def generate(self, *, text: str, output_path: Path, width: int = 1280, height: int = 720) -> Path:
        if Image is None:
            raise RuntimeError("Pillow is required for the local thumbnail backend")
        text = " ".join(text.split()).strip() or "SAM VIDEO"
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (width, height), (24, 24, 30))
        draw = ImageDraw.Draw(image)
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(48, width // 14))
        except Exception:
            font = ImageFont.load_default()
        # Wrap to a readable width without relying on external assets.
        words, lines, line = text.split(), [], ""
        for word in words:
            candidate = f"{line} {word}".strip()
            if draw.textbbox((0, 0), candidate, font=font)[2] > width * 0.86 and line:
                lines.append(line); line = word
            else:
                line = candidate
        if line: lines.append(line)
        lines = lines[:4]
        line_h = int(font.size * 1.2) if hasattr(font, "size") else 70
        y = (height - line_h * len(lines)) // 2
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            x = (width - (bbox[2] - bbox[0])) // 2
            draw.text((x + 3, y + 3), line, font=font, fill=(0, 0, 0))
            draw.text((x, y), line, font=font, fill=(245, 245, 245))
            y += line_h
        image.save(output_path, format="JPEG", quality=92)
        return output_path
