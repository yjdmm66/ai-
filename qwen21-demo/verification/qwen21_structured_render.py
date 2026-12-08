"""Render provided menu lines and four named shapes as 1024 px images."""

from math import cos, pi, sin

from PIL import Image, ImageDraw, ImageFont


def render_menu(lines, font_path):
    if not 1 <= len(lines) <= 6 or any(not line.strip() or "\n" in line for line in lines):
        raise ValueError("A menu requires one to six nonempty, single-line entries")
    image = Image.new("RGB", (1024, 1024), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), 64)
    if any(draw.textlength(line, font=font) > 824 for line in lines):
        raise ValueError("A menu line exceeds the layout width")
    for i, line in enumerate(lines):
        draw.text((100, 118 + i * 130), line, fill="black", font=font, anchor="lt")
    return image


def render_quadrants(items):
    """Draw named shapes in top-left, top-right, bottom-left, bottom-right order."""
    if len(items) != 4:
        raise ValueError("Provide exactly four shapes")
    image = Image.new("RGB", (2048, 2048), "white")
    draw = ImageDraw.Draw(image)
    centers = ((512, 512), (1536, 512), (512, 1536), (1536, 1536))
    for (shape, color), (x, y) in zip(items, centers, strict=True):
        radius = 300
        box = (x - radius, y - radius, x + radius, y + radius)
        if shape == "square":
            draw.rectangle(box, fill=color)
        elif shape == "circle":
            draw.ellipse(box, fill=color)
        elif shape == "triangle":
            draw.polygon(((x, y - radius), (x - radius, y + radius), (x + radius, y + radius)), fill=color)
        elif shape == "star":
            points = []
            for i in range(10):
                angle = -pi / 2 + i * pi / 5
                r = radius if i % 2 == 0 else radius * 0.45
                points.append((x + r * cos(angle), y + r * sin(angle)))
            draw.polygon(points, fill=color)
        else:
            raise ValueError(f"Unsupported shape {shape}")
    return image.resize((1024, 1024), Image.Resampling.LANCZOS)
