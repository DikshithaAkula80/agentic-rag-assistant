"""Generate a clean architecture diagram for the README."""
from PIL import Image, ImageDraw, ImageFont
import os

W, H = 1200, 520
BG = (13, 17, 23)
CARD_BG = (22, 30, 42)
CARD_BORDER = (48, 64, 88)
CYAN = (0, 188, 212)
GREEN = (76, 175, 80)
AMBER = (255, 179, 0)
WHITE = (230, 237, 243)
MUTED = (100, 120, 140)
ARROW = (60, 90, 120)
RED = (229, 72, 77)

img = Image.new("RGB", (W, H), BG)
draw = ImageDraw.Draw(img)

try:
    font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    font_body  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 10)
    font_head  = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    font_badge = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 11)
except:
    font_title = font_body = font_small = font_head = font_badge = ImageFont.load_default()

# ── Header ────────────────────────────────────────────────────────────────────
draw.text((40, 28), "Agentic RAG Research Assistant", font=font_head, fill=CYAN)
draw.text((40, 60), "Multi-agent pipeline  ·  LangGraph orchestration  ·  100% local  ·  No cloud APIs", font=font_body, fill=MUTED)

# ── Pipeline cards ────────────────────────────────────────────────────────────
agents = [
    {
        "name": "PLANNER",
        "emoji": "🧠",
        "color": CYAN,
        "lines": ["Decomposes question", "into sub-queries", "Sets search strategy", "& confidence threshold"],
    },
    {
        "name": "RETRIEVER",
        "emoji": "🔍",
        "color": GREEN,
        "lines": ["Semantic / hybrid", "FAISS vector search", "Deduplicates chunks", "across sub-queries"],
    },
    {
        "name": "VALIDATOR",
        "emoji": "✅",
        "color": AMBER,
        "lines": ["Scores each chunk", "for relevance (LLM)", "Filters below threshold", "Flags hallucin. risk"],
    },
    {
        "name": "WRITER",
        "emoji": "✍️",
        "color": (167, 105, 255),
        "lines": ["Synthesizes context", "into cited answer", "Page-level citations", "Confidence score"],
    },
]

CARD_W, CARD_H = 200, 200
GAP = 36
START_X = (W - (len(agents) * CARD_W + (len(agents)-1) * GAP)) // 2
START_Y = 110

card_centers = []
for i, ag in enumerate(agents):
    x = START_X + i * (CARD_W + GAP)
    y = START_Y
    cx = x + CARD_W // 2
    card_centers.append((cx, y + CARD_H // 2))

    # Card shadow
    draw.rounded_rectangle([x+3, y+3, x+CARD_W+3, y+CARD_H+3], radius=12, fill=(8,12,18))
    # Card background
    draw.rounded_rectangle([x, y, x+CARD_W, y+CARD_H], radius=12, fill=CARD_BG, outline=ag["color"], width=2)
    # Top accent bar
    draw.rounded_rectangle([x, y, x+CARD_W, y+36], radius=12, fill=ag["color"])
    draw.rectangle([x, y+24, x+CARD_W, y+36], fill=ag["color"])

    # Agent name
    name_w = draw.textlength(ag["name"], font=font_badge)
    draw.text((x + (CARD_W - name_w)//2, y+9), ag["name"], font=font_badge, fill=BG)

    # Body lines
    for j, line in enumerate(ag["lines"]):
        lw = draw.textlength(line, font=font_small)
        draw.text((x + (CARD_W - lw)//2, y + 50 + j*28), line, font=font_small, fill=WHITE)

    # Step number badge
    badge_x, badge_y = x + CARD_W - 26, y + CARD_H - 26
    draw.ellipse([badge_x, badge_y, badge_x+20, badge_y+20], fill=ag["color"])
    draw.text((badge_x+6, badge_y+3), str(i+1), font=font_small, fill=BG)

# ── Arrows between cards ───────────────────────────────────────────────────────
for i in range(len(agents)-1):
    x1 = START_X + i*(CARD_W+GAP) + CARD_W + 4
    x2 = START_X + (i+1)*(CARD_W+GAP) - 4
    y_mid = START_Y + CARD_H//2
    draw.line([(x1, y_mid), (x2, y_mid)], fill=ARROW, width=3)
    # Arrowhead
    draw.polygon([(x2, y_mid), (x2-10, y_mid-6), (x2-10, y_mid+6)], fill=ARROW)

# ── Retry arrow (Validator → Retriever) ───────────────────────────────────────
val_cx = card_centers[2][0]
ret_cx = card_centers[1][0]
ret_bottom_y = START_Y + CARD_H + 6
val_bottom_y = START_Y + CARD_H + 6
loop_y = START_Y + CARD_H + 52

draw.line([(val_cx, val_bottom_y), (val_cx, loop_y)], fill=RED, width=2)
draw.line([(val_cx, loop_y), (ret_cx, loop_y)], fill=RED, width=2)
draw.line([(ret_cx, loop_y), (ret_cx, ret_bottom_y)], fill=RED, width=2)
draw.polygon([(ret_cx, ret_bottom_y), (ret_cx-6, ret_bottom_y+10), (ret_cx+6, ret_bottom_y+10)], fill=RED)
retry_label = "retry if risk = HIGH"
rl_w = draw.textlength(retry_label, font=font_small)
draw.text(((val_cx+ret_cx)//2 - rl_w//2, loop_y+6), retry_label, font=font_small, fill=RED)

# ── Input / Output labels ──────────────────────────────────────────────────────
# Input arrow
in_x = START_X - 70
in_y = START_Y + CARD_H//2
draw.line([(in_x, in_y), (START_X-4, in_y)], fill=MUTED, width=2)
draw.polygon([(START_X-4, in_y), (START_X-14, in_y-5), (START_X-14, in_y+5)], fill=MUTED)
draw.text((in_x-10, in_y-22), "User", font=font_small, fill=MUTED)
draw.text((in_x-16, in_y-8), "Question", font=font_small, fill=MUTED)

# Output arrow
out_x = START_X + len(agents)*(CARD_W+GAP) - GAP + 10
out_end = out_x + 70
draw.line([(out_x, in_y), (out_end, in_y)], fill=MUTED, width=2)
draw.polygon([(out_end, in_y), (out_end-10, in_y-5), (out_end-10, in_y+5)], fill=MUTED)
draw.text((out_end-16, in_y-22), "Cited", font=font_small, fill=MUTED)
draw.text((out_end-22, in_y-8), "Answer", font=font_small, fill=MUTED)

# ── Bottom stack badges ────────────────────────────────────────────────────────
stack = ["LangGraph", "LangChain", "FAISS", "Ollama (local)", "sentence-transformers", "MLflow", "FastAPI", "Streamlit"]
bx = 40
by = H - 48
for s in stack:
    sw = int(draw.textlength(s, font=font_small)) + 16
    draw.rounded_rectangle([bx, by, bx+sw, by+22], radius=6, fill=CARD_BG, outline=CARD_BORDER, width=1)
    draw.text((bx+8, by+5), s, font=font_small, fill=MUTED)
    bx += sw + 8

# ── Save ───────────────────────────────────────────────────────────────────────
os.makedirs("screenshots", exist_ok=True)
img.save("screenshots/architecture.png", "PNG", optimize=True)
print("✅ Architecture diagram saved to screenshots/architecture.png")
