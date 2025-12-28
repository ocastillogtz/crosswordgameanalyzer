import json
import os
from train_and_val import load_model
from fastapi import FastAPI, UploadFile, File, Form, Body
from fastapi.middleware.cors import CORSMiddleware
from dataclasses import dataclass, asdict
from typing import Dict, Any
import base64
import cv2
from find_game_area import find_play_area
from detect import multi_scale_detect_from_bytes, detections_to_grid
import logging

# ----------------------------------------------------
# Dataclass example (optional use, not mandatory)
# ----------------------------------------------------
@dataclass
class Cell:
    val: str
    background_color: str
    font_color: str
    bold: bool

# ----------------------------------------------------
# FastAPI Setup
# ----------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEFAULT_GRID_PATH = "default_grid.json"

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

# ----------------------------------------------------
# Load Default Grid
# ----------------------------------------------------
def generate_fallback_grid() -> Dict[int, Dict[int, Dict[str, Any]]]:
    """Creates a standard empty 15×15 grid."""
    return {
        r: {
            c: {
                "val": "",
                "background-color": "white",
                "font-color": "black",
                "bold": False,
            }
            for c in range(1, 16)
        }
        for r in range(1, 16)
    }


def load_default_grid() -> Dict[int, Dict[int, Dict[str, Any]]]:
    if not os.path.exists(DEFAULT_GRID_PATH):
        print("⚠ default_grid.json not found — using fallback grid")
        return generate_fallback_grid()

    try:
        with open(DEFAULT_GRID_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠ Error loading default grid: {e}")
        return generate_fallback_grid()


# ----------------------------------------------------
# NEW ENDPOINT — Return Default Grid
# ----------------------------------------------------
@app.get("/default_grid")
def get_default_grid():
    grid = load_default_grid()
    return {"grid": grid}


# ----------------------------------------------------
# Upload Endpoint
# ----------------------------------------------------
@app.post("/upload_foto")
async def upload_foto(
    file: UploadFile = File(...),
    threshold: int | None = Form(None)
):

    image_bytes = await file.read()

    # ---------------------------------
    # MODE 1: preview (no threshold)
    # ---------------------------------
    if threshold is None:
        logging.debug("There was no Threshold")
        thresholds = [120, 180, 210]
        previews = []

        for t in thresholds:
            processed = find_play_area(image_bytes, threshold_for_binarization=t,thresholding_mode=False)
            _, buf = cv2.imencode(".png", processed)
            previews.append({
                "threshold": t,
                "image_b64": base64.b64encode(buf).decode()
            })

        return {
            "mode": "preview",
            "versions": previews
        }

    # ---------------------------------
    # MODE 2: final detection
    # ---------------------------------
    logging.debug("There is a Threshold and that's: " + str(threshold))
    detections, image = multi_scale_detect_from_bytes(
        model=load_model(),
        image_bytes=image_bytes,
        threshold=0.85
    )

    grid = detections_to_grid(
        detections,
        image_width=image.width,
        image_height=image.height
    )

    return {
        "mode": "final",
        "threshold_used": threshold,
        "grid": grid
    }
# ----------------------------------------------------
# Analyze Endpoint
# ----------------------------------------------------
@app.post("/analyze")
async def analyze_board(
    payload: Dict[str, Any] = Body(...)
):
    """
    payload = {
      "grid": { ... 15×15 ... },
      "letters": "ABCDEFG"
    }
    """

    grid = payload.get("grid", {})


    with open("grid_sample1ok.json", "w", encoding="utf-8") as f:
        json.dump(grid, f, indent=4)

    letters = payload.get("letters", "")

    logging.debug("Received the grind: " + str(grid))
    logging.debug("Received the letters: " + letters)

    return {
        "status": "OK",
        "message": "Board analyzed successfully",
        "letters_received": letters,
        "grid_cell_count": sum(len(row) for row in grid.values())
    }


# ----------------------------------------------------
# Root
# ----------------------------------------------------
@app.get("/")
def home():
    return {"message": "Crossword Analyzer Backend Running"}
