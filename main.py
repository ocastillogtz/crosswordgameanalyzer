import json
import os
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.middleware.cors import CORSMiddleware
from dataclasses import dataclass, asdict
from typing import Dict, Any
import base64
import cv2
from find_game_area import find_play_area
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
async def upload_foto(file: UploadFile = File(...)):

    image_bytes = await file.read()

    # Example thresholds
    thresholds = [80, 140, 210]
    versions = []

    for t in thresholds:
        processed = find_play_area(image_bytes, threshold_for_binarization=t,thresholding_mode=False)

        # Encode processed image to PNG base64
        _, buffer = cv2.imencode(".png", processed)
        b64 = base64.b64encode(buffer).decode("utf-8")

        versions.append({
            "threshold": t,
            "image_b64": b64
        })

    # return the 3 options to frontend
    return {
        "message": "Image processed",
        "versions": versions,
        "grid": load_default_grid()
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
    letters = payload.get("letters", "")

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
