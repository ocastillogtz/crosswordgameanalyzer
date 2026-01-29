# Crossword Game Analyzer

**Disclaimer:** This project is a fan-made tool and is **not affiliated with, endorsed by, or associated with the Scrabble® brand or its owners**. It is purely for educational and personal use. All trademarks are the property of their respective owners.

---

## Overview

The **Crossword Game Analyzer** is a tool designed to help players analyze and learn from their Scrabble® games (or similar word board games) and it is not meant to be use for cheating. Using either a photo of your board or manual input, the application evaluates potential plays based on the letters in your hand and provides recommendations that maximize points or optimize strategy.

---

## Features

- **Input Options:**  
  - Upload a photo of your game board.  
  - Enter your board manually through the interactive interface.

- **Playable Letters:**  
  Input the letters currently in your hand to receive tailored suggestions.

- **Automated Analysis:**  
  - Plays ranked by points per tile.  
  - Highlights plays that:  
    - Get rid of hard-to-use letters (e.g., Q, J).  
    - Get rid of many vowels.

- **Interactive Results:**  
  - Highlighted tiles and words for each suggested play.  
  - Carousel view for up to 10 best suggestions.  
  - Points per tile displayed for easy comparison.

### Not a feature
- Calculate winning probabilities based on the history of the match. 

---
## Pending
This tool is still very slow, it needs a lot of optimization. It is required to improve the image input, since the user has to select a parameter based on a preview image. 


---


## Workflow

Follow these steps to use the analyzer effectively:

### **Step 1: Upload the Board Photo**

<img src="screenshots/step1_upload_photo.png" alt="Step 1" width="600"/>

Upload a clear image of your board. The system will detect the tiles automatically.

---

### **Step 2: Select the Best Board Processing Option**
<img src="screenshots/step2_select_threshold.png" alt="Step 2" width="600"/>

Choose the threshold option where the tile area is most accurately centered and background noise is minimized.

---

### **Step 3: Fix Any Detection Errors**
<img src="screenshots/step3_fix_errors.png" alt="Step 3" width="600"/>

Manually correct any mis-detected tiles in the interactive grid. In the pink circle we have extra letters that shouldn't be there. In green circle we have the wildcard tile, so we must provide the actual value of it. 

---

### **Step 4: Provide Your Available Letters**
<img src="screenshots/step4_input_letters.png" alt="Step 4" width="600"/>

Input the letters you currently have in your hand to generate suggestions.

---

### **Step 5: Browse Analysis Results**
<img src="screenshots/step5_results_carousel.png" alt="Step 51" width="400"/>
<img src="screenshots/step5_results_carousel2.png" alt="Step 52" width="400"/>
<img src="screenshots/step5_results_carousel3.png" alt="Step 53" width="400"/>

View plays sorted by points per tile and strategy value. Use the carousel to explore multiple suggested plays.

---

## Installation & Setup

### **Backend Setup**

1. Clone the repository:  
```bash
git clone https://github.com/yourusername/crossword-game-analyzer.git
cd crossword-game-analyzer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the FastAPI server:
```bash
uvicorn main:app --reload
```

### Frontend Setup
Since this application is fully local and uses no external connections:
1. Serve the frontend locally using Python’s http.server:
```bash
cd frontend
python -m http.server 5500
```

2. Open your browser and navigate to:
```
http://127.0.0.1:5500/
```

## Technology Stack

### Backend: 
Python, FastAPI, PyTorch

### Frontend:
React (via CDN), Bootstrap

### Image Processing: 
OpenCV, PIL (Pillow)

### Word Analysis: 
Dictionary-based English word lookup

## Usage Notes

- The tool can handle both manual and photo input for board state.

- For best results, use clear photos with high contrast between tiles and board.

- Analysis suggestions include both high scoring plays and strategic plays to manage difficult letters or excess vowels.