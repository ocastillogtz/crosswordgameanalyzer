import torch
import json
import copy
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as T
import numpy as np
from train_and_val import load_model
from find_game_area import find_play_area,test_find_play_area
import logging

def non_max_suppression(detections, iou_threshold=0.3):
    """Simple NMS for overlapping boxes"""
    if len(detections) == 0:
        return []

    # boxes: [x1, y1, x2, y2, class, score]
    boxes = np.array([
        [d['x'], d['y'], d['x'] + d['size'], d['y'] + d['size'], d['symbol_class'], d['confidence']]
        for d in detections
    ])

    keep = []
    order = boxes[:,5].argsort()[::-1]  # sort by confidence
    boxes = boxes[order]

    while len(boxes) > 0:
        keep.append(boxes[0])
        rest = boxes[1:]
        x1 = np.maximum(boxes[0][0], rest[:,0])
        y1 = np.maximum(boxes[0][1], rest[:,1])
        x2 = np.minimum(boxes[0][2], rest[:,2])
        y2 = np.minimum(boxes[0][3], rest[:,3])

        inter_area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        box_area = (boxes[0][2]-boxes[0][0])*(boxes[0][3]-boxes[0][1])
        rest_area = (rest[:,2]-rest[:,0])*(rest[:,3]-rest[:,1])
        iou = inter_area / (box_area + rest_area - inter_area)

        boxes = rest[iou < iou_threshold]

    # Convert back to dict
    return [{
        'x': int(b[0]),
        'y': int(b[1]),
        'symbol_class': int(b[4]),
        'confidence': float(b[5]),
        'size': int(b[2]-b[0])
    } for b in keep]


def multi_scale_detect_from_file(
    model,
    image_path,
    window_size=64,
    stride=16,
    scales=[0.5, 0.75, 1.0, 1.25, 1.5],
    threshold=0.85,
    save_path="detections_multi_scale.png"
):
    device = next(model.parameters()).device
    image_orig = Image.open(image_path).convert("RGB")
    W_orig, H_orig = image_orig.size

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((window_size, window_size)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    detections = []

    for scale in scales:
        W_scaled, H_scaled = int(W_orig*scale), int(H_orig*scale)
        image_scaled = image_orig.resize((W_scaled, H_scaled), Image.BILINEAR)

        for y in range(0, H_scaled - window_size + 1, stride):
            for x in range(0, W_scaled - window_size + 1, stride):
                crop = image_scaled.crop((x, y, x+window_size, y+window_size))
                tensor = transform(crop).unsqueeze(0).to(device)

                # here we select No grad, since we are going to predict, and not train
                with torch.no_grad():
                    # here we add out window image as input of the model
                    logits = model(tensor)
                    # here we convert the output vector into a single hit.
                    probs = torch.softmax(logits, dim=1)
                    conf, cls = torch.max(probs, dim=1)

                conf = conf.item()
                cls = cls.item()
                if conf >= threshold and cls != 0:
                    # Map back to original image coordinates
                    x_orig = int(x / scale)
                    y_orig = int(y / scale)
                    size_orig = int(window_size / scale)
                    detections.append({
                        'x': x_orig,
                        'y': y_orig,
                        'symbol_class': cls,
                        'confidence': conf,
                        'size': size_orig
                    })

    # Apply NMS to remove overlapping boxes
    detections_nms = non_max_suppression(detections)

    # Draw results
    draw_image = image_orig.copy()
    draw = ImageDraw.Draw(draw_image)
    font = None
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except:
        font = ImageFont.load_default()

    for d in detections_nms:
        x, y, size, cls, conf = d['x'], d['y'], d['size'], d['symbol_class'], d['confidence']
        draw.rectangle([x, y, x+size, y+size], outline="red", width=2)
        draw.text((x+2, y+2), f"{cls} ({conf:.2f})", fill="red", font=font)

    draw_image.save(save_path)
    print(f"Detections saved to {save_path}")

    return detections_nms, draw_image



def multi_scale_detect_from_bytes(
    model,
    image_bytes,
    window_size=64,
    stride=16,
    scales=[0.5, 0.75, 1.0, 1.25, 1.5],
    threshold=0.85
):
    device = next(model.parameters()).device

    # Load image from bytes
    image_orig = Image.open(BytesIO(image_bytes)).convert("RGB")
    W_orig, H_orig = image_orig.size

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((window_size, window_size)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    detections = []

    for scale in scales:
        W_scaled, H_scaled = int(W_orig * scale), int(H_orig * scale)
        image_scaled = image_orig.resize((W_scaled, H_scaled), Image.BILINEAR)

        for y in range(0, H_scaled - window_size + 1, stride):
            for x in range(0, W_scaled - window_size + 1, stride):
                crop = image_scaled.crop((x, y, x + window_size, y + window_size))
                tensor = transform(crop).unsqueeze(0).to(device)

                with torch.no_grad():
                    logits = model(tensor)
                    probs = torch.softmax(logits, dim=1)
                    conf, cls = torch.max(probs, dim=1)

                conf = conf.item()
                cls = cls.item()

                if conf >= threshold and cls != 0:
                    detections.append({
                        "x": int(x / scale),
                        "y": int(y / scale),
                        "size": int(window_size / scale),
                        "symbol_class": cls,
                        "confidence": conf
                    })

    detections_nms = non_max_suppression(detections)

    return detections_nms, image_orig

def load_default_grid():
    with open("default_grid.json", "r") as f:
        return json.load(f)
def detections_to_grid(detections, image_width, image_height):
    grid = load_default_grid()
    grid = json.loads(json.dumps(grid))  # deep copy

    cell_w = image_width / 15
    cell_h = image_height / 15

    for d in detections:
        x, y = d["x"], d["y"]
        cls = d["symbol_class"]

        col = int(x // cell_w) + 1
        row = int(y // cell_h) + 1

        # Safety check
        if 1 <= row <= 15 and 1 <= col <= 15:
            grid[str(row)][str(col)]["val"] = class_to_letter(cls)
            grid[str(row)][str(col)]["bold"] = True

    return grid

def class_to_letter(cls):
    # Example: 1=A, 2=B, ..., 26=Z
    if 1 <= cls <= 26:
        return chr(ord("A") + cls - 1)
    return ""

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    image_path = "./test_images/test1.jpg"
    processed_image = test_find_play_area(image_path, threshold_for_binarization=200, thresholding_mode=False)
    #find_play_area(image_bytes, threshold_for_binarization=t, thresholding_mode=False)
    detections, annotated = multi_scale_detect_from_bytes(
        load_model(),
        image_bytes=processed_image,
        window_size=64,
        stride=8,  # small stride → more accurate
        scales=[0.75, 0.85, 1.0, 1.15, 1.25],  # covers 30–70px approx
        threshold=0.85
    )



    print("Number of detections:", len(detections))
    for d in detections:
        print(d)