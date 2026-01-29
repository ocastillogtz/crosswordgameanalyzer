import torch
import json
import copy
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms as T
import numpy as np
import cv2
from train_and_val import load_model
from find_game_area import find_play_area
import logging
from grid import grid_from_json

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
    window_size=50,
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


def multi_scale_detect_batches(
    model,
    image_input,
    window_size=50,
    stride=6,
    scales=[0.95, 0.98, 1.0, 1.02, 1.05],
    threshold=0.82,
    offset=20,
    batch_size=256,
    debug: bool = False,
):
    # -------------------------
    # Normalize input
    # -------------------------
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")

    elif isinstance(image_input, np.ndarray):
        if image_input.ndim != 3 or image_input.shape[2] != 3:
            raise ValueError("Expected BGR image with 3 channels")
        img = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))

    elif isinstance(image_input, (bytes, bytearray)):
        nparr = np.frombuffer(image_input, np.uint8)
        cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if cv_img is None:
            raise ValueError("Could not decode image bytes")
        img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

    else:
        raise TypeError(f"Invalid image_input type: {type(image_input)}")

    device = next(model.parameters()).device
    model.eval()

    width_orig, height_origin = img.size
    logging.debug(f"Image size: {width_orig}x{height_origin}")

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((window_size, window_size)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    detections = []

    batch_tensors = []
    batch_meta = []  # (x, y, scale)

    def flush_batch():
        """
        Reset the batch, only after saving the detections

        :return:
        """
        if not batch_tensors:
            return

        batch = torch.stack(batch_tensors).to(device)

        use_amp = device.type == "cuda"

        with torch.no_grad():
            with torch.amp.autocast('cuda',enabled=use_amp):
                logits = model(batch)
                probs = torch.softmax(logits, dim=1)
                confs, classes = torch.max(probs, dim=1)

        for conf, cls, meta in zip(confs, classes, batch_meta):
            conf = conf.item()
            cls = cls.item()
            x, y, scale = meta

            if conf >= threshold and cls != 0:
                detections.append({
                    "x": int(x / scale),
                    "y": int(y / scale),
                    "size": int(window_size / scale),
                    "symbol_class": cls,
                    "confidence": conf,
                })

        batch_tensors.clear()
        batch_meta.clear()

    # -------------------------
    # load the batches with sliding window
    # -------------------------
    for scale in scales:
        W_scaled, H_scaled = int(width_orig * scale), int(height_origin * scale)
        image_scaled = img.resize((W_scaled, H_scaled), Image.BILINEAR)

        for y in range(0, H_scaled - window_size + 1, stride):
            for x in range(0, W_scaled - window_size + 1, stride):

                # this is the window image
                crop = image_scaled.crop((
                    x + offset,
                    y + offset,
                    x + offset + window_size,
                    y + offset + window_size
                ))

                if debug:
                    crop_np = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
                    cv2.imshow("Sliding Window", crop_np)
                    cv2.waitKey(50)
                    cv2.destroyWindow("Sliding Window")

                #create the tensor of the window
                tensor = transform(crop)
                #add it to the batch
                batch_tensors.append(tensor)
                # don't forget to add the metadata of the window otherwise we won't know where it came from.
                batch_meta.append((x, y, scale))

                # when the batch is complete, then we go to flush(In flush we match and then we empty the batches).
                if len(batch_tensors) >= batch_size:
                    flush_batch()

    # Flush remaining windows
    flush_batch()

    if debug:
        cv2.destroyAllWindows()

    detections_nms = non_max_suppression(detections)
    return detections_nms, img




def multi_scale_detect(
    model,
    image_input,
    window_size=50,
    stride=6,
    scales=[0.95, 0.98, 1.0, 1.02, 1.05],
    threshold=0.82,
    offset=20,
    debug: bool = False
):
    # -------------------------
    # Normalize input to PIL Image
    # -------------------------
    if isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")

    elif isinstance(image_input, np.ndarray):
        if image_input.ndim != 3 or image_input.shape[2] != 3:
            raise ValueError("Expected BGR image with 3 channels")
        img = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))

    elif isinstance(image_input, (bytes, bytearray)):
        nparr = np.frombuffer(image_input, np.uint8)
        cv_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if cv_img is None:
            raise ValueError("Could not decode image bytes")
        img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

    else:
        raise TypeError(
            f"image_input must be PIL.Image, np.ndarray, or bytes; got {type(image_input)}"
        )

    device = next(model.parameters()).device
    W_orig, H_orig = img.size

    logging.debug(f"current image size: {W_orig}, {H_orig}")

    transform = T.Compose([
        T.Grayscale(1),
        T.Resize((window_size, window_size)),
        T.ToTensor(),
        T.Normalize((0.5,), (0.5,))
    ])

    detections = []

    for scale in scales:
        W_scaled, H_scaled = int(W_orig * scale), int(H_orig * scale)
        image_scaled = img.resize((W_scaled, H_scaled), Image.BILINEAR)

        for y in range(0, H_scaled - window_size + 1, stride):
            for x in range(0, W_scaled - window_size + 1, stride):

                crop = image_scaled.crop((
                    x + offset,
                    y + offset,
                    x + offset + window_size,
                    y + offset + window_size
                ))

                # -------------------------
                # DEBUG: show window
                # -------------------------
                if debug:
                    crop_np = np.array(crop)          # RGB
                    crop_np = cv2.cvtColor(crop_np, cv2.COLOR_RGB2BGR)
                    cv2.imshow("Sliding Window", crop_np)
                    cv2.waitKey(300)                  # 1 second
                    cv2.destroyWindow("Sliding Window")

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

    if debug:
        cv2.destroyAllWindows()

    return detections_nms, img


def load_default_grid():
    with open("default_grid.json", "r") as f:
        return json.load(f)
def detections_to_grid(detections, image_width, image_height):
    grid = load_default_grid()
    grid = json.loads(json.dumps(grid))  # deep copy

    offset = 25

    cell_w = (image_width - offset)/ 15
    cell_h = (image_height - offset) / 15

    for d in detections:
        logging.debug("Found the following detection: " + str(d) )
        x, y = d["x"], d["y"]
        cls = d["symbol_class"]

        # remember // is floor division
        col = int((x + offset) // (cell_w )) + 1
        row = int((y + offset)// (cell_h )) + 1

        # Safety check
        if 1 <= row <= 15 and 1 <= col <= 15:
            grid[str(col)][str(row)]["val"] = class_to_letter(cls)
            grid[str(col)][str(row)]["bold"] = True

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
