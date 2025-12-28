import cv2
import numpy as np
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

#_# General parameters
MAX_BRIGHTNESS = 255

#_# Parameters for finding the playing area
# To remove salt and pepper noise, we use a blur first, the gaussian mask is either 3,5,7,9... The larger the number the more extended the blur.
GAUSSIAN_BLUR_MASK_SIZE = 5
# Brightness adjustment: -127 (all black) to +127 (all white)
PHOTOSHOP_BRIGHTNESS_LEVEL_FOR_AREA_FIND = 90
# In Here we are going to try to find the light color area of the boardgame, where the tiles are placed.
FIND_BRIGHT_REGION_THRESHOLD = 160
# Play area new image size 800
PLAY_AREA_NEW_SIZE = (800,800)

#_# Parameters for Find letters
# min and max angle and the increment of angle tuning
MIN_ANGLE = -9
MAX_ANGLE = 10
ANGLE_INCREMENT = 3

#Template matching threshold
TM_THRESHOLD = 0.99


TEMPLATE_SUBFOLDER = "./letter"



def remove_small_black_elements(img):
    # Suppose `img` is your binary image (0 and 255)
    # Ensure foreground is white (invert if needed)
    inv = cv2.bitwise_not(img)

    # Define small kernel for morphology
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    # Morphological opening removes small white regions (so on inverted, removes black specks)
    cleaned = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel, iterations=1)

    # Invert back if needed
    cleaned = cv2.bitwise_not(cleaned)
    return cleaned

def photoshop_brightness(input_img, brightness = 0):
    ''' input_image:  color or grayscale image
        brightness:  -127 (all black) to +127 (all white)

            returns image of same type as input_image but with
            brightness adjusted

    '''
    img = input_img.copy()
    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = MAX_BRIGHTNESS
        else:
            shadow = 0
            highlight = MAX_BRIGHTNESS + brightness
        alpha_b = (highlight - shadow)/MAX_BRIGHTNESS
        gamma_b = shadow

        cv2.convertScaleAbs(input_img, img, alpha_b, gamma_b)

    return img

def _validate_gaussian_kernel(kernel: int | Tuple[int, int], name: str) -> Tuple[int, int]:
    """
    Validate and normalize a GaussianBlur kernel size.

    OpenCV requires ksize to be a tuple of two positive odd integers.
    """
    if isinstance(kernel, int):
        if kernel <= 0 or kernel % 2 == 0:
            raise ValueError(f"{name} must be a positive odd integer, got {kernel}")
        return (kernel, kernel)

    if isinstance(kernel, tuple):
        if len(kernel) != 2:
            raise ValueError(f"{name} must be a tuple of length 2, got {kernel}")
        if any(not isinstance(k, int) or k <= 0 or k % 2 == 0 for k in kernel):
            raise ValueError(f"{name} values must be positive odd integers, got {kernel}")
        return kernel

    raise TypeError(f"{name} must be int or tuple[int, int], got {type(kernel)}")

def find_play_area(
    image_bytes: bytes,
    brightness: int = 90,
    gaussian_blur_mask_size: int = 5,
    threshold_for_binarization: int = 160,
    test_mode: bool = False,
    thresholding_mode: bool = False,
) -> Optional[np.ndarray]:
    """
    Detects and extracts the main bright rectangular play area from an image.

    Steps:
    - Decode image bytes
    - Convert to grayscale
    - Gaussian blur + brightness adjustment
    - Thresholding to detect bright region
    - Contour detection and perspective correction
    - Optional post-thresholding mode

    Returns:
        Warped play area image or None if detection fails.
    """

    logger.debug("Starting find_play_area")
    logger.debug(
        "Params: brightness=%s, gaussian_blur_mask_size=%s, threshold=%s, "
        "test_mode=%s, thresholding_mode=%s",
        brightness,
        gaussian_blur_mask_size,
        threshold_for_binarization,
        test_mode,
        thresholding_mode,
    )

    # -------------------------
    # Decode image
    # -------------------------
    if not isinstance(image_bytes, (bytes, bytearray)):
        logger.error("image_bytes must be bytes-like, got %s", type(image_bytes))
        return None

    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        logger.error("Image bytes could not be decoded")
        return None

    # -------------------------
    # Preprocessing
    # -------------------------
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel = _validate_gaussian_kernel(
        gaussian_blur_mask_size, "gaussian_blur_mask_size"
    )
    logger.debug("Using GaussianBlur kernel: %s", kernel)

    gray = cv2.GaussianBlur(gray, kernel, 0)
    gray = photoshop_brightness(gray, brightness=brightness)

    # -------------------------
    # Thresholding
    # -------------------------
    _, thresholded = cv2.threshold(
        gray, threshold_for_binarization, MAX_BRIGHTNESS, cv2.THRESH_BINARY
    )

    contours, _ = cv2.findContours(
        thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        logger.warning("No contours detected")
        if test_mode:
            cv2.imshow("Thresholded Image", thresholded)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return None

    # -------------------------
    # Find largest contour
    # -------------------------
    largest_contour = max(contours, key=cv2.contourArea)
    logger.debug("Largest contour area: %s", cv2.contourArea(largest_contour))

    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
    approx = cv2.approxPolyDP(largest_contour, epsilon, True)

    if len(approx) != 4:
        rect = cv2.minAreaRect(largest_contour)
        polygon = cv2.boxPoints(rect).astype(int)
        logger.debug("Using minAreaRect fallback")
    else:
        polygon = approx.reshape(-1, 2)

    # -------------------------
    # Sort corners
    # -------------------------
    rect = np.zeros((4, 2), dtype="float32")
    s = polygon.sum(axis=1)
    diff = np.diff(polygon, axis=1)

    rect[0] = polygon[np.argmin(s)]
    rect[2] = polygon[np.argmax(s)]
    rect[1] = polygon[np.argmin(diff)]
    rect[3] = polygon[np.argmax(diff)]

    # -------------------------
    # Perspective transform
    # -------------------------
    (tl, tr, br, bl) = rect
    max_side = int(
        max(
            np.linalg.norm(br - bl),
            np.linalg.norm(tr - tl),
            np.linalg.norm(tr - br),
            np.linalg.norm(tl - bl),
        )
    )

    if max_side < 1:
        logger.error("Detected region too small: %s", max_side)
        return None

    dst = np.array(
        [[0, 0], [max_side - 1, 0], [max_side - 1, max_side - 1], [0, max_side - 1]],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img, M, (max_side, max_side))
    warped = cv2.resize(warped, PLAY_AREA_NEW_SIZE)

    # -------------------------
    # Optional thresholding mode
    # -------------------------
    if thresholding_mode:
        output = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        kernel = _validate_gaussian_kernel(
            GAUSSIAN_BLUR_MASK_SIZE, "GAUSSIAN_BLUR_MASK_SIZE"
        )
        logger.debug("Thresholding-mode Gaussian kernel: %s", kernel)

        output = cv2.GaussianBlur(output, kernel, 0)
        output = photoshop_brightness(
            output, brightness=PHOTOSHOP_BRIGHTNESS_LEVEL_FOR_AREA_FIND
        )

        output = remove_small_black_elements(output)
        _, output = cv2.threshold(
            output, FIND_BRIGHT_REGION_THRESHOLD, MAX_BRIGHTNESS, cv2.THRESH_BINARY
        )

        return output

    return warped

def test_find_play_area(
    image_path: str,
    brightness: int = 90,
    gaussian_blur_mask_size: int = 5,
    threshold_for_binarization: int = 160,
    thresholding_mode: bool = False,
):
    """
    Developer-only debug function.
    Displays the warped play area for visual inspection.
    """

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    result = find_play_area(
        image_bytes=image_bytes,
        brightness=brightness,
        gaussian_blur_mask_size=gaussian_blur_mask_size,
        threshold_for_binarization=threshold_for_binarization,
        thresholding_mode=thresholding_mode,
    )

    if result is None:
        print("❌ Play area not detected")
        return

    cv2.imshow("Warped Play Area", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return result

def draw_grid(image, cell_size=50, x_offset=0, y_offset=0,
              color=(0, 255, 0), thickness=1, show=True):
    """
    Draws a grid of square cells over an image, with optional X and Y offsets.

    Args:
        image (numpy.ndarray): Input image (BGR format).
        cell_size (int): Size of each cell in pixels.
        x_offset (int): Horizontal offset for the grid start (pixels).
        y_offset (int): Vertical offset for the grid start (pixels).
        color (tuple): Grid line color (B, G, R).
        thickness (int): Line thickness in pixels.
        show (bool): Whether to display the result with cv2.imshow().

    Returns:
        numpy.ndarray: The image with the grid drawn on it.
    """
    img = image.copy()
    h, w = img.shape[:2]

    # --- Draw vertical lines ---
    x = x_offset
    while x < w:
        cv2.line(img, (x, 0), (x, h), color, thickness)
        x += cell_size

    # --- Draw horizontal lines ---
    y = y_offset
    while y < h:
        cv2.line(img, (0, y), (w, y), color, thickness)
        y += cell_size

    # Optionally display
    if show:
        cv2.imshow("Grid Overlay", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return img

def extract_grid_cells(image, cell_size, x_offset=0, y_offset=0, grid_size=15):
    """
    Splits an image into square subimages (cells) based on a grid.

    Args:
        image (numpy.ndarray): Input image (BGR format).
        cell_size (int): Size of each cell in pixels.
        x_offset (int): Horizontal offset of grid start (pixels).
        y_offset (int): Vertical offset of grid start (pixels).
        grid_size (int): Number of cells per row/column (default: 15 for Scrabble).

    Returns:
        list[dict]: A list of dicts, each with:
            {
                "row": int,          # row index (0–14)
                "col": int,          # column index (0–14)
                "x": int,            # top-left X coordinate
                "y": int,            # top-left Y coordinate
                "image": np.ndarray  # cell image (BGR)
            }
    """
    h, w = image.shape[:2]
    cells = []

    for row in range(grid_size):
        for col in range(grid_size):
            x1 = x_offset + col * cell_size
            y1 = y_offset + row * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            # Ensure we don’t go outside the image
            if x2 > w or y2 > h:
                continue

            cell_img = image[y1:y2, x1:x2].copy()

            cells.append({
                "row": row,
                "col": col,
                "x": x1,
                "y": y1,
                "image": cell_img
            })

    return cells


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    image_path = "./test_images/test1.jpg"

    test_find_play_area(image_path,threshold_for_binarization=200, thresholding_mode=False)