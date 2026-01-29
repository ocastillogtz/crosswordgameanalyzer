from find_game_area import find_play_area
import unittest
import logging
import cv2
from detect import multi_scale_detect,multi_scale_detect_batches, detections_to_grid
from train_and_val import load_model
from grid import Grid,grid_from_json


class TestAnalyzeGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
    def test_find_play_area_smoke(self):
        """
          Developer-only debug function.
          Displays the warped play area for visual inspection.
          """
        image_path = ".\\big_image.jpg"
        brightness: int = 90
        gaussian_blur_mask_size: int = 5
        threshold_for_binarization: int = 160
        thresholding_mode: bool = False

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
            print("Play area not detected")
            return

        cv2.imshow("Warped Play Area", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        return result

    def test_processing_image_to_grid(self):
        image_path = ".\\big_image.jpg"
        brightness: int = 90
        gaussian_blur_mask_size: int = 5
        threshold_for_binarization: int = 160
        thresholding_mode: bool = False

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        result = find_play_area(
            image_bytes=image_bytes,
            brightness=brightness,
            gaussian_blur_mask_size=gaussian_blur_mask_size,
            threshold_for_binarization=threshold_for_binarization,
            test_mode=True,
            thresholding_mode=thresholding_mode,
        )

        #convert results to bytes

        detections, image = multi_scale_detect_batches(
            load_model(),
            image_input=result,
            threshold=0.85,
            debug=False
        )

        grid_data = detections_to_grid(
            detections,
            image_width=image.width,
            image_height=image.height
        )

        grid = grid_from_json(grid_data)
        print(grid.to_ascii())


