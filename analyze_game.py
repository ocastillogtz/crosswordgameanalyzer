
import json
import logging
import re
from pathlib import Path
from collections import defaultdict
from grid import Hit,grid_from_json_file,Grid,Cell,Hit
from typing import List,Dict
from word_universe import load_word_universe

MAX_LETTERS = [2,3,4,7,8,9,10,11,12]
ROW_LABEL = "row"
COL_LABEL = "col"

def test_scan_board_for_words():
    grid = grid_from_json_file("grid_sample_complex_hit.json")
    print(grid)
    input_letters = "tdulebn"
    grid.to_ascii()
    #new_grid, message = scan_board_for_words(input_letters, grid)



def calculate_play_points():
    """
    calculate points in point per tile
    :return:
    """
    pass
def add_hit_to_grid():
    pass



if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    test_scan_board_for_words()


