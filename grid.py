from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import json
import logging
from collections import deque
import re
from word_universe import load_word_universe

MAX_LETTERS = [2,3,4,7,8,9,10,11,12]
BONUS_MAPPING = {
    "Triple letter":"ͭ",
    "Triple word":"³",
    "Double letter":"ͩ",
    "Double word":"²"
}
VALID_POS_TYPES_COL = ["col","Col","COL","col","column","COLUMN","Column"]
VALID_POS_TYPES_ROW = ["row","ROW","Row"]
ROW_LABEL = "row"
COL_LABEL = "col"
MAX_BOARD_SIZE = 15
VALID_POSITIONS = list(range(1,MAX_BOARD_SIZE + 1))
POINTS_PER_LETTER = {
    "A":1,
    "B":3,
    "C":3,
    "D":2,
    "E":1,
    "F":4,
    "G":3,
    "H":4,
    "I":1,
    "J":8,
    "K":5,
    "L":1,
    "M":3,
    "N":1,
    "O":1,
    "P":3,
    "Q":10,
    "R":1,
    "S":1,
    "T":1,
    "U":1,
    "V":4,
    "W":4,
    "X":8,
    "Y":4,
    "Z":10
}

@dataclass
class Hit:
    """
    A Hit has the following shape:
    [
        col: Column number [1,15] where the end word would be starting
        row: Row number  [1,15] where the end word would be starting
        word: what is the end word that is going to be added to the board
        tiles: a list of characters which are the pieces from your hand that would be used to achieve the word.
        orientation: whether the word is being read on the row or column.
    ]
    """
    col: int
    row: int
    word: str
    tiles: List[str]
    orientation: str

    def __post_init__(self):
        self.word = self.word.upper()
        self.tiles = [ x.lower() for x in self.tiles  ]


@dataclass
class Cell:
    """
    A cell has the following info:
    [
    col: column number of the specific cell
    row: row number of the specific cell
    val: a letter or empty value
    cashed: if the word points have been already cached or not
    bonus: what kind of bonus does this cell has
    ]
    """
    col: int
    row: int
    val: str
    cashed: bool
    bonus: str
    background_color: str
    font_color: str
    bold: bool


@dataclass
class Grid:
    # grid[col][row] -> Cell
    cells: Dict[int, Dict[int, Cell]] = field(default_factory=dict)

    def get_cell(self, col: int, row: int) -> Cell:
        try:
            return self.cells[col][row]
        except KeyError:
            raise ValueError(f"Cell not found at col={col}, row={row}")

    def get_chain(self, position: int, pos_type: str) -> List[str]:
        """
        A chain is the list of values in a row or column. it is a list of 15 string elements like this: ["","","","","","","","H","E","L","L","O","","",""]

        position: the position number from 1 to 15

        pos_type: either col(column) or row. If the word is readable as a column or row.

        :return:
        """
        if pos_type not in VALID_POS_TYPES_COL and pos_type not in VALID_POS_TYPES_ROW:
            logging.warning("This type of position is not valid, it must be either row or column")
            return []

        if pos_type in VALID_POS_TYPES_ROW:
            pos_type = ROW_LABEL
        else:
            pos_type = COL_LABEL

        if position not in VALID_POSITIONS:
            logging.warning("The position can be only int values between 1 and 15, including 1 and 15.")

        if pos_type == ROW_LABEL:
            chain = [self.cells[x][position].val for x in range(1,MAX_BOARD_SIZE + 1)]
        else:
            chain = [self.cells[position][x].val for x in range(1, MAX_BOARD_SIZE + 1)]

        return chain


    def get_connected_components(self) -> List[List[Tuple[int, int]]]:
        """
        Returns connected components of placed letters.
        Each component is a list of (col, row) tuples.
        """
        visited = set()
        components = []

        for col in range(1, MAX_BOARD_SIZE + 1):
            for row in range(1, MAX_BOARD_SIZE + 1):
                cell = self.get_cell(col, row)

                if not cell.val or (col, row) in visited:
                    continue

                # Start BFS for a new component
                component = []
                queue = deque([(col, row)])
                visited.add((col, row))

                while queue:
                    #We get the current col,row from a cell by using pop left, which is removing the previous cell visited.
                    c, r = queue.popleft()
                    # Add to the connected component this cell
                    component.append((c, r))

                    # these are only up, down, left, right, which are the ways we make words.
                    neighbors = [
                        (c, r - 1),
                        (c, r + 1),
                        (c - 1, r),
                        (c + 1, r),
                    ]
                    # we check the 4 neighbors
                    for nc, nr in neighbors:
                        # we make sure we don't go outside the board
                        if 1 <= nc <= MAX_BOARD_SIZE and 1 <= nr <= MAX_BOARD_SIZE:
                            # if we have already seen this cell, then we ignore it.
                            if (nc, nr) not in visited:
                                neighbor_cell = self.get_cell(nc, nr)
                                if neighbor_cell.val:
                                    visited.add((nc, nr))
                                    # if one of the neighbors of our current cell has a letter tile then we add it to the visited list
                                    # then we keep inside the while loop, because we have recovered one (or more) cells in the queue.
                                    # if we get to the bifurcation, then we are going to add more than one element to the queue before
                                    # going back again in the loop.
                                    queue.append((nc, nr))
                # After the search have exhausted all options, we consolidate the component.
                components.append(component)

        return components

    def is_valid(self) -> bool:
        """
        This checks if we have either 0 or 1 connected components if we have more, then that means we have an invalid
        board setting.

        :return:
        """
        components = self.get_connected_components()
        number_of_connected_components = len(components)
        logging.debug("Found the following amount of connected components: " + str(number_of_connected_components))
        if number_of_connected_components > 1:
            return False

        logging.debug("The single component is the following: " + str(components[0]))
        if len(components[0]) < 2:
            logging.debug("The component found has only one member and you can't have an starting game only with one letter as a word.")
            return False
        else:
            return True


    def to_ascii(self):
        """
        Compact ASCII visualization with coordinates.
        """
        lines = []

        # Column header. {c:2} fills positions of characters with empty space until it get 2 characters
        header = "    " + " ".join(f"{c:2}" for c in range(1, MAX_BOARD_SIZE + 1))
        lines.append(header)

        # Top border
        top_border = "   ┌" + "─" * (MAX_BOARD_SIZE * 3 ) + "┐"
        lines.append(top_border)

        # Rows
        for row in range(1, MAX_BOARD_SIZE + 1):
            row_cells = []

            for col in range(1, MAX_BOARD_SIZE + 1):
                cell = self.get_cell(col, row)
                if cell.val:
                    char = cell.val.upper()
                else:
                    if cell.bonus:
                        char = BONUS_MAPPING[cell.bonus]
                    else:
                        char = "."
                row_cells.append(f"{char:2}")

            row_str = " ".join(row_cells)
            lines.append(f"{row:2} │ {row_str}│")

        # Bottom border
        bottom_border = "   └" + "─" * (MAX_BOARD_SIZE * 3 ) + "┘"
        lines.append(bottom_border)

        print("\n".join(lines))

    def find_hits(self, input_letters: str) -> List[Hit]:
        # If the grid is empty, we just check our letters
        hits = []
        if len(self.get_connected_components()) == 0:
            find_first_play_word(input_letters,load_word_universe())
        else:
            for pos_row in range(1, MAX_BOARD_SIZE + 1):
                chain = self.get_chain(pos_row, ROW_LABEL)
                pre_hits = find_hits_with_constrain(input_letters, load_word_universe(), chain)
                # remember hits are: col, row, word, tiles, orientation AND prehits are: position, word, needed tiles
                found_hits = [ Hit(x[0],pos_row,x[1],x[2],ROW_LABEL) for x in pre_hits]
                hits.extend(found_hits)
            for pos_col in range(1, MAX_BOARD_SIZE + 1):
                chain = self.get_chain(pos_col, ROW_LABEL)
                pre_hits = find_hits_with_constrain(input_letters, load_word_universe(), chain)
                # remember hits are: col, row, word, tiles, orientation AND prehits are: position, word, needed tiles
                found_hits = [ Hit(pos_col,x[0],x[1],x[2],ROW_LABEL) for x in pre_hits]
                hits.extend(found_hits)
        for hit in hits:
            print(hit)
        return hits



def grid_from_json_file(path: str) -> Grid:
    with open(path, "r", encoding="utf-8") as f:
        data: Dict[str, Any] = json.load(f)

    return grid_from_json(data)

def grid_to_json(grid: Grid) -> Dict[str, Dict[str, Dict[str, object]]]:
    data: Dict[str, Dict[str, Dict[str, object]]] = {}

    for col, rows in grid.cells.items():
        col_key = str(col)
        data[col_key] = {}

        for row, cell in rows.items():
            row_key = str(row)
            data[col_key][row_key] = {
                "val": cell.val,
                "cashed": cell.cashed,
                "bonus": cell.bonus,
                "background-color": cell.background_color,
                "font-color": cell.font_color,
                "bold": cell.bold,
            }

    return data


def grid_from_json(data: Dict[str, Any]) -> Grid:
    grid = Grid()
    for col_str, col_data in data.items():
        col = int(col_str)
        grid.cells[col] = {}

        for row_str, cell_data in col_data.items():
            row = int(row_str)

            cell = Cell(
                col=col,
                row=row,
                val=cell_data.get("val", ""),
                cashed=cell_data.get("cashed", False),
                bonus=cell_data.get("bonus", ""),
                background_color=cell_data.get("background-color", "white"),
                font_color=cell_data.get("font-color", "black"),
                bold=cell_data.get("bold", False),
            )

            grid.cells[col][row] = cell

    return grid






def test_grid_from_json():
    logging.debug("Testing populated board with validity")
    grid_dict = {}
    with open("grid_sample1ok.json", "r", encoding="utf-8") as f:
        grid_dict = json.load(f)
    my_grid = grid_from_json(grid_dict)
    print(my_grid.to_ascii())
    print("Is it valid: " + str(my_grid.is_valid()))

    logging.debug("Testing populated board with no validity")
    with open("grid_sample3ng.json", "r", encoding="utf-8") as f:
        grid_dict = json.load(f)
    my_grid = grid_from_json(grid_dict)
    print(my_grid.to_ascii())
    print("Is it valid: " + str(my_grid.is_valid()))

    logging.debug("Testing populated board with no validity")
    with open("grid_sample_complex_hit.json", "r", encoding="utf-8") as f:
        grid_dict = json.load(f)
    my_grid = grid_from_json(grid_dict)
    print(my_grid.to_ascii())
    print("Is it valid: " + str(my_grid.is_valid()))



def find_hits_with_constrain(input_letters, word_universe, current_chain):
    """

    :param input_letters: Which letters I'm trying to fit in this column or row
    :param word_universe: this is a dictionary made by {"number of letters" -> [<List of words>]}
    :param current_chain: List of characters, that can come from a column or a row.
    :return: prehits: position, word, needed tiles
    """

    found_pre_word = "".join(current_chain).lower()

    if not found_pre_word:
        return None

    for pos,cell in enumerate(current_chain):
        if cell:
            break

    pre_pattern = ""
    letters = input_letters.lower()
    for cell in current_chain:
        if not cell:
            pre_pattern = pre_pattern + f"([{letters}]|)"
        else:
            pre_pattern = pre_pattern + cell.lower()


    pattern_string = rf"\b{pre_pattern}\b"
    logging.debug("The regex to search the hits is: " + str(pattern_string))
    hits = []
    for max_letters in [2,3,4,7,8,9,10,11,12,13,14]:
        for m in re.finditer(pattern_string, word_universe[max_letters]):
            letter_accumulator = m.group()
            needed_tiles = []
            # from the word that was matched in the universe, remove the letters that are already on the board
            for letter in found_pre_word:
                letter_accumulator = letter_accumulator.replace(letter, "", 1)

            # here we check if we can play the match, we have to gather the tiles that we need to use
            for letter in letters:
                # try to remove a letter of the ones you have available
                letter_accumulator_new = letter_accumulator.replace(letter, "", 1)

                # if after that you don't have any more letters it means that you used a tile
                if not letter_accumulator_new:
                    needed_tiles.append(letter)
                    pre_hit = (pos, str(m.group()),needed_tiles)
                    hits.append(pre_hit)
                    break
                # if the amount of letters remaining have changed, it means that you have used a letter.
                if letter_accumulator_new != letter_accumulator:
                    needed_tiles.append(letter)

                letter_accumulator = letter_accumulator_new

    logger = logging.getLogger(__name__)

    if logger.isEnabledFor(logging.DEBUG):
        printable_hits = ""
        for hit in hits:
            printable_hits = printable_hits + " " + str(hit)
        logging.debug("pre hits: \n" + printable_hits)

    return hits




def find_first_play_word(letters: str, word_universe: Dict[int,str]) -> List[Hit]:
    """

    :param letters:
    :param word_universe:
    :return: (col,row,word)
    """
    letters = letters.lower()
    pattern_string = rf"\b[{letters}]{{2,}}\b"
    hits = []
    for m in re.finditer(pattern_string, word_universe[7]):
        """
        Here we have a problem and a solution, the usage of regex pattern matching might find words with duplicated 
        letters, for example: In my available tiles/chips i have only one "a" but the match gives me a word with two 
        "a"s. therefore I need to check where we can "pay" for that word. therefore I use this accumulator, I iterate 
        over every letter in the match and start removing the same word from my tiles/chips. if I don't run out of 
        letters before 

        """
        letter_accumulator = m.group()
        for letter in letters:
            letter_accumulator_new = letter_accumulator.replace(letter, "", 1)
            if not letter_accumulator_new:
                hit = Hit(8, 8, str(m.group()),[x for x in letters],ROW_LABEL)
                hits.append(hit)
                hit = Hit(8, 8, str(m.group()),[x for x in letters],COL_LABEL)
                hits.append(hit)
                break
            if letter_accumulator == letter_accumulator_new:
                break
            letter_accumulator = letter_accumulator_new
        else:
            if len(m.group()) <= len(letters):
                hit = Hit(8, 8, str(m.group()), [x for x in letters])
                hits.append(hit)

    if not hits:
        for m in re.finditer(pattern_string, word_universe[4]):
            letter_accumulator = m.group()
            for letter in letters:
                letter_accumulator_new = letter_accumulator.replace(letter, "", 1)
                if not letter_accumulator_new:
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], ROW_LABEL)
                    hits.append(hit)
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], COL_LABEL)
                    hits.append(hit)
                    break
                if letter_accumulator == letter_accumulator_new:
                    break
                letter_accumulator = letter_accumulator_new
            else:
                if len(m.group()) <= len(letters):
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], ROW_LABEL)
                    hits.append(hit)
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], COL_LABEL)
                    hits.append(hit)

        for m in re.finditer(pattern_string, word_universe[3]):
            letter_accumulator = m.group()
            for letter in letters:
                letter_accumulator_new = letter_accumulator.replace(letter, "", 1)
                if not letter_accumulator_new:
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], ROW_LABEL)
                    hits.append(hit)
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], COL_LABEL)
                    hits.append(hit)
                    break
                if letter_accumulator == letter_accumulator_new:
                    break
                letter_accumulator = letter_accumulator_new
            else:
                if len(m.group()) <= len(letters):
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], ROW_LABEL)
                    hits.append(hit)
                    hit = Hit(8, 8, str(m.group()), [x for x in letters], COL_LABEL)
                    hits.append(hit)


    logger = logging.getLogger(__name__)

    if logger.isEnabledFor(logging.DEBUG):
        printable_hits = ""
        for hit in hits:
            printable_hits = printable_hits + " " + str(hit)
        logging.debug("Final hits without constrains: \n" + printable_hits)


    return hits



if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    test_grid_from_json()
