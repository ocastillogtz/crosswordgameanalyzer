from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import json
import logging
from collections import deque
import re
import copy
from word_universe import load_word_universe_for_regex, load_points_per_letter, load_word_universe_for_lookup
from all_purpose import collapse_words_in_chain, bold_char, find_hit_position,get_single_chains_from_disjoint_pre_complex_hits,has_chain_content


BONUS_MAPPING = {
    "Triple letter": "*",
    "Double letter": "+",
    "Triple word": "#",
    "Double word": "@",
}
VALID_POS_TYPES_COL = ["col", "Col", "COL", "col", "column", "COLUMN", "Column"]
VALID_POS_TYPES_ROW = ["row", "ROW", "Row"]
ROW_LABEL = "row"
COL_LABEL = "col"
MAX_BOARD_SIZE = 15
VALID_POSITIONS = list(range(1, MAX_BOARD_SIZE + 1))
VOWELS = ["A","E","I","O","U"]
MAX_RENDERED_HITS = 25



@dataclass
class Hit:
    """
    A Hit has the following shape:
    [
        # Always
        col: Column number [1,15] where the end word would be starting
        row: Row number  [1,15] where the end word would be starting
        word: what is the end word that is going to be added to the board
        tiles: a list of characters which are the pieces from your hand that would be used to achieve the word.
        orientation: whether the word is being read on the row or column.
        # Optional
        points_per_letter: the score of the hit divided by the number of letters
        messages: here we write a list of messages which might be relevant for the user, for example:
            - U dump
            - I dump
            - vowel dump
            - word with: J,X,Z, or Q
    ]
    """
    # Required attributes
    col: int
    row: int
    word: str
    tiles: List[str]
    orientation: str

    #optional attributes
    points_per_letter: Optional[float] = None
    messages: List[str] = field(default_factory=list)

    def __post_init__(self):
        self.word = self.word.upper()
        self.tiles = [x.upper() for x in self.tiles]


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
            chain = [self.cells[x][position].val for x in range(1, MAX_BOARD_SIZE + 1)]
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
            logging.debug(
                "The component found has only one member and you can't have an starting game only with one letter as a word.")
            return False
        else:
            return True

    def to_ascii(self, previz_hit: Hit | None = None) -> str:
        """
        Compact ASCII visualization with coordinates.
        Preview hit letters are shown in bold.
        """
        lines = []

        # Precompute preview positions
        preview_letters = {}
        if previz_hit:
            col, row = previz_hit.col, previz_hit.row

            for i, ch in enumerate(previz_hit.word):
                c = col + i if previz_hit.orientation == "row" else col
                r = row if previz_hit.orientation == "row" else row + i

                if 1 <= c <= MAX_BOARD_SIZE and 1 <= r <= MAX_BOARD_SIZE:
                    cell = self.get_cell(c, r)
                    if not cell.val:  # only preview empty cells
                        preview_letters[(c, r)] = ch.upper()

        # Column header
        header = "    " + " ".join(f"{c:2}" for c in range(1, MAX_BOARD_SIZE + 1))
        lines.append(header)

        # Top border
        top_border = "   ┌" + "─" * (MAX_BOARD_SIZE * 3) + "┐"
        lines.append(top_border)

        # Rows
        for row in range(1, MAX_BOARD_SIZE + 1):
            row_cells = []

            for col in range(1, MAX_BOARD_SIZE + 1):
                cell = self.get_cell(col, row)

                if cell.val:
                    char = cell.val.upper()

                elif (col, row) in preview_letters:
                    char = bold_char(preview_letters[(col, row)])

                elif cell.bonus:
                    char = BONUS_MAPPING[cell.bonus]

                else:
                    char = "."

                row_cells.append(f"{char:2}")

            row_str = " ".join(row_cells)
            lines.append(f"{row:2} │ {row_str}│")

        # Bottom border
        bottom_border = "   └" + "─" * (MAX_BOARD_SIZE * 3) + "┘"
        lines.append(bottom_border)

        return "\n".join(lines)

    def to_ascii_no_previz(self) -> str:
        """
        Compact ASCII visualization with coordinates.
        """
        lines = []

        # Column header. {c:2} fills positions of characters with empty space until it get 2 characters
        header = "    " + " ".join(f"{c:2}" for c in range(1, MAX_BOARD_SIZE + 1))
        lines.append(header)

        # Top border
        top_border = "   ┌" + "─" * (MAX_BOARD_SIZE * 3) + "┐"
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
        bottom_border = "   └" + "─" * (MAX_BOARD_SIZE * 3) + "┘"
        lines.append(bottom_border)

        return "\n".join(lines)

    def add_hit_to_grid(self, hit: Hit):
        """
        Hit: [col,row,word,tiles,orientation]

        :param grid:
        :param hit:
        :return:
        """
        col = hit.col
        row = hit.row
        check_tiles_try = copy.deepcopy(hit.tiles)
        check_tiles = copy.deepcopy(hit.tiles)
        logging.debug("attempting to add the following hit to the grid: " + str(hit))

        grid_copy = copy.deepcopy(self)

        # let's try with the copy of the grid, because in case of fail we can remove everything that was partially added to the grid
        try:
            for letter in hit.word:
                cell = grid_copy.get_cell(col, row)
                logging.debug("Current (col,row): " + str(col) + "," + str(row) + ". Current cell value: " + cell.val + ". Current available tiles: " + str(
                    check_tiles_try))
                if not cell.val:
                    cell.val = letter.upper()
                    check_tiles_try.remove(letter)

                # if the hit is on the row, that means that the row is fix, then the next letter must be in col + 1
                if hit.orientation == ROW_LABEL:
                    col = col + 1
                else:
                    row = row + 1

            logging.debug("The new grid looks like this: \n" + grid_copy.to_ascii())

        except ValueError as e:
            logging.error("Adding hit: " + str(
                hit) + " to grid failed. Received the following error message. You either don't have the required tiles or you are trying to place a hit that doesn't fit: \n" + str(
                e) + "\n We have the current tiles " + str(check_tiles_try) + "and we are trying to remove the letter: " + str(letter) + "\nWe are also checking the cell: " + str(col) + ", " + str(row)   )
            raise

        # return the col,row to its initial position
        col = hit.col
        row = hit.row
        for letter in hit.word:
            logging.debug(
                "Current letter: \"" + letter + "\", Current (col,row): " + str(col) + "," + str(
                    row) + " current available tiles: " + str(check_tiles))
            cell = self.get_cell(col, row)
            if not cell.val:
                cell.val = letter.upper()
                check_tiles.remove(letter)
                cell.bold = True

            # if the hit is on the row, that means that the row is fix, then the next letter must be in col + 1
            if hit.orientation == ROW_LABEL:
                col = col + 1
            else:
                row = row + 1

        return self

    def find_all_hits(self, input_letters: str) -> (List[Hit],str):
        messages = []
        # If the grid is empty, we just check our letters
        hits = []
        if len(self.get_connected_components()) > 1:
            messages.append("This is not a valid Crossword game status, all words have to cross")
            logging.warning("[Find all hits] This is an invalid grid, it has more than one connected component.")
            return [],messages
        if len(self.get_connected_components()) == 0:
            logging.info("[Find all hits] Grid is empty, this is the first move.")
            hits = find_first_play_word(input_letters, load_word_universe_for_regex())

        grid_words_valid, messages = is_grid_wordwise_valid(self,None)
        if not grid_words_valid:
            return [],messages


        if len(self.get_connected_components()) == 1:
            for pos_row in range(1, MAX_BOARD_SIZE + 1):
                chain = self.get_chain(pos_row, ROW_LABEL)
                if not has_chain_content(chain):
                    continue

                # Check if we have disjoint pre-hits
                chain_list = get_single_chains_from_disjoint_pre_complex_hits(chain)
                for chain in chain_list:
                    logging.debug(
                        f"[Find all hits] [ROW {str(pos_row)}] Finding pre-hits with the letters: \"{input_letters}\" in the chain: " + str(
                            chain))
                    pre_hits = find_hits_with_constrain(input_letters, load_word_universe_for_regex(), chain)
                    logging.debug("[Find all hits] Found the following pre-hits in the rows: \n" + str(pre_hits))
                    # remember hits are: col, row, word, tiles, orientation AND prehits are: position, word, needed tiles
                    found_hits = [Hit(x[0], pos_row, x[1], x[2], ROW_LABEL) for x in pre_hits]
                    hits.extend(found_hits)

            for pos_col in range(1, MAX_BOARD_SIZE + 1):
                chain = self.get_chain(pos_col, COL_LABEL)
                if not has_chain_content(chain):
                    continue

                chain_list = get_single_chains_from_disjoint_pre_complex_hits(chain)
                for chain in chain_list:
                    logging.debug(f"[Find all hits] [COL {str(pos_col)}] Finding pre-hits with the letters: \"{input_letters}\" in the chain: " + str(chain))
                    pre_hits = find_hits_with_constrain(input_letters, load_word_universe_for_regex(), chain)
                    logging.debug("[Find all hits] Found the following pre-hits in the cols: \n" + str(pre_hits))
                    # remember hits are: col, row, word, tiles, orientation AND prehits are: position, word, needed tiles
                    found_hits = [Hit(pos_col, x[0], x[1], x[2], COL_LABEL) for x in pre_hits]
                    hits.extend(found_hits)

            if not hits:
                logging.debug("[Find all hits] Didn't find any hit")
                messages.append("This is weird, but, we didn't find any proposal with the current letters and board status.")
                return [],messages

            logging.debug("[Find all hits] None complex hits are: \n" + str(hits))

            #---  Checking Complex Hits  ---#
            # Try to find: in here we are going to take all the hits that require only one tile that lay on the same chain(row or col), then we perform the hit search again, if we get something, then we use it as a new hit.
            for pos in range(1, MAX_BOARD_SIZE + 1):
                complex_hits_row = complex_hit_check(self, hits, pos, ROW_LABEL, input_letters)
                complex_hits_col = complex_hit_check(self, hits, pos, COL_LABEL, input_letters)
                hits.extend(complex_hits_row)
                hits.extend(complex_hits_col)

        # Now that we have the hits, we evaluate them and validate them.
        valid_hits = []
        logging.info("[Find all hits] ---- Let's evaluate the hits found ----")
        for hit in hits:
            logging.info("[Find all hits] Evaluating the hit: " + str(hit) + " <---")
            if not is_hit_positionally_valid(hit, self):
                logging.debug("[Find all hits] This hit is in an invalid position")
                continue
            hit_word_valid, messages = is_grid_wordwise_valid(self, hit)
            if hit_word_valid:
                valid_hits.append(hit)
            else:
                logging.info("[Find all hits] This grid with the following hit is not valid, because a resulting word is not in the word universe. " + str(hit))

        for hit in valid_hits:
            if len(hit.tiles) == 7:
                logging.info("[Find all hits] 50 Points bonus for using 7 tiles")
                hit_score = evaluate_hit_points(self, hit, True)
            else:
                hit_score = evaluate_hit_points(self, hit, False)

            hit.points_per_letter = float(hit_score) / float(len(input_letters))
            messages = check_for_hints_in_hits(hit)
            hit.messages = messages


        # remove duplicates by doing a dictionary with custom key
        remove_duplicates_dict = {}
        for hit in valid_hits:
            custom_key = str(hit.col) + "_" + str(hit.row) + hit.word
            remove_duplicates_dict[custom_key] = hit

        hits_with_no_duplicated = [ val for key,val in remove_duplicates_dict.items()]


        hits_with_no_duplicated_sorted = sorted(
            hits_with_no_duplicated,
            key=lambda h: (
                # it is weird, but, True > False. Therefore if there are no messages, we have False, which is going to be less than any score, because any score is true
                len(h.messages) == 0,  # False (has messages) comes before True
                -(h.points_per_letter or 0.0)  # the minus symbol means higher points first
            )
        )

        return hits_with_no_duplicated_sorted,messages


    def get_list_of_chain_cells_with_not_cashed_elements(self):
        list_of_chain_cells = []
        for fixed_row in VALID_POSITIONS:
            temp_list = []
            not_cashed_tiles_number = 0
            for col in VALID_POSITIONS:
                cell = self.get_cell(col, fixed_row)
                if col > 1:
                    prev_cell_present = self.get_cell(col - 1, fixed_row).val
                else:
                    prev_cell_present = ""
                if col < 15:
                    next_cell_present = self.get_cell(col + 1, fixed_row).val
                else:
                    next_cell_present = ""

                temp_list.append(cell)
                # if there is a not cashed tile(there's a letter), that at the same time have at least one neighbor. that means that you can cash a word, because an isolated letter can't.
                if (not cell.cashed) and cell.val and (prev_cell_present or next_cell_present):
                    logging.debug("Found not cashed tile at: " + str(col) + "," + str(fixed_row))
                    not_cashed_tiles_number = not_cashed_tiles_number + 1
            if not_cashed_tiles_number > 0:
                list_of_chain_cells.append(temp_list)

        for fixed_col in VALID_POSITIONS:
            temp_list = []
            not_cashed_tiles_number = 0
            for row in VALID_POSITIONS:
                cell = self.get_cell(fixed_col, row)
                if row > 1:
                    prev_cell_present = self.get_cell(fixed_col, row - 1).val
                else:
                    prev_cell_present = ""
                if row < 15:
                    next_cell_present = self.get_cell(fixed_col, row + 1).val
                else:
                    next_cell_present = ""

                temp_list.append(cell)
                # if there is a not cashed tile(there's a letter), that at the same time have at least one neighbor. that means that you can cash a word, because an isolated letter can't.

                if (not cell.cashed) and cell.val and (prev_cell_present or next_cell_present):
                    logging.debug("Found not cashed tile at: " + str(fixed_col) + "," + str(row))
                    not_cashed_tiles_number = not_cashed_tiles_number + 1
            if not_cashed_tiles_number > 0:
                list_of_chain_cells.append(temp_list)


        return list_of_chain_cells


def check_for_hints_in_hits(hit: Hit) -> List[str]:
    count_vowels = 0
    count_i = 0
    count_u = 0
    messages = []
    for letter in hit.tiles:
        if letter in VOWELS:
            count_vowels = count_vowels + 1
        if letter == "U":
            count_u = count_u + 1
        if letter == "i":
            count_i = count_i

    if count_vowels >= 3:
        messages.append("This is a good hit to get rid of many vowels at once")

    if count_u >= 2:
        messages.append("This is a good hit to get rid of your Us, this is a tricky letter to work with")

    if count_i >= 2:
        messages.append("This is a good hit to get rid of your Is, this is a tricky letter to work with")


    return messages

def complex_hit_check(grid: Grid, hits: List[Hit], chain_pos: int, orientation: str, input_letters: str) -> List[Hit]:
    input_letters_with_1_size_hit_tiles_removed = copy.deepcopy(input_letters)
    grid_copy = copy.deepcopy(grid)

    """ Note: the chain_pos is where we check if there's going to be a Complex hit. for example: 
     if in the row 10, we have words in column orientation that are 1 tile long, that is going to locate the resultant
     complex hit on the 9th row or on the 11th row. Therefore we have to define whether we are starting from the existing
     word, or before it. 
     
     If data is the word already on the board, that means that otter starts after the 1-tile hits. Then the complex hit
     is on the row Y. 
     
     If otter is the word that was already on the board, then the complex hit is on row X.
     
     below we have to define which is the chain position according to this. 
     chain = grid_copy.get_chain(chain_pos, orientation)
     
     We have to check which is going to be the complex hit chain position. this can be done as simply as checking 
     if the cell with the position has something already there or not. 
     
     
      +---+---+---+---+---+---+---+
      |   |   |   |   |   |   |   |
      +---+---+---+---+---+---+---+
    X | d | a | t | a |   |   |   |
      +---+---+---+---+---+---+---+
    Y |   |   | o | t | t | e | r |
      +---+---+---+---+---+---+---+
      |   |   |   |   |   |   |   |
      +---+---+---+---+---+---+---+
     
    """
    sample_hit_orientation = None
    sample_hit_pos = None

    for hit in hits:
        logging.debug("[Complex hit check] Current hit: " + str(hit))
        if len(hit.tiles) == 1 and hit.row == chain_pos and hit.orientation == COL_LABEL:
            logging.debug("[Complex hit check] Adding the following hit (row-wise): " + str(hit))
            try:
                grid_copy.add_hit_to_grid(hit)
            except Exception as e:
                logging.debug("[Complex hit check] Attempted to add the hit " + str(
                    hit) + " to the grid to check if it could developed into a complex hit, but it failed because of: " + str(
                    e))
                return []
            if not grid_copy:
                return []
            if not sample_hit_orientation:
                sample_hit_orientation = hit.orientation
            if not sample_hit_pos:
                sample_hit_pos = hit.col

        if len(hit.tiles) == 1 and hit.col == chain_pos and hit.orientation == ROW_LABEL:
            logging.debug("[Complex hit check] Adding the following hit (col-wise): " + str(hit))
            try:
                grid_copy.add_hit_to_grid(hit)
            except Exception as e:
                logging.debug("[Complex hit check] Attempted to add the hit " + str(hit) + " to the grid to check if it could developed into a complex hit, but it failed because of: " + str(e))
                return []
            if not grid_copy:
                return []
            if not sample_hit_orientation:
                sample_hit_orientation = hit.orientation
            if not sample_hit_pos:
                sample_hit_pos = hit.row

    logging.debug("[Complex hit check] How does the grid looks like after adding the pre-complex-hits:\n" + grid_copy.to_ascii())
    if not sample_hit_pos:
        logging.debug("[Complex hit check] There are no elements to go after a complex hit, No sample hit was found")
        return []
    if not sample_hit_orientation:
        logging.debug("[Complex hit check] There are no elements to go after a complex hit, No sample hit was found")
        return []

    logging.debug("[Complex hit check]: The following sample_hit is going to help us determine the position of the complex_hit: Position: " + str(sample_hit_pos) + " and orientation: " + sample_hit_orientation)
    result_chain_pos = chain_pos
    if sample_hit_orientation == ROW_LABEL:
        sample_cell = grid.get_cell(sample_hit_pos,chain_pos)
        if sample_cell.val:
            result_chain_pos = result_chain_pos + 1
    else:
        sample_cell = grid.get_cell(sample_hit_pos,chain_pos)
        if sample_cell.val:
            result_chain_pos = result_chain_pos + 1

    chain = grid_copy.get_chain(result_chain_pos, orientation)

    if len(collapse_words_in_chain(chain)) > 1:
        # here we have to create a multiple chains
        logging.debug("[Complex hit check] This is a disjoint pre-complex-hit")
        chains = get_single_chains_from_disjoint_pre_complex_hits(chain)
    else:
        chains = [chain]


    output_hits = []
    for chain in chains:

        logging.debug("[Complex hit check] Attempting to find hits in the current chain: " + str(chain) +  " with the letters: " + input_letters_with_1_size_hit_tiles_removed)
        pre_hits = find_hits_with_constrain(input_letters_with_1_size_hit_tiles_removed, load_word_universe_for_regex(),
                                            chain)
        if not pre_hits:
            continue

        logging.debug("[Complex hit check] obtained the following pre-complex-hits: " + str(pre_hits))
        if orientation == ROW_LABEL:
            new_hits = [Hit(x[0], result_chain_pos, x[1], x[2], orientation) for x in pre_hits]
        else:
            new_hits = [Hit(result_chain_pos, x[0], x[1], x[2], orientation) for x in pre_hits]

        output_hits.extend(new_hits)


    logger = logging.getLogger(__name__)

    if logger.isEnabledFor(logging.DEBUG):
        for hit in output_hits:
            logging.debug("[Complex hit check] How the hit \"" + str(hit) + "\" would look like: \n" + grid_copy.to_ascii(hit))

    if output_hits:
        return output_hits
    else:
        return []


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

    # Update cashed attribute, all cells with a letter on them are already cashed
    for col in range(1, MAX_BOARD_SIZE + 1):
        for row in range(1, MAX_BOARD_SIZE + 1):
            cell = grid.get_cell(col, row)
            if cell.val:
                cell.cashed = True

    return grid


def find_hits_with_constrain(input_letters, word_universe, current_chain) -> List:
    """

    :param input_letters: Which letters I'm trying to fit in this column or row
    :param word_universe: this is a dictionary made by {"number of letters" -> [<List of words>]}
    :param current_chain: List of characters, that can come from a column or a row.
    :return: prehits: position, word, needed tiles
    """

    found_pre_word = "".join(current_chain).lower()

    if not found_pre_word:
        return []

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
    for max_letters in range(1,MAX_BOARD_SIZE):
        if max_letters not in word_universe:
            continue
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
                    pre_hit = (
                    find_hit_position(str(m.group()), len(needed_tiles), current_chain), str(m.group()), needed_tiles)
                    #Check if pre-hit is redundant, that means that the word is already on the board
                    single_chain_per_word_list = get_single_chains_from_disjoint_pre_complex_hits(current_chain)
                    for chain_per_word in single_chain_per_word_list:
                        if str(m.group()).lower() not in "".join(chain_per_word).lower():
                            #check if hit fits on the board
                            if pre_hit[0] + len(pre_hit[1]) - 1 <= 15:
                                hits.append(pre_hit)
                            else:
                                logging.warning("The word: " + pre_hit[
                                    1] + " does not fit on the board if it starts in the position: " + str(pre_hit[0]))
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
        logging.debug("Pre hits found in find hits with constrains: \n" + printable_hits)

    return hits


def find_first_play_word(letters: str, word_universe: Dict[int, str]) -> List[Hit]:
    """

    :rtype: object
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


def estimate_hit_points(grid: Grid, hit: Hit, points_per_letter: Optional[Dict[str, int]] = None) -> int:
    if not points_per_letter:
        load_points_per_letter()

    # Write the Hit on the Grid. Hit: [col,row,word,orientation]
    for letter in hit.word:
        pass


def is_hit_positionally_valid(hit: Hit, grid: Grid):
    logging.debug("Current hit: " + str(hit))
    if not hit.col:
        logging.debug("cols can't be empty ")
        return False
    if hit.col > 15:
        return False
    if hit.row > 15:
        return True
    if not hit.row:
        logging.debug("rows can't be empty")
        return False
    if not hit.word:
        return False
    if not hit.tiles:
        logging.warning("This shouldn't happen, the hit has no tile/chip list")
        return False
    if not hit.orientation:
        logging.warning("This shouldn't happen, the hit has no orientation")
        return False

    # _# Check if hit is not just floating over there. At least one letter of the hit must have an adjacent letter already on the board
    # add hit to copy of grid
    grid_copy = copy.deepcopy(grid)
    try:
        grid_copy.add_hit_to_grid(hit)
    except Exception as e:
        logging.debug("[Is this hit position valid?] Attempted to add the hit " + str(
            hit) + " to the grid to check if it could developed into a complex hit, but it failed because of: " + str(
            e))
        return False

    ccs = len(grid_copy.get_connected_components())

    if ccs > 1:
        logging.info("This hit is floating")
        return False
    else:
        return True


def is_grid_wordwise_valid(grid: Grid, hit: Optional[Hit]) -> (bool,List[str]):
    messages = []
    #_# check word validity
    # add hit to copy of grid
    grid_copy = copy.deepcopy(grid)
    if hit:
        grid_copy.add_hit_to_grid(hit)
    # evaluate whether all the words in rows and columns are valid
    words_found = []
    for pos in range(1, MAX_BOARD_SIZE + 1):
        words_found.extend(collapse_words_in_chain(grid_copy.get_chain(pos, ROW_LABEL)))
        words_found.extend(collapse_words_in_chain(grid_copy.get_chain(pos, COL_LABEL)))

    logging.debug("[Is grid wordwise valid?] Words founds: " + str(words_found))
    # we remove the 1 letters, they are allow to exist in any form.
    words_found_with_no_1_words = [w for w in words_found if len(w) > 1]

    logging.debug("[Is grid wordwise valid?] Words founds with no 1-words: " + str(words_found_with_no_1_words))

    word_universe_for_lookup = load_word_universe_for_lookup()
    for word in words_found_with_no_1_words:
        word_lower = word.lower()
        logging.debug(f"[Is grid wordwise valid?] Checking if word: {word_lower} exists in the word universe")
        if word_lower not in word_universe_for_lookup[len(word)]:
            logging.warning(f"[Is grid wordwise valid?] The word: {word_lower}, does exists in the word universe")
            messages.append(f"The word {word_lower} doesn't exist in our dictionary, we might be wrong though.")
            return False,messages

    return True,messages



def evaluate_hit_points(grid: Grid,hit: Hit,bonus_50: bool):
    # load points_per_letter
    points_per_letter = load_points_per_letter()
    #make copy of grid with hit added
    grid_copy = copy.deepcopy(grid)
    grid_copy.add_hit_to_grid(hit)

    # get chains to be cashed
    list_of_chain_cells_for_cashing = grid_copy.get_list_of_chain_cells_with_not_cashed_elements()

    groups_of_cells_for_cashing = []

    score_description = ""

    for chain_cell in list_of_chain_cells_for_cashing:
        logging.debug("Current cells chain: " + str([ f"{x.val},{x.col},{x.row}" for x in chain_cell]))
        cells_for_cashing = []
        # Get starting point for search
        starting_point = 0
        for search_pos,cell in enumerate(chain_cell):
            if cell.val and (not cell.cashed):
                starting_point = search_pos
                break

        # Start BFS for a new component
        queue = deque([starting_point])
        visited = set()
        while queue:
            logging.debug("Searching casheable item in the following positions: " + str(queue))
            search_pos = queue.popleft()
            if chain_cell[search_pos].val:
                cells_for_cashing.append(chain_cell[search_pos])
                visited.add(search_pos)
                if search_pos + 1 not in visited and 0 <= search_pos <= 13:
                    queue.append(search_pos + 1)
                if search_pos - 1 not in visited and 1 <= search_pos <= 14:
                    queue.append(search_pos - 1)

        logging.debug("found the following cells for cashing out: " + str([f"{x.val},{x.col},{x.row}" for x in cells_for_cashing]))
        groups_of_cells_for_cashing.append(cells_for_cashing)

    messages = []

    current_score = 0
    # here we get the scores
    for cells_for_cashing in groups_of_cells_for_cashing:
        multiply_bonus_2 = 0
        multiply_bonus_3 = 0
        partial_score = 0
        score_description = score_description + "----- Word break -----\n"
        for cell in cells_for_cashing:
            if cell.bonus and not cell.cashed:
                if cell.bonus in ["Triple word"]:
                    multiply_bonus_3 = multiply_bonus_3 + 1
                if cell.bonus in ["Double word"]:
                    multiply_bonus_2 = multiply_bonus_2 + 1

            # check triple letter
            if cell.bonus in ["Triple letter"]:
                partial_score = partial_score + (points_per_letter[cell.val])*3
                score_description = score_description + "Triple letter (" + cell.val + ") : " + str(points_per_letter[cell.val]) + " * 3\n"
            # check double letter
            elif cell.bonus in ["Double letter"]:
                partial_score = partial_score + (points_per_letter[cell.val]) * 2
                score_description = score_description + "Double letter (" + cell.val + ") : " + str(points_per_letter[cell.val]) + " * 2\n"
            else:
                partial_score = partial_score + points_per_letter[cell.val]
                score_description = score_description + "(" + cell.val + ") : " + str(points_per_letter[cell.val]) + "\n"

        # it is rare, but if your word extends two double word or triple word bonus, then you apply all of them
        if multiply_bonus_2 > 0:
            for i in range(multiply_bonus_2):
                partial_score = partial_score * 2
                score_description = score_description + "<Double word> : sub_total * 2\n"
        if multiply_bonus_3 > 0:
            for i in range(multiply_bonus_3):
                partial_score = partial_score * 3
                score_description = score_description + "<Triple word> : sub_total * 3\n"

        current_score = current_score + partial_score

    if bonus_50:
        current_score = current_score + 50
        score_description = score_description + "<All letter bonus> : total + 50\n"

    logging.debug("The score was calculated like this: \n" + score_description)

    return current_score


def render_grid_analysis(dict_grid: dict, input_letters: str) -> Dict:
    # convert dict that comes from the payload into a grid object
    grid = grid_from_json(dict_grid)

    logging.info("Received the following grid: \n" + grid.to_ascii() )

    # find all hits, inside find all we already check the grid valility
    hit_list,messages = grid.find_all_hits(input_letters)

    render_dict = {"results" : [],"status_messages" :messages}

    if not hit_list and messages:
        return render_dict

    # create a list json grids we are goin to display
    # we take only the first 10 hits, they are already sorted by relevancy
    for i,hit in enumerate(hit_list[:MAX_RENDERED_HITS]):
        grid_copy = copy.deepcopy(grid)
        grid_copy.add_hit_to_grid(hit)
        sub_object = {}
        sub_object["grid"] = grid_to_json(grid_copy)
        sub_object["points_per_tile"] = str(hit.points_per_letter)
        sub_object["highlights"] = str("\n".join(hit.messages))
        sub_object["word"] = hit.word
        sub_object["tiles"] = hit.tiles
        render_dict["results"].append(sub_object)

    return render_dict




if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
