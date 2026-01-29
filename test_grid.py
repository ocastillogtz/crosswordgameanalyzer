import unittest
from grid import Grid,grid_from_json_file,Hit,collapse_words_in_chain, is_hit_positionally_valid,is_grid_wordwise_valid
import logging


class TestGridValidity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)


    def test_empty_grid_is_valid(self):
        grid = grid_from_json_file("default_grid.json")
        self.assertTrue(grid.is_valid())

    def test_single_isolated_letter_is_invalid(self):
        grid = grid_from_json_file("default_grid.json")

        # Place a single letter
        cell = grid.get_cell(8, 8)
        cell.val = "A"

        self.assertFalse(grid.is_valid())

    def test_two_connected_letters_are_valid(self):
        grid = grid_from_json_file("default_grid.json")

        grid.get_cell(8, 8).val = "A"
        grid.get_cell(9, 8).val = "B"

        self.assertTrue(grid.is_valid())

    def test_two_separate_components_is_invalid(self):
        grid = grid_from_json_file("default_grid.json")

        grid.get_cell(8, 8).val = "A"
        grid.get_cell(9, 8).val = "B"

        grid.get_cell(1, 1).val = "C"
        grid.get_cell(1, 2).val = "D"

        self.assertFalse(grid.is_valid())

    def test_if_ok_grid_from_file_is_valid(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        self.assertTrue(grid.is_valid())
    def test_if_ng_grid_from_file_is_not_valid(self):
        grid = grid_from_json_file("grid_sample3ng.json")
        self.assertFalse(grid.is_valid())

    def test_get_chain(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug(grid.to_ascii())
        row_12_chain = grid.get_chain(12, "row")
        self.assertEqual(row_12_chain, ["","","","I","N","S","I","S","T","","","","","",""])
        col_8_chain = grid.get_chain(8, "col")
        self.assertEqual(col_8_chain, ["","","","","","","","I","N","V","E","S","T","",""])


    def test_add_hit_to_grid_1(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Starting grid:\n" + grid.to_ascii())
        test_hit = Hit(8,10,"VENT",["E","N","T"],"row")
        logging.debug("Proposed Hit:\n" + grid.to_ascii(test_hit))
        grid.add_hit_to_grid(test_hit)
        logging.debug("Consolidated hit:\n" + grid.to_ascii())
        row_10_chain = grid.get_chain(10, "row")
        self.assertEqual(row_10_chain, ["", "", "", "", "", "", "", "V", "E", "N", "T", "", "", "", ""])

    def test_add_hit_to_grid_2(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Starting grid:\n" + grid.to_ascii())
        test_hit = Hit(col=13, row=5, word='BAIT', tiles=['B', 'A', 'I'], orientation='row')
        logging.debug("Proposed Hit:\n" + grid.to_ascii(test_hit))
        with self.assertRaises(Exception):
            grid.add_hit_to_grid(test_hit)


    def test_collapse_words(self):
        chain = ["M","E","","","","","","","","V","E","S","T","",""]
        words = collapse_words_in_chain(chain)
        self.assertEqual(words,["ME","VEST"])
        chain = ["M","E","","","T","O","","","B","E","","","L","E"]
        words = collapse_words_in_chain(chain)
        self.assertEqual(words,["ME","TO","BE","LE"])

    def test_is_hit_positionally_valid(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Evaluating grid:\n" + grid.to_ascii())
        test_hit_1 = Hit(8,10,"vent",["e","n","t"],"row")
        self.assertTrue(is_hit_positionally_valid(test_hit_1,grid))
        test_hit_2 = Hit(10,10,"vent",["e","n","t"],"row")
        self.assertFalse(is_hit_positionally_valid(test_hit_2,grid))


    def test_is_grid_wordwise_valid(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Starting grid:\n" + grid.to_ascii())
        test_hit = Hit(8,10,"vent",["e","n","t"],"row")
        self.assertTrue(is_grid_wordwise_valid(grid, test_hit))
        test_hit = Hit(8,10,"veyto",["e","y","t","o"],"row")
        self.assertFalse(is_grid_wordwise_valid(grid, test_hit))


    def test_get_list_of_chain_cells_with_not_cashed_elements_1(self):
        grid = grid_from_json_file("grid_sample_disjoint_simple_hit_test_cashed_or_not.json")
        logging.debug("Testing grid:\n" + grid.to_ascii())
        list_of_chains_for_cashing = grid.get_list_of_chain_cells_with_not_cashed_elements()

        for element_list in list_of_chains_for_cashing:
            print("------------------------")
            for element in element_list:
                print(element)



if __name__ == "__main__":
    unittest.main()