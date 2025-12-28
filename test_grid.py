import unittest
from grid import Grid,grid_from_json_file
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
        row_12_chain = grid.get_chain(12, "row")
        self.assertEqual(row_12_chain, ["","","","I","N","S","I","S","T","","","","","",""])
        col_8_chain = grid.get_chain(8, "col")
        self.assertEqual(col_8_chain, ["","","","","","","","I","N","V","E","S","T","",""])

    def test_complex_hits(self):
        """
        Here we expect to have as a suggestion the hit "data","to" and "at"
        :return:
        """
        grid = grid_from_json_file("grid_sample_complex_hit.json")
        input_letters = "data"
        grid.to_ascii()


if __name__ == "__main__":
    unittest.main()