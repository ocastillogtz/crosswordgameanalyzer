import unittest
from word_universe import load_word_universe
import logging

class TestWordUniverseLoading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)


    def test_complex_hits(self):
        """
        Here we expect to have as a suggestion the hit "data","to" and "at"
        :return:
        """
        word_universe = load_word_universe()
        self.assertFalse(1 in word_universe)
        self.assertTrue(2 in word_universe)
        self.assertTrue(3 in word_universe)
        self.assertTrue(4 in word_universe)
        self.assertTrue(5 in word_universe)
        self.assertTrue(7 in word_universe)
        self.assertTrue(9 in word_universe)
        self.assertTrue(11 in word_universe)
        self.assertTrue(13 in word_universe)
        self.assertTrue(14 in word_universe)




if __name__ == "__main__":
    unittest.main()
