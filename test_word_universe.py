import unittest
from word_universe import load_word_universe_for_regex,load_word_universe_for_lookup
import logging
import re

class TestWordUniverseLoading(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)


    def test_word_universe_for_regex_hits(self):
        """
        Here we expect to have as a suggestion the hit "data","to" and "at"
        :return:
        """
        word_universe = load_word_universe_for_regex()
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
        letters = "spheral"
        pattern_string = rf"\b[{letters}]{{2,}}\b"
        hits = []
        for m in re.finditer(pattern_string, word_universe[7]):
            hits.append(m.group())
        self.assertTrue("spheral" in hits)

        letters = "opnia"
        pattern_string = rf"\b[{letters}]{{2,}}\b"
        hits = []
        for m in re.finditer(pattern_string, word_universe[5]):
            hits.append(m.group())
        self.assertTrue("piano" in hits)


    def test_load_word_universe_for_lookup(self):
        word_universe = load_word_universe_for_lookup()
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
        word = "TOOL"
        self.assertTrue(word.lower() in word_universe[len(word)])
        word = "abrAsiveness"
        self.assertTrue(word.lower() in word_universe[len(word)])
        word = "bighorns"
        self.assertTrue(word.lower() in word_universe[len(word)])
        word = "piano"
        self.assertTrue(word.lower() in word_universe[len(word)])


if __name__ == "__main__":
    unittest.main()
