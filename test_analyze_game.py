import unittest
from word_universe import load_word_universe
from grid import find_first_play_word
import logging

class TestAnalyzeGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
    def test_find_hits_first_move(self):
        hits = find_first_play_word("edsnawp", load_word_universe())
        found = False
        for hit in hits:
            if hit.word.lower() == "spawned":
                found = True
        self.assertTrue(found,"Didn't found the appropiate hit: \"spawned\". For the input letters: \"e·d·s·n·a·w·p\"")

        hits = find_first_play_word("zzqqqqq", load_word_universe())
        found = False
        if hits:
            found = True
        self.assertFalse(found,"Found some hit. For the input letters: \"z·z·q·q·q·q·q\"")

        hits = find_first_play_word("zzzzzzz", load_word_universe())
        found = False
        for hit in hits:
            if hit.word.lower() == "zzz":
                found = True
        self.assertTrue(found,"Found the hit \"zzz\". For the input letters: \"z·z·z·z·z·z·z\"")


if __name__ == "__main__":
    unittest.main()