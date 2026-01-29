import unittest
from word_universe import load_word_universe_for_regex
from grid import find_first_play_word,grid_from_json_file,complex_hit_check,Hit,find_hits_with_constrain,evaluate_hit_points
from all_purpose import find_hit_position,get_single_chains_from_disjoint_pre_complex_hits
from word_universe import load_word_universe_for_regex
import logging

class TestAnalyzeGame(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)
    def test_find_hits_first_move(self):
        hits = find_first_play_word("edsnawp", load_word_universe_for_regex())
        found = False
        for hit in hits:
            if hit.word.lower() == "spawned":
                found = True
        self.assertTrue(found,"Didn't found the appropiate hit: \"spawned\". For the input letters: \"e·d·s·n·a·w·p\"")

        hits = find_first_play_word("zzqqqqq", load_word_universe_for_regex())
        found = False
        if hits:
            found = True
        self.assertFalse(found,"Found some hit. For the input letters: \"z·z·q·q·q·q·q\"")

        hits = find_first_play_word("zzzzzzz", load_word_universe_for_regex())
        found = False
        for hit in hits:
            if hit.word.lower() == "zzz":
                found = True
        self.assertTrue(found,"Found the hit \"zzz\". For the input letters: \"z·z·z·z·z·z·z\"")

    def test_find_hits_with_constrain_1(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        current_chain = grid.get_chain(10,"row")
        prehits = find_hits_with_constrain("behaing", load_word_universe_for_regex(), current_chain)
        found = False
        for prehit in prehits:
            if prehit[1] == "behaving":
                found = True
                break
        self.assertTrue(found)

    def test_find_hits_with_constrain_2(self):
        grid = grid_from_json_file("grid_sample_skip_hit_test.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        current_chain = grid.get_chain(10,"row")
        prehits = find_hits_with_constrain("behaing", load_word_universe_for_regex(), current_chain)
        found = False
        for prehit in prehits:
            if prehit[1] == "behaving":
                found = True
                break
        self.assertTrue(found)

    def test_find_hits_with_constrain_3(self):
        grid = grid_from_json_file("grid_sample_skip_hit_test.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        current_chain = grid.get_chain(1,"row")
        prehits = find_hits_with_constrain("behaing", load_word_universe_for_regex(), current_chain)
        found = False
        for prehit in prehits:
            if prehit[1] == "behaving":
                found = True
                break
        self.assertFalse(found)

    def test_find_hits_with_constrain_4(self):
        grid = grid_from_json_file("grid_sample_disjoint_simple_hit.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        current_chain = grid.get_chain(13,"col")
        prehits = find_hits_with_constrain("IDT", load_word_universe_for_regex(), current_chain)
        found = False
        for prehit in prehits:
            if prehit[1] == "deft":
                found = True
                break
        self.assertFalse(found)
        found = False
        for prehit in prehits:
            if prehit[1] == "idem":
                found = True
                break
        self.assertFalse(found)

    def test_find_hits_with_constrain_5(self):
        grid = grid_from_json_file("grid_sample_complex_hit_test_disjoint_hits.json")
        logging.debug("Test third complex hit")
        hit_a = Hit(8,8,"IN",["N"],"row")
        grid.add_hit_to_grid(hit_a)
        hit_b = Hit(8,9,"NO",["O"],"row")
        grid.add_hit_to_grid(hit_b)
        current_chain = grid.get_chain(9, "col")
        prehits = find_hits_with_constrain("OHPIA", load_word_universe_for_regex(), current_chain)
        found = False
        for prehit in prehits:
            print(prehit)
            if prehit[1] == "piano":
                found = True
                break
        self.assertTrue(found)


    def test_complex_hit_1(self):
        grid = grid_from_json_file("grid_sample_complex_hit.json")
        logging.debug("Test first complex hit")
        logging.debug("Starting grid:\n" + grid.to_ascii())
        hit_a = Hit(3,4,"TO",["T"],"col")
        hit_b = Hit(4,4,"AT",["A"],"col")
        hits = [hit_a,hit_b]
        logging.debug("The hits previous" + str(hits))
        hits = complex_hit_check(grid,hits,4,"row","datamrp")
        logging.debug("The hits afterwards" + str(hits))

    def test_complex_hit_2(self):
        # Now we do it for an even complexer hit
        grid = grid_from_json_file("grid_sample_even_complexer_hit.json")
        logging.debug("Test second complex hit")
        logging.debug("Starting grid:\n" + grid.to_ascii())
        hit_a = Hit(8,7,"TO",["T"],"col")
        hit_b = Hit(9,7,"OR",["O"],"col")
        hit_c = Hit(10,7,"ER",["E"],"col")
        hit_d = Hit(11,7,"AI",["A"],"col")
        hits = [hit_a, hit_b, hit_c,hit_d]
        logging.debug("The hits previous" + str(hits))
        hits = complex_hit_check(grid,hits,7,"row","toea")
        logging.debug("The hits afterwards" + str(hits))

    def test_complex_hit_3(self):
        # we have to check the following complex hit
        # disjoint pre-complex-hit. for example the word INVEST as vertical, might overlap with IN, NO, V-, EH, SO, TO in horizontal,
        # then you could suggest a hit like: PIANO, for the top word, and for the bottom one the word HOOP
        grid = grid_from_json_file("grid_sample_complex_hit_test_disjoint_hits.json")
        logging.debug("Test third complex hit")
        hit_a = Hit(8,8,"IN",["N"],"row")
        hit_b = Hit(8,9,"NO",["O"],"row")
        hit_c = Hit(8,11,"EH",["H"],"row")
        hit_d = Hit(8,12,"SO",["O"],"row")
        hit_e = Hit(8,13,"TO",["O"],"row")
        hits = [hit_a, hit_b, hit_c,hit_d,hit_e]
        logging.debug("The hits previous" + str(hits))
        hits = complex_hit_check(grid, hits, 8, "col", "NOOHPIA")
        logging.debug("The hits afterwards" + str(hits))


    def test_find_hit_position(self):
        word_match = "data"
        chain = ["","","t","a","","","","","","","","","","",""]
        pos = find_hit_position(word_match, 2,chain)
        self.assertEqual(1,pos)

        word_match = "patata"
        chain = ["", "", "t", "a", "", "", "", "", "", "", "", "", "", "", ""]
        pos = find_hit_position(word_match, 4, chain)
        self.assertEqual(1,pos)

        word_match = "mouse"
        chain = ["", "", "", "", "u", "s", "e", "", "", "", "", "", "", "", ""]
        pos = find_hit_position(word_match, 2, chain)
        self.assertEqual(3,pos)

        word_match = "mouse"
        chain = ["", "", "", "", "", "", "", "", "", "", "", "", "", "s", "e"]
        pos = find_hit_position(word_match, 3, chain)
        self.assertEqual(11,pos)

        word_match = "anti"
        chain = ['', '', '', '', '', '', 'a', 'n', '', '', '', 't', '', '', '']
        pos = find_hit_position(word_match, 1, chain)
        self.assertEqual(16,pos)

        word_match = "otter"
        chain =  ['', '', '', '', '', '', '', '', '', '', '', '', 'o', 't', 't']
        pos = find_hit_position(word_match, 2, chain)
        self.assertEqual(16,pos)

    def test_find_all_hits(self):
        grid = grid_from_json_file("grid_sample1ok.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        input_letters = "behaing"
        hits = grid.find_all_hits(input_letters)
        print("FOund the following number of hits: " + str(len(hits)))
        for hit in hits:
            print(hit)

    def test_find_all_hits_include_disjoint_chains(self):
        grid = grid_from_json_file("grid_sample_disjoint_simple_hit.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        # try to find words: IDEM and DEFT
        input_letters = "IDT"
        hits = grid.find_all_hits(input_letters)
        print("Found the following number of hits: " + str(len(hits)))
        for hit in hits:
            print(hit)

    def test_get_single_chains_from_disjoint_pre_complex_hits(self):
        chain = ['', 'a', 'b', 'c', '', '', 'q', 'w', 'e', '', '', 'a', 's', 'd', '']
        chains = get_single_chains_from_disjoint_pre_complex_hits(chain)
        ok_sample = [['', 'a', 'b', 'c', '', '', '', '', '', '', '', '', '', '', ''], ['', '', '', '', '', '', 'q', 'w', 'e', '', '', '', '', '', ''], ['', '', '', '', '', '', '', '', '', '', '', 'a', 's', 'd', '']]
        self.assertEqual(ok_sample,chains)
        chain = ['a', 'b', '', 'c', 'd', '', 'e', 'f', '', 'g', 'h', '', 'i', 'j', '']
        ok_sample = [['a', 'b', '', '', '', '', '', '', '', '', '', '', '', '', ''], ['', '', '', 'c', 'd', '', '', '', '', '', '', '', '', '', ''], ['', '', '', '', '', '', 'e', 'f', '', '', '', '', '', '', ''], ['', '', '', '', '', '', '', '', '', 'g', 'h', '', '', '', ''], ['', '', '', '', '', '', '', '', '', '', '', '', 'i', 'j', '']]
        chains = get_single_chains_from_disjoint_pre_complex_hits(chain)
        self.assertEqual(ok_sample,chains)

    def test_eval_hit_1(self):
        grid = grid_from_json_file("grid_sample_disjoint_simple_hit_test_cashed_or_not.json")
        logging.debug("Grid:\n" + grid.to_ascii())
        score = evaluate_hit_points(grid,False)
        self.assertEqual(8, score)
    def test_eval_hit_2(self):
        grid = grid_from_json_file("grid_sample_complex_hit.json")

        logging.debug("Starting grid:\n" + grid.to_ascii())
        hit_a = Hit(1,4,"DATA",["D","A","T","A"],"row")

        grid.add_hit_to_grid(hit_a)

        score = evaluate_hit_points(grid,False)
        print(score)
        self.assertEqual(20, score)
    def test_eval_hit_3(self):
        grid = grid_from_json_file("grid_sample_test_very_high_score.json")

        logging.debug("Testing grid:\n" + grid.to_ascii())


        score = evaluate_hit_points(grid,True)
        print(score)
        self.assertEqual(86, score)


if __name__ == "__main__":
    unittest.main()