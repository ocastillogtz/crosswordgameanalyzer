from typing import List
import logging
MAX_BOARD_SIZE = 15
VALID_POSITIONS = list(range(1,MAX_BOARD_SIZE + 1))


def collapse_words_in_chain(chain: List[str]) -> List[str]:
    """
    We get a list of characters, 15 elements long, example: ["a","b","c","","","","a","b","c","","","","","",""]
    :param chain:
    :return:
    """
    # Starting with: ["a","b","c","","","","a","b","c","","","","","",""]
    # add all letters one after the other and if there is an empty space, we substitute the empty string, for a space
    pre_word = "".join([ x if x else " " for x in chain])
    # "abc   abc      " # split with empty parameter is going to remove the pre and post empty spaces and create a list
    # of words separated by an arbitrary number of space characters
    return pre_word.split()


def bold_char(c: str) -> str:
    """
    Gets an upper case character and returns it but in bold. This is only for displaying in the console not in the frontend
    uses the unicode of the character to finds its counterpart in bold.
    ord(character) returns the decimal value of that character in its encoding.
    chr(decimal) returns the character that corresponding to the number
    For example:
    "upper case A" == 65 (decimal), "upper case A bold" == 119808 (decimal)
    "upper case B" == 66 (decimal), "upper case B bold" == 119809 (decimal)
    "upper case C" == 67 (decimal), "upper case C bold" == 119810 (decimal)

    Therefore, we can assure that for the characters we are interested, A -> Z, the bold counterpart is always:
    ord("upper case bold A") - ord("upper case A") [which is: 119743] apart from other uppercase letters.


    :param c: Uppercase latin letter character
    :return: Uppercase latin letter character in bold
    """
    if "A" <= c <= "Z":
        return chr(ord(c) - ord("A") + ord("𝐀"))
    return c


def find_hit_position(word_match, number_of_tiles, chain):
    # we make everything uppercase
    chain = [element.upper() for element in chain]

    word_letter_number = len(word_match)
    # logging.debug("Find the position of the word: " + word_match + " in the chain: " + str(chain) + "\nThe number of tiles is: " + str(number_of_tiles) + ". The number of letters in the match word: " + str(word_letter_number))
    for pos_offset in VALID_POSITIONS:
        # logging.debug("sliding window position: " + str(pos_offset))
        temp_chain = ["", "", "", "", "", "", "", "", "", "", "", "", "", "", ""]

        # if the word that we are tying to match doesn't fit, then we go out
        if pos_offset + word_letter_number - 1 > 15:
            return 16

        # populate new sliding window word in chain
        for pos_minus_one, letter in enumerate(word_match):
            temp_chain[pos_minus_one + pos_offset - 1] = letter.upper()

        # logging.debug("the chain: " + str(temp_chain) + "\nmatches the chain: " + str(chain))
        """
        Match is in possition 6
                  1   2   3   4  5   6   7
                +---+---+---+---+--+---+---+--+--+--+
        possible| d | a | t | a |  |   |   |  |  |  |
                +---+---+---+---+--+---+---+--+--+--+
        existing|   |   |   |   |  | t | a |  |  |  |
                +---+---+---+---+--+---+---+--+--+--+

        expected matches = 2
        word letter number = 4 (data)
        number of tiles = 2 [I supposedly have 2 tiles to pay for this]
        """
        matches = 0
        for existing_element, possible_element in zip(chain, temp_chain):
            if existing_element and possible_element and existing_element == possible_element:
                matches = matches + 1
                if matches == word_letter_number - number_of_tiles:
                    return pos_offset

    return 16

def has_chain_content(chain: List[str]) -> bool:
    """
    If the chain doesn't have any letter, then return True
    :param chain:
    :return:
    """
    word_made_with_chain = "".join(chain)
    if word_made_with_chain:
        return True
    else:
        return False

def get_single_chains_from_disjoint_pre_complex_hits(chain) -> List[List[str]]:
    """
    given a list of characters, we want to return a list of lists of characters where all successive letters are in one chain
    For example:

    input:
    ['', '', '', '', '', '', '', 'N', 'O', '', 'H', 'O', 'O', '', '']

    output:
    [['', '', '', '', '', '', '', 'N', 'O', '', '', '', '', '', ''],
    ['', '', '', '', '', '', '', '', '', '', 'H', 'O', 'O', '', '']]

    :param chain:
    :return: list of chains
    """
    if not has_chain_content:
        return [chain]

    logging.debug("Converted the chain: \n" + str(chain))
    list_of_chains = []
    # we create the maximum amount of chains that can be in a list of chain, which is 8.
    for i in range(8):
        list_of_chains.append(['', '', '', '', '', '', '', '', '', '', '', '', '', '', ''])

    active_word = False
    chain_count = 0
    for chain_index,element in enumerate(chain):

        # this is when we switch to the next chain
        if active_word and not element:
            chain_count = chain_count + 1

        if element:
            list_of_chains[chain_count][chain_index] = element
            active_word = True

    output_list_of_chains = []
    for chain in list_of_chains:
        if "".join(chain):
            output_list_of_chains.append(chain)

    logging.debug("Into the chains:\n" + str(output_list_of_chains))

    return output_list_of_chains
