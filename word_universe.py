import logging
from typing import Optional
from collections import defaultdict
from pathlib import Path
from typing import List,Dict,Set
import json


#_ Here we initialize these global variables that are going to help us to not reload the data from the files once and once again.
_WORD_UNIVERSE_LOOKUP: Dict[int, Set[str]] | None = None
_WORD_UNIVERSE_REGEX: Dict[int, Set[str]] | None = None
_POINTS_PER_LETTER: Dict[str,int] | None = None

NOT_VALID_CHARACTERS = ["-","’"]

def load_points_per_letter(file_path: Optional[str] = None) -> Dict[str,int]:

    global _POINTS_PER_LETTER
    # if it have been already loaded, just return what you already have.
    if _POINTS_PER_LETTER is not None:
        return _POINTS_PER_LETTER

    if not file_path:
        logging.info("If no folder path was given, we use the current folder.")
        file_path = "points_per_letter.json"

    data = {}

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _POINTS_PER_LETTER = data

    return data


def load_word_universe_for_regex(folder_path: Optional[str] = None) -> Dict[int,str]:
    """
    Load all words from files in the given folder whose filenames contain
    the substring 'letters.txt', grouping words by their length.

    Parameters
    ----------
    folder_path : str
        Path to a folder containing text files with one word per line.

    Returns
    -------
    dict[int, str]
        Dictionary mapping word length to a newline-separated string of words.

        Example:
        {
            3: "adz\nazp\nbiz\ncoz",
            4: "ajar\najee\najis\ndjin"
        }
    """

    global _WORD_UNIVERSE_REGEX
    # if it have been already loaded, just return what you already have.
    if _WORD_UNIVERSE_REGEX is not None:
        return _WORD_UNIVERSE_REGEX

    if not folder_path:
        logging.info("If no folder path was given, we use the current folder.")
        folder_path = Path(__file__).parent / "word_universe"

    folder = Path(folder_path)

    if not folder.is_dir():
        logging.error("Path is not a directory: %s", folder)
        raise NotADirectoryError(f"Path is not a directory: {folder}")

    logging.info("Loading word universe from folder: %s", folder)

    # Temporary structure: length -> list of words
    words_by_length: dict[int, list[str]] = defaultdict(list)

    file_count = 0
    word_count = 0

    for file_path in folder.iterdir():
        if not file_path.is_file():
            logging.debug("Skipping non-file: %s", file_path)
            continue

        if "letters.txt" not in file_path.name:
            logging.debug("Skipping file (name does not match filter): %s", file_path.name)
            continue

        logging.debug("Reading file: %s", file_path)
        file_count += 1

        try:
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    word = line.strip()

                    if not word:
                        continue

                    if len(word) < 15 and "-" not in word:
                        words_by_length[len(word)].append(word.lower())
                        word_count += 1
                    else:
                        #logging.warning(f"You have the the invalid word \"{word}\" in the file: {file_path}")
                        pass
        except Exception as exc:
            logging.warning(
                "Failed to read file %s: %s",
                file_path,
                exc,
                exc_info=True,
            )

    logging.info(
        "Loaded %d words from %d files matching '*letters.txt*'",
        word_count,
        file_count,
    )

    universe = {
        length: "\n".join(words)
        for length, words in words_by_length.items()
    }

    _WORD_UNIVERSE_REGEX = universe

    return universe

def load_word_universe_for_lookup(
    folder_path: Optional[str] = None,
) -> Dict[int, Set[str]]:
    """
    Loads word universe optimized for fast lookup.

    - Default folder: 'word_universe'
    - Only files containing 'letters.txt' in the filename are loaded
    - The leading integer in the filename is treated as word length
      (e.g. '5_letters.txt')

    Returns:
        dict[int, set[str]]  -> {word_length: set(words)}
    """
    global _WORD_UNIVERSE_LOOKUP
    # if it have been already loaded, just return what you already have.
    if _WORD_UNIVERSE_LOOKUP is not None:
        return _WORD_UNIVERSE_LOOKUP

    if not folder_path:
        logging.info("If no folder path was given, we use the current folder.")
        folder_path = Path(__file__).parent / "word_universe"

    folder = Path(folder_path)

    if not folder.is_dir():
        logging.error("Path is not a directory: %s", folder)
        raise NotADirectoryError(f"Path is not a directory: {folder}")

    if not folder.exists():
        raise FileNotFoundError(f"Word universe folder not found: {folder}")

    universe: Dict[int, Set[str]] = {}

    for i in range(2,15):
        universe[i] = set()

    for file in folder.iterdir():
        if not file.is_file():
            continue

        name = file.name

        if "letters.txt" not in name:
            continue

        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                word = line.strip().lower()
                if not word:
                    continue

                if len(word) < 15 and "-" not in word:
                    universe[len(word)].add(word)
                else:
                    #logging.warning(f"You have the the invalid word \"{word}\" in the file: {file}")
                    pass
    _WORD_UNIVERSE_LOOKUP = universe

    return universe