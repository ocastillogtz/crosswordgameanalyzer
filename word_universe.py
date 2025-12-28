import logging
from typing import Optional
from collections import defaultdict
from pathlib import Path
from typing import List,Dict

def load_word_universe(folder_path: Optional[str] = None) -> Dict[int,str]:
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
                for line_number, line in enumerate(f, start=1):
                    word = line.strip()

                    if not word:
                        continue

                    words_by_length[len(word)].append(word)
                    word_count += 1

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

    return {
        length: "\n".join(words)
        for length, words in words_by_length.items()
    }