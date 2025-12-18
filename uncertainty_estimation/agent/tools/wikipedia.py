from typing import Callable

import wikipedia


class WikiToolEnv:
    def __init__(self):
        self.page = None
        self.sentences = []

        self.lookup_keyword = None
        self.lookup_matches = []
        self.lookup_idx = 0

    # -------------------------------------------------
    # Tools
    # -------------------------------------------------

    def search(self, entity: str) -> str:
        try:
            page = wikipedia.page(entity, auto_suggest=False)
        except wikipedia.exceptions.DisambiguationError as e:
            return f"'{entity}' is ambiguous. Similar entities: {e.options[:5]}"
        except wikipedia.exceptions.PageError:
            suggestions = wikipedia.search(entity, results=5)
            return f"Could not find '{entity}'. Similar entities: {suggestions}"

        self.page = page
        self.sentences = self._split_sentences(page.content)

        self.lookup_keyword = None
        self.lookup_matches = []
        self.lookup_idx = 0

        return " ".join(self.sentences[:5])

    def lookup(self, keyword: str) -> str:
        if self.page is None:
            return "No page loaded. Use search first."

        if keyword != self.lookup_keyword:
            self.lookup_keyword = keyword
            self.lookup_matches = [
                s for s in self.sentences if keyword.lower() in s.lower()
            ]
            self.lookup_idx = 0

        if self.lookup_idx >= len(self.lookup_matches):
            return "No more results."

        result = self.lookup_matches[self.lookup_idx]
        self.lookup_idx += 1

        return f"(Result {self.lookup_idx} / {len(self.lookup_matches)}) {result}"

    # -------------------------------------------------
    # Utils
    # -------------------------------------------------

    @staticmethod
    def _split_sentences(text):
        sentences = []
        for paragraph in text.split("\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            for part in paragraph.split(". "):
                part = part.strip()
                if part:
                    if not part.endswith("."):
                        part += "."
                    sentences.append(part)
        return sentences


def get_wiki_tools() -> dict[str, Callable]:
    env = WikiToolEnv()

    def search(entity: str) -> str:
        """
        Searches the exact entity on Wikipedia and returns the first paragraph if it exists.
        If not, it will return some similar entities to search.
        """
        return env.search(entity)

    def lookup(keyword: str) -> str:
        """
        Returns the next sentence containing keyword in the current Wikipedia passage.
        """
        return env.lookup(keyword)

    # def search(entity: str) -> str:
    #     """
    #     Searches the exact entity on Wikipedia and returns the first paragraph if it exists.
    #     If not, it will return some similar entities to search.
    #     """
    #     return env.search(entity)

    # def lookup(keyword: str) -> str:
    #     """Returns the next sentence containing keyword in the current Wikipedia passage."""
    #     return env.lookup(keyword)

    return {
        "search": search,
        "lookup": lookup,
    }
