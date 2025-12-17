from pydantic import Field


def get_secret_word(key: int = Field(description="key to a secret word")) -> str | None:
    """Returns a secret word if the key is correct"""
    if key == 42:
        return "Madagascar"
    else:
        return None
