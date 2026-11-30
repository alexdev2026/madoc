from utils import clean_data


def process(data: str) -> str:
    """Validate then normalize input."""
    if not data:
        raise ValueError("Empty input")
    return clean_data(data)
