def clean_data(data: str) -> str:
    """Strip and lowercase text."""
    # Normalize whitespace and capitalization
    return data.strip().lower()
