import b


def ping(n):
    """Call pong until n hits zero."""
    return b.pong(n - 1) if n else 0
