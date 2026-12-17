from . import helpers
from .helpers import connect
from ..utils import clean


def run():
    return connect(), clean(), helpers.close()
