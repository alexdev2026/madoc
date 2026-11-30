import json
import requests

from . import json as local_json


def fetch():
    return json.dumps(requests.get('url')), local_json.loads()
