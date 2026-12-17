import zlib

from pkg import fast
from pkg._speedups import escape

try:
    from pkg._optional import parse
except ImportError:
    from pkg.fallback import parse

print(zlib.compress(b''), fast.run(), escape(''), parse())
