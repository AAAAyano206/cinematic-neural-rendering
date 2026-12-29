"""After fetch.py download just the aligned geometry needed by moving.py."""
from screen import central_catalogue,extract,HERE
import hashlib
car='2024_07_05_16_24_36'
member=central_catalogue('0-200')[car]['export_refined.obj']
data=extract('0-200',member)
assert hashlib.sha256(data).hexdigest()=='72047435a39e5008dcee08ecf2c1ea3dc2a207c9b9601c5e6db2851e8583fb2d'
(HERE/'samples'/car/'export_refined.obj').write_bytes(data)
