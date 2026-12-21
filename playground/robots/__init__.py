"""Robot registry. Add a robot by writing a Robot subclass and listing it here."""
from .g1 import G1
from .go1 import Go1
from .ur5e import UR5e
from .x2 import X2

ROBOTS = {"g1": G1, "go1": Go1, "ur5e": UR5e, "x2": X2}
