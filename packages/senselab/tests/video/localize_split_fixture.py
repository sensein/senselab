"""The videos of the split tests: at the packaged settings the engine refuses one whole and takes each half.

720p at 2 fps costs 880 tokens a second (22x40 patches of 32 px, one for every two frames), so 41.3 s are 36 960 tokens
of the 32 768 one request may hold, and a half about 18 500.
"""

from fractions import Fraction

SIZE = (1280, 720)
RATE = 30
"""The videos' frame rate, at which every instant of `FPS` is a frame's time."""
FRAMES = 1239
FPS = "2"
END_S, CUT_S = Fraction(FRAMES, RATE), Fraction(41, 2)
"""The videos' length, and the instant nearest its middle (20.65 s), where the backend splits them."""
INSTANTS = (83, 41, 42)
"""The frames sent for a whole video and for its halves."""
