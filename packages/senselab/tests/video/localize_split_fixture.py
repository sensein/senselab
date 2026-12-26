"""The videos of the split tests: at the packaged settings the engine refuses one whole and takes each half.

720p at 2 fps costs 720 tokens a second (20x36 patches of 32 px, for every two frames), so 41.3 s are 30 240 video
tokens, more than the engine's encoder cache holds of one video (25 088), and a half is 15 120.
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
