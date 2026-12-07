"""Vision-based functional tester for the CREST-03-OPT3-DISP-SC02C display board.

Reads a photo (or camera frame) of the board, finds the 16x2 character LCD,
decodes every character cell dot-by-dot against the HD44780 ROM font, checks
the DC-BUS (red) and +5V (green) indicator LEDs, and judges the result against
a test plan (pixel test, character test, LED test, key test).

Entry point: display_tester.inspector.inspect_image
"""

__version__ = "1.0.0"
