"""Shared palette for all manuscript figures, including the appendix."""
from matplotlib.colors import to_rgb, to_hex

INK = "#142E44"
SUB = "#466073"
BLUE = "#25577B"
TEAL = "#08796F"
ORANGE = "#B45128"
SLATE = "#635E79"   # Fourth category only
OCHRE = "#92702A"   # Fifth category only
GRID = "#DBE4E8"
NEUTRAL = "#F7F9FA"
DIVERGING = [ORANGE, NEUTRAL, BLUE]


def tint(color, amount):
    """Mix a color with white, keeping the specified fraction of pigment."""
    return to_hex([1 - amount * (1 - x) for x in to_rgb(color)])


def text_on(bg):
    """Select dark ink or white by relative luminance on filled cells."""
    def luminance(color):
        return sum(w * (v / 12.92 if v <= .04045 else ((v + .055) / 1.055)**2.4)
                   for v, w in zip(to_rgb(color), (.2126, .7152, .0722)))
    lum = luminance(bg)
    return "white" if 1.05 / (lum + .05) > (lum + .05) / (luminance(INK) + .05) else INK
