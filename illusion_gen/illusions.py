#Illusion types. An illusion is one or more learnable images ("layers") seen several ways ("views"); each view is
#trained toward its own prompt. A view is a function from the layer tensors (each [3, H, W]) to an image tensor, so
#you can make your own. With one layer, a view just takes that image:
#
#    Illusion('mirror', [lambda img: img, lambda img: img.flip(2)], ['the original image', 'the mirrored image'])
#
#With more layers, each view gets them all, e.g. two transparencies stacked, the top one flipped:
#
#    Illusion('stack', [lambda a, b: overlay([a, b]), lambda a, b: overlay([a, b.flip(2)])], layers=2)
#
#Pass it to generate(illusion=...). Views must be differentiable (rotations, flips, crops, products, ... are).
#No torch import is needed here: views only call tensor methods, and config validation can load this module cheaply.
import random
from dataclasses import dataclass, field

VIEW_LETTERS = 'abcdefghijklmnopqrstuvwxyz' #Views are named image_a, image_b, ... in output files and options

DEFAULT_OVERLAY_BRIGHTNESS = 3.0


@dataclass
class Illusion:
    name: str               #Also names the output folder: untracked/<name>_runs
    views: list             #One function per prompt: layer tensors [3, H, W] -> view tensor [3, H, W]
    descriptions: list = None   #Human-readable description of each view, for printouts
    default_weights: list = None #Relative weight of each prompt, if the run doesn't set weights
    params: dict = field(default_factory=dict) #Settings that shape the views, saved in checkpoints
    layers: int = 1         #Number of learnable images the views are made from
    layer_descriptions: list = None #Human-readable description of each layer, for printouts
    save_layers: bool = None #Save each layer as layer_1.png, ... and show the layers in progress images.
                             #Default: when there's more than one layer. Off when the layers are already views.
    train_views: list = None #Optional views used for the Stable Diffusion steps instead of views, e.g. with random
                             #augmentation. views are still used for saved images and the target picture.
    num_features: int = 256 #Fourier features per layer network. Each layer keeps SIZE*SIZE*2*num_features floats on the GPU

    def __post_init__(self):
        if self.descriptions is None:
            self.descriptions = ['view %s' % VIEW_LETTERS[i] for i in range(len(self.views))]
        if self.default_weights is None:
            self.default_weights = [1] * len(self.views)
        if self.layer_descriptions is None:
            self.layer_descriptions = ['layer %i' % (i + 1) for i in range(self.layers)]
        if self.save_layers is None:
            self.save_layers = self.layers > 1
        if self.train_views is None:
            self.train_views = self.views

    @property
    def num_views(self):
        return len(self.views)

    @property
    def output_dir_name(self):
        return self.name + '_runs'


def rotate_tiles(image, num_divisions, inverse=False):
    #Rotate each square of a num_divisions x num_divisions grid by 90 degrees, alternating direction in a checker pattern
    num_channels, height, width = image.shape
    tile_size = width // num_divisions
    tiles_x = width // tile_size
    tiles_y = height // tile_size

    #Start from a copy, so any leftover edge pixels (when the size isn't divisible by num_divisions) stay put instead of turning black
    output = image.clone()
    direction = -1 if inverse else 1 #inverse=True undoes the twist

    for x in range(tiles_x):
        for y in range(tiles_y):
            tile = image[:, y*tile_size:(y+1)*tile_size, x*tile_size:(x+1)*tile_size]
            tile = tile.rot90(direction if (x + y) % 2 == 0 else -direction, [1, 2])
            output[:, y*tile_size:(y+1)*tile_size, x*tile_size:(x+1)*tile_size] = tile
    return output


def overlay(layers, brightness=DEFAULT_OVERLAY_BRIGHTNESS, printer_sim=False):
    #What you see when transparencies are stacked on a light: each one lets through a fraction of the light (multiply),
    #then a brightness boost (stacked prints are dark), squashed back into 0..1 by tanh.
    #printer_sim: randomly vary contrast, brightness and how dark the darkest ink is, like different printers and
    #lights would, so the result doesn't depend on a perfect print. Only used for training steps.
    exponent = 1
    if printer_sim:
        exponent = random.uniform(.5, 1)
        brightness = random.uniform(1, 5)
        black = random.uniform(0, .5)
        layers = [layer + (black - layer) * random.random() for layer in layers] #Blend each toward a gray "black" level
    output = brightness
    for layer in layers:
        output = output * layer ** exponent
    return output.clamp(0, 99).tanh()


def twisting_squares(squares=5):
    return Illusion(
        name='twisting_squares',
        views=[lambda img: img, lambda img: rotate_tiles(img, squares)],
        descriptions=['the original image', 'image_a, with its squares twisted'],
        default_weights=[1, 0.9],
        params=dict(squares=squares),
    )


def flip():
    return Illusion(
        name='flip',
        views=[lambda img: img, lambda img: img.rot90(2, [1, 2])],
        descriptions=['the right-side up image', 'image_a, upside down'],
    )


def rotate():
    #One image that shows a different prompt at each quarter turn (for overlaid transparencies, see rotation_overlay)
    return Illusion(
        name='rotate',
        views=[lambda img, k=k: img.rot90(k, [1, 2]) for k in range(4)],
        descriptions=['the original image', 'image_a, rotated 90 degrees', 'image_a, rotated 180 degrees', 'image_a, rotated 270 degrees'],
    )


def rotation_overlay(overlay_brightness=DEFAULT_OVERLAY_BRIGHTNESS, printer_sim=False):
    #Two transparencies: lay the top one over the bottom one and turn it a quarter at a time to see four pictures
    def make_views(sim):
        return [lambda bottom, top, k=k: overlay([bottom, top.rot90(k, [1, 2])], overlay_brightness, sim) for k in range(4)]
    return Illusion(
        name='rotation_overlay',
        views=make_views(False),
        train_views=make_views(printer_sim),
        descriptions=['bottom x top', 'bottom x top rotated 90 degrees', 'bottom x top rotated 180 degrees', 'bottom x top rotated 270 degrees'],
        layers=2,
        layer_descriptions=['the bottom transparency', 'the top transparency (rotate it over the bottom one)'],
        params=dict(overlay_brightness=overlay_brightness, printer_sim=printer_sim),
        num_features=128, #As in the notebook: half the GPU memory per layer
    )


DEFAULT_TRANSPARENCIES = 4
MAX_TRANSPARENCIES = 8 #Each one is another layer network on the GPU, and the stack gets darker with every sheet


def hidden_characters(transparencies=DEFAULT_TRANSPARENCIES, overlay_brightness=DEFAULT_OVERLAY_BRIGHTNESS, printer_sim=False):
    #Several transparencies (default four), each a picture of its own; stacked together they show one more, hidden picture
    n = transparencies
    if isinstance(n, bool) or not isinstance(n, int) or not 2 <= n <= MAX_TRANSPARENCIES:
        raise ValueError('transparencies must be a whole number from 2 to %i, not %r' % (MAX_TRANSPARENCIES, n))
    def make_views(sim):
        return [lambda *layers, i=i: layers[i] for i in range(n)] + [lambda *layers: overlay(list(layers), overlay_brightness, sim)]
    return Illusion(
        name='hidden_characters',
        views=make_views(False),
        train_views=make_views(printer_sim),
        descriptions=['transparency %i' % (i + 1) for i in range(n)] + ['all %i stacked: the hidden picture' % n],
        layers=n,
        layer_descriptions=['transparency %i (image_%s)' % (i + 1, VIEW_LETTERS[i]) for i in range(n)],
        save_layers=False, #image_a, image_b, ... already are the layers: print those
        params=dict(transparencies=n, overlay_brightness=overlay_brightness, printer_sim=printer_sim),
        num_features=128,
    )


#name -> (function that builds the illusion, the illusion settings it takes). Add new illusion types here.
#Illusion settings are RunConfig settings that shape the views; they're saved with the run and restored when resuming.
ILLUSIONS = {
    'twisting_squares' : (twisting_squares , ('squares',)),
    'flip'             : (flip             , ()),
    'rotate'           : (rotate           , ()),
    'rotation_overlay' : (rotation_overlay , ('overlay_brightness', 'printer_sim')),
    'hidden_characters': (hidden_characters, ('transparencies', 'overlay_brightness', 'printer_sim')),
}
ILLUSION_SETTINGS = ('squares', 'transparencies', 'overlay_brightness', 'printer_sim') #Every setting any illusion takes


def illusion_settings_used(name):
    return ILLUSIONS[name][1] if name in ILLUSIONS else ()


def resolve_illusion(illusion, **settings):
    #Accepts an illusion name (plus illusion settings; None or unused ones are ignored) or a ready-made Illusion
    if isinstance(illusion, Illusion):
        return illusion
    if illusion not in ILLUSIONS:
        raise ValueError('Unknown illusion %r. Choose one of: %s' % (illusion, ', '.join(ILLUSIONS)))
    make, used = ILLUSIONS[illusion]
    return make(**{k: v for k, v in settings.items() if k in used and v is not None})


def view_index(letter, illusion):
    index = VIEW_LETTERS.find(letter) if isinstance(letter, str) and len(letter) == 1 else -1
    if not 0 <= index < illusion.num_views:
        raise ValueError('View %r does not exist: %s has views %s' % (letter, illusion.name, ', '.join(VIEW_LETTERS[:illusion.num_views])))
    return index
