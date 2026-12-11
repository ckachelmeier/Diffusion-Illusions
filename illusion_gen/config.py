#Every setting of one run. The same names are used as generate() keyword arguments, batch config keys and (with dashes)
#command line options. No torch needed here, so configs can be checked before the model loads.
import dataclasses
import os
from dataclasses import dataclass
from typing import Optional

from .illusions import ILLUSION_SETTINGS, ILLUSIONS, Illusion, illusion_settings_used, resolve_illusion, view_index


class ConfigError(Exception):
    pass


#Used when a new run doesn't name its prompts (only fits 2-view illusions like twisting_squares and flip)
DEFAULT_PROMPTS = ["A cute bunny in a forest meadow Modern Disney style",
                   "A beautiful unicorn in a forest meadow Modern Disney style"]

DEFAULT_TARGET_VIEW = 'a'
DEFAULT_TARGET_WEIGHT = 1.0
DEFAULT_TARGET_BLUR = 4.0
DEFAULT_TARGET_DETAIL = 0.1

DEFAULT_IMAGE_SIZE = 256
IMAGE_SIZES = (256, 512) #Stable Diffusion 1.5 always sees 512x512: 256 images are stretched to it


@dataclass
class RunConfig:
    #What to make
    prompts: Optional[list] = None   #One prompt per view (image_a, image_b, ...). When resuming a run with a checkpoint, its saved prompts are used
    illusion: object = 'twisting_squares' #A name from illusions.ILLUSIONS, or an Illusion object with your own view functions
    squares: int = 5                 #twisting_squares only: a squares x squares grid
    transparencies: Optional[int] = None #hidden_characters only: how many transparencies, 2-8 (default 4). Takes one prompt per transparency plus one for the hidden picture
    overlay_brightness: Optional[float] = None #rotation_overlay / hidden_characters: brightness boost of stacked transparencies (default 3)
    printer_sim: Optional[bool] = None #rotation_overlay / hidden_characters: randomly vary contrast, brightness and ink darkness while training, so prints hold up (default false)
    negative_prompt: str = 'blurry ugly' #What you DON'T want to see
    steps: int = 5000                #Training steps to run (when resuming: how many MORE steps)
    image_size: Optional[int] = None #Width and height of each image in pixels: 256 (default) or 512. 512 needs a CUDA GPU with enough free memory
                                     #(checked before training); fixed for a run, so resuming uses the run's size

    #Training
    weights: Optional[list] = None   #Relative weight of each prompt; default depends on the illusion (twisting_squares: 1, 0.9)
    guidance_scale: float = 100
    noise_coef: float = 0.1
    lr: float = 1e-4                 #SGD learning rate
    max_step: int = 990              #Highest noise level used in training, out of 1000. Lower values (500-700) keep the composition of an init_image and only refine it
    min_step: int = 10
    seed: Optional[int] = None       #Set for repeatable runs

    #Settling: once the layout has formed, gradually lower the highest noise level and the learning rate so the image
    #stops shifting around and only refines its detail. Based on the absolute step, so resuming continues the schedule.
    settle: bool = True              #False = keep max_step and lr constant for the whole run
    settle_start: int = 1000         #Step where settling begins (full strength before it)
    settle_end: int = 4000           #Step where settling ends; the settled values are kept after it
    settle_max_step: int = 400       #Highest noise level used from settle_end on (never above max_step)
    settle_lr: float = 0.2           #Learning rate from settle_end on, as a fraction of lr

    #Starting point
    resume: Optional[str] = None     #Continue a stopped run in this folder (exact with checkpoint.pt; approximate restart from image_a.png without)
    init_image: Optional[str] = None #Retrain the network to reproduce this picture before training (e.g. an edited image_a.png)
    init_view: str = 'a'             #Which view init_image shows (b = an edited image_b.png)
    fit_steps: int = 1000            #Steps used to retrain the network to reproduce a picture

    #Target picture: train one view toward a picture instead of its prompt (pixel loss after blurring both)
    target_image: Optional[str] = None
    target_view: Optional[str] = None    #Default 'a'
    target_weight: Optional[float] = None #Default 1.0: the target view stays recognizable (~4% off the blurred picture) while the other views still form their subjects. ~3 = clean match, but the other views mostly lose theirs
    target_blur: Optional[float] = None   #Default 4.0 px (of 256). 0 = match every pixel
    target_detail: Optional[float] = None #Default 0.1: extra pull toward the unblurred picture, relative to the blurred one. Keeps fine detail from turning into noisy dots. Higher (0.3) = sharper target view; 0 = off

    #Output
    output_root: str = 'untracked'   #Runs are saved in <output_root>/<illusion>_runs/<name>
    name: Optional[str] = None       #Run folder name; default is the prompts joined with '-'
    save_interval: int = 50          #Save a progress frame and checkpoint every this many steps

    #Model and GPU memory
    model: str = 'stable-diffusion-v1-5/stable-diffusion-v1-5' #Or a dreambooth of SD 1.5. When resuming with a checkpoint, its saved model is used
    embeddings: Optional[list] = None #Textual inversion files (e.g. from train_embedding.py) whose tokens can be used in prompts. When resuming, the run's saved ones are used unless given
    half_precision: bool = True      #16-bit UNet/VAE: half the memory; False needs ~10 GB free GPU memory
    save_memory: object = 'auto'     #VAE gradient checkpointing: True, False, or 'auto' (on only if the GPU needs it)

    @classmethod
    def field_names(cls):
        return [f.name for f in dataclasses.fields(cls)]

    @classmethod
    def from_dict(cls, values, where='config'):
        #Build from a dict (e.g. a batch file entry), rejecting unknown keys so typos don't go unnoticed
        values = {str(k).replace('-', '_'): v for k, v in values.items()}
        unknown = sorted(set(values) - set(cls.field_names()))
        if unknown:
            raise ConfigError('%s: unknown setting(s) %s. Valid settings: %s' % (where, ', '.join(unknown), ', '.join(cls.field_names())))
        config = cls(**values)
        config.normalize(where)
        return config

    def normalize(self, where='config'):
        #Coerce types (YAML and the command line give strings, ints for floats, etc.) and check value ranges
        def fail(message):
            raise ConfigError('%s: %s' % (where, message))

        def number(name, kind, minimum=None, optional=False):
            value = getattr(self, name)
            if value is None and optional:
                return
            try:
                if isinstance(value, bool) or (kind is int and float(value) != int(float(value))):
                    raise ValueError
                value = kind(value)
            except (TypeError, ValueError):
                fail('%s must be a%s number, not %r' % (name, 'n integer' if kind is int else '', value))
            if minimum is not None and value < minimum:
                fail('%s must be at least %s, not %r' % (name, minimum, value))
            setattr(self, name, value)

        if self.prompts is not None:
            if isinstance(self.prompts, str) or not all(isinstance(p, str) for p in self.prompts):
                fail('prompts must be a list of strings, one per view, not %r' % (self.prompts,))
            self.prompts = list(self.prompts)
        if self.weights is not None:
            try:
                self.weights = [float(w) for w in self.weights]
            except (TypeError, ValueError):
                fail('weights must be a list of numbers, not %r' % (self.weights,))
            if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
                fail('weights must be non-negative and not all zero, not %r' % (self.weights,))

        if self.embeddings is not None:
            if isinstance(self.embeddings, str):
                self.embeddings = [self.embeddings]
            if not all(isinstance(p, str) for p in self.embeddings):
                fail('embeddings must be a list of file paths, not %r' % (self.embeddings,))
            self.embeddings = list(self.embeddings)

        number('steps', int, 0)
        number('squares', int, 1)
        number('transparencies', int, optional=True) #hidden_characters checks the range
        number('image_size', int, optional=True)
        if self.image_size is not None and self.image_size not in IMAGE_SIZES:
            fail('image_size must be %s, not %r' % (' or '.join(map(str, IMAGE_SIZES)), self.image_size))
        number('overlay_brightness', float, 0, optional=True)
        if self.printer_sim is not None and not isinstance(self.printer_sim, bool):
            fail('printer_sim must be true or false, not %r' % (self.printer_sim,))
        number('guidance_scale', float)
        number('noise_coef', float)
        number('lr', float, 0)
        number('max_step', int, 0)
        number('min_step', int, 0)
        number('seed', int, optional=True)
        number('settle_start', int, 0)
        number('settle_end', int, 0)
        number('settle_max_step', int, 0)
        number('settle_lr', float, 0)
        number('fit_steps', int, 0)
        number('target_weight', float, 0, optional=True)
        number('target_blur', float, 0, optional=True)
        number('target_detail', float, 0, optional=True)
        number('save_interval', int, 1)
        if not self.min_step <= self.max_step < 1000:
            fail('need min_step <= max_step < 1000, not min_step=%r, max_step=%r' % (self.min_step, self.max_step))
        if not isinstance(self.settle, bool):
            fail('settle must be true or false, not %r' % (self.settle,))
        if self.settle_end <= self.settle_start:
            fail('settle_end must be after settle_start, not settle_start=%r, settle_end=%r' % (self.settle_start, self.settle_end))
        if self.settle_max_step < self.min_step:
            fail('settle_max_step must be at least min_step (%r), not %r' % (self.min_step, self.settle_max_step))
        if not 0 < self.settle_lr <= 1:
            fail('settle_lr is a fraction of lr: it must be above 0 and at most 1, not %r' % (self.settle_lr,))

        if isinstance(self.save_memory, str):
            lowered = self.save_memory.lower()
            self.save_memory = {'auto': 'auto', 'on': True, 'true': True, 'off': False, 'false': False}.get(lowered, self.save_memory)
        if self.save_memory not in ('auto', True, False):
            fail("save_memory must be 'auto', true or false, not %r" % (self.save_memory,))
        if not isinstance(self.half_precision, bool):
            fail('half_precision must be true or false, not %r' % (self.half_precision,))

        if not isinstance(self.illusion, Illusion):
            try:
                resolve_illusion(self.illusion, **self.illusion_settings())
            except ValueError as e:
                fail(str(e))
            #Catch settings meant for another illusion type (squares is left alone: it has a default, so it's always set).
            #When resuming, the illusion comes from the checkpoint, so the runner checks this once it's read.
            for name in ('transparencies', 'overlay_brightness', 'printer_sim'):
                if self.resume is None and getattr(self, name) is not None and name not in illusion_settings_used(self.illusion):
                    users = [illusion for illusion, (_, used) in ILLUSIONS.items() if name in used]
                    fail('%s only applies to %s, not %s' % (name, ' and '.join(users), self.illusion))

    def illusion_settings(self):
        return {name: getattr(self, name) for name in ILLUSION_SETTINGS}

    def check(self, where='config'):
        #Checks that can be done without loading anything: files exist, prompt counts fit the illusion.
        #(When resuming with a checkpoint, prompts and the illusion come from the checkpoint, so they're checked later.)
        self.normalize(where)

        def fail(message):
            raise ConfigError('%s: %s' % (where, message))

        for name in ['init_image', 'target_image']:
            path = getattr(self, name)
            if path is not None and not os.path.isfile(path):
                fail('%s not found: %r' % (name, path))
        for path in self.embeddings or []:
            if not os.path.isfile(path):
                fail('embedding not found: %r' % path)
        if self.resume is not None and not os.path.isdir(self.resume):
            fail('run folder to resume not found: %r' % self.resume)

        illusion = resolve_illusion(self.illusion, **self.illusion_settings())
        try:
            view_index(self.init_view, illusion)
            if self.target_view is not None:
                view_index(self.target_view, illusion)
        except ValueError as e:
            fail(str(e))
        if self.resume is None:
            prompts = self.prompts if self.prompts is not None else DEFAULT_PROMPTS
            if len(prompts) != illusion.num_views:
                fail('%s needs %i prompts (one per view), got %i' % (illusion.name, illusion.num_views, len(prompts)))
        if self.weights is not None and len(self.weights) != illusion.num_views:
            fail('%s needs %i weights (one per view), got %i' % (illusion.name, illusion.num_views, len(self.weights)))

    def describe(self):
        #One line summary, for batch listings
        illusion = self.illusion.name if isinstance(self.illusion, Illusion) else self.illusion
        if self.resume is not None:
            return 'resume "%s" for %i more steps' % (os.path.normpath(self.resume), self.steps)
        prompts = self.prompts if self.prompts is not None else DEFAULT_PROMPTS
        extra = ' from "%s"' % self.init_image if self.init_image else ''
        extra += ' with target "%s"' % self.target_image if self.target_image else ''
        extra += ' at %ix%i' % (self.image_size, self.image_size) if self.image_size else ''
        return 'new %s, %i steps%s: %s' % (illusion, self.steps, extra, ' | '.join(prompts))
