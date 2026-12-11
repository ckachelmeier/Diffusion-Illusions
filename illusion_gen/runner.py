#One training run: generate() for calling from Python, run() for a ready-made RunConfig
import dataclasses
import itertools
import math
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import rp
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .checkpoints import CURRENT_TARGET_WEIGHT_SCALE, OLD_TARGET_WEIGHT_FACTOR, load_checkpoint, save_checkpoint
from .config import (DEFAULT_IMAGE_SIZE, DEFAULT_PROMPTS, DEFAULT_TARGET_BLUR, DEFAULT_TARGET_DETAIL, DEFAULT_TARGET_VIEW,
                     DEFAULT_TARGET_WEIGHT, ConfigError, RunConfig)
from .env import fix_colorama
from .illusions import DEFAULT_TRANSPARENCIES, ILLUSION_SETTINGS, ILLUSIONS, VIEW_LETTERS, Illusion, resolve_illusion, view_index
from .image_network import (checkpoint_layers, fit_to_picture, load_picture, load_state, make_image_network, network_memory_gib,
                            state_for_checkpoint)
from .model import STEP_MEMORY_GIB, encode_prompts, get_model

fix_colorama() #Also when generate() is called from your own script, not just from generate.py

#Target picture calibration: an SD step's pixel gradient is about as large as the target loss's gradient at a scale of
#6.5e5 with every pixel off by 0.1. At that strength the other view never forms its subject, so weight 1 is 3% of it.
#In 700-step tests (apple target, unicorn prompt, blur 4, detail 0.1), 3% gave a recognizable apple with visible
#unicorns in the other view; 10% gave a clean apple and no unicorn.
TARGET_LOSS_SCALE = 6.5e5 / OLD_TARGET_WEIGHT_FACTOR

MAX_RUN_NAME_LENGTH = 150 #Keeps paths under Windows' 260 character limit


@dataclass
class RunResult:
    output_folder: str
    start_step: int
    end_step: int      #Total training steps the run has after this session
    interrupted: bool  #Stopped early with Ctrl+C (the image was still saved)


def generate(prompts=None, illusion='twisting_squares', steps=5000, **options):
    """Train an illusion and save it. Returns a RunResult.

    prompts:  one prompt per view of the illusion (twisting_squares and flip have 2, rotate and rotation_overlay 4,
              hidden_characters one per transparency plus one: 5 with the default 4 transparencies)
    illusion: a name from illusions.ILLUSIONS, or an Illusion with your own view functions (see illusions.py)
    steps:    training steps (when resuming: how many more)
    options:  any other RunConfig setting (see config.py), e.g. negative_prompt, resume, init_image, target_image, seed
    """
    return run(RunConfig.from_dict(dict(prompts=prompts, illusion=illusion, steps=steps, **options), where='generate()'))


def check_gpu_memory(illusion, image_size, half_precision, save_memory):
    #Stop before training when a large image size won't fit in the free GPU memory: otherwise Windows silently spills
    #into system RAM (each step 3-7x slower) or the run runs out of memory partway. Call with the model loaded.
    free_gib = (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30
    networks_gib = network_memory_gib(illusion.layers, image_size, illusion.num_features)
    step_gib = STEP_MEMORY_GIB[half_precision, save_memory is not False] #The least a step needs: with save_memory unless it's turned off
    needed_gib = (networks_gib + step_gib) * 1.15 #The same headroom get_model allows for allocator overhead
    print('    %ix%i needs about %.1f GB of GPU memory for training (%i layer network(s) %.1f GB + Stable Diffusion step %.1f GB + 15%% headroom); %.1f GB free'
          % (image_size, image_size, needed_gib, illusion.layers, networks_gib, step_gib, free_gib))
    if free_gib < needed_gib:
        suggestions = ['use image_size %i' % DEFAULT_IMAGE_SIZE]
        if illusion.layers > 2:
            suggestions.append('use fewer layers')
        if not half_precision:
            suggestions.append('turn half_precision on')
        if save_memory is False:
            suggestions.append('set save_memory to auto')
        suggestions.append('close other programs using the GPU')
        raise ConfigError('Not enough free GPU memory for image_size %i: needs about %.1f GB, %.1f GB free. Try: %s.'
                          % (image_size, needed_gib, free_gib, '; '.join(suggestions)))


def timestamp():
    #ISO 8601 local time in the basic format (no colons, which Windows doesn't allow in file names), e.g. 20261121T135501
    return datetime.now().strftime('%Y%m%dT%H%M%S')


def new_output_folder(output_root, illusion, prompts, name=None):
    #Named after the prompts (or the given name), with characters Windows doesn't allow in file names removed
    run_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '', name if name else '-'.join(prompts))
    run_name = run_name[:MAX_RUN_NAME_LENGTH].strip(' .') or 'run'
    folder = os.path.normpath(os.path.join(output_root, illusion.output_dir_name, run_name))
    if os.path.exists(folder):
        folder = base = folder + '_' + timestamp()
        counter = 2
        while os.path.exists(folder): #Only if two runs start within the same second
            folder = '%s_%i' % (base, counter)
            counter += 1
    os.makedirs(os.path.join(folder, 'frames'))
    return folder


def run(config: RunConfig) -> RunResult:
    config.check()
    c = dataclasses.replace(config) #Work on a copy; the caller's config stays as given

    if c.seed is not None:
        random.seed(c.seed)
        np.random.seed(c.seed)
        torch.manual_seed(c.seed)

    #Settings a checkpoint can override
    prompts, negative_prompt, model_name = c.prompts, c.negative_prompt, c.model
    embeddings = [os.path.abspath(path) for path in c.embeddings] if c.embeddings else None #Absolute: saved in checkpoints
    illusion_spec = c.illusion
    illusion_settings = {name: getattr(c, name) for name in ILLUSION_SETTINGS} #squares, overlay_brightness, ...
    init_image, init_view = c.init_image, c.init_view
    target_image, target_view, target_weight, target_blur, target_detail = c.target_image, c.target_view, c.target_weight, c.target_blur, c.target_detail

    image_size = c.image_size
    checkpoint = None
    if c.resume is not None:
        checkpoint = load_checkpoint(c.resume)
        if checkpoint is not None:
            if image_size not in (None, checkpoint['image_size']):
                raise ConfigError('%r is %ix%i; image_size can\'t change when resuming, not to %r' % (c.resume, checkpoint['image_size'], checkpoint['image_size'], image_size))
            image_size = checkpoint['image_size']
            if c.prompts is not None and c.prompts != checkpoint['prompts']:
                print('Note: using the prompts saved with this run, not the ones given.')
            prompts, negative_prompt = checkpoint['prompts'], checkpoint['negative_prompt']
            saved_illusion = checkpoint['illusion']
            if isinstance(illusion_spec, Illusion) and illusion_spec.name == saved_illusion:
                pass #The caller passed this run's custom illusion again
            elif saved_illusion in ILLUSIONS:
                illusion_spec = saved_illusion
                saved_params = checkpoint['illusion_params']
                if 'squares' in saved_params:
                    illusion_settings['squares'] = saved_params['squares'] #The run's geometry can't change
                if saved_illusion == 'hidden_characters':
                    saved_count = saved_params.get('transparencies', DEFAULT_TRANSPARENCIES) #Older checkpoints: always 4
                    if illusion_settings['transparencies'] not in (None, saved_count):
                        raise ConfigError('%r has %i transparencies; that can\'t change when resuming, not to %r' % (c.resume, saved_count, illusion_settings['transparencies']))
                    illusion_settings['transparencies'] = saved_count
                for name in ('overlay_brightness', 'printer_sim'):
                    if illusion_settings[name] is None and name in saved_params:
                        illusion_settings[name] = saved_params[name] #Kept unless given
            else:
                raise ConfigError('%r uses the custom illusion %r: pass that Illusion object as illusion to resume it' % (c.resume, saved_illusion))
            if checkpoint['model_name']:
                model_name = checkpoint['model_name']
            if checkpoint['embeddings'] and embeddings is None:
                embeddings = checkpoint['embeddings'] #The saved prompts may use their tokens
                missing = [path for path in embeddings if not os.path.isfile(path)]
                if missing:
                    raise ConfigError('This run uses embedding(s) that are no longer there: %s. Pass embeddings with their new location.' % ', '.join(missing))
            print('Resuming from checkpoint at step %i' % checkpoint['step'])
            saved_target = checkpoint['target']
            if saved_target is not None and target_image is None:
                #Keep using the run's target picture, unless a different one is given
                target_image = saved_target['path']
                if target_view   is None: target_view   = saved_target['view']
                if target_weight is None:
                    target_weight = saved_target['weight']
                    if 'weight_scale' not in saved_target:
                        target_weight *= OLD_TARGET_WEIGHT_FACTOR
                        print('Converted target weight %s from an older checkpoint to the current scale: %.3g' % (saved_target['weight'], target_weight))
                if target_blur   is None: target_blur   = saved_target['blur']
                if target_detail is None: target_detail = saved_target.get('detail', 0.0) #Older checkpoints had no detail term
        else:
            if resolve_illusion(illusion_spec, **illusion_settings).layers > 1:
                raise ConfigError('%r has no checkpoint.pt: runs of illusions with several layers can only be resumed from one' % c.resume)
            if init_image is None:
                init_image, init_view = os.path.join(c.resume, 'image_a.png'), 'a'
                if not os.path.exists(init_image):
                    raise ConfigError('%r has no checkpoint.pt or image_a.png to resume from' % c.resume)
            print('This run has no checkpoint, so the network will be retrained to reproduce %r (an approximate restart).' % init_image)
            print('WARNING: Older runs did not save their settings. The given prompts, illusion and squares will be used,')
            print('         so make sure they match this run!')
    if prompts is None:
        prompts = DEFAULT_PROMPTS

    if image_size is None:
        image_size = DEFAULT_IMAGE_SIZE
    if image_size > DEFAULT_IMAGE_SIZE and not torch.cuda.is_available():
        raise ConfigError('image_size %i needs a CUDA GPU (none found); use image_size %i' % (image_size, DEFAULT_IMAGE_SIZE))

    illusion = resolve_illusion(illusion_spec, **illusion_settings)
    for name in ('transparencies', 'overlay_brightness', 'printer_sim'):
        if getattr(c, name) is not None and name not in illusion.params:
            raise ConfigError('%s does not apply to %s' % (name, illusion.name))
    if len(prompts) != illusion.num_views:
        raise ConfigError('%s needs %i prompts (one per view), got %i' % (illusion.name, illusion.num_views, len(prompts)))
    weights = c.weights if c.weights is not None else illusion.default_weights
    if len(weights) != illusion.num_views:
        raise ConfigError('%s needs %i weights (one per view), got %i' % (illusion.name, illusion.num_views, len(weights)))
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum() * len(weights)

    target_index = None
    if target_image is not None:
        if not os.path.exists(target_image):
            raise ConfigError('Target picture not found: %r' % target_image)
        target_image  = os.path.abspath(target_image) #Saved in checkpoints, so resuming works from any directory
        target_view   = target_view   if target_view   is not None else DEFAULT_TARGET_VIEW
        target_weight = target_weight if target_weight is not None else DEFAULT_TARGET_WEIGHT
        target_blur   = target_blur   if target_blur   is not None else DEFAULT_TARGET_BLUR
        target_detail = target_detail if target_detail is not None else DEFAULT_TARGET_DETAIL
        target_index  = view_index(target_view, illusion)
        if init_image is None and checkpoint is None:
            init_image, init_view = target_image, target_view #Start a new run from the target picture, rather than from noise
    if init_image is not None and not os.path.exists(init_image):
        raise ConfigError('Picture not found: %r' % init_image)
    init_index = view_index(init_view, illusion)

    print()
    illusion_details = ', '.join('%s %s' % (name, value) for name, value in illusion.params.items())
    print('Illusion: %s%s' % (illusion.name, ' (%s)' % illusion_details if illusion_details else ''))
    print('Image size: %ix%i' % (image_size, image_size))
    if illusion.layers > 1:
        print('Layers: %s' % '; '.join(illusion.layer_descriptions))
    print('Negative prompt:', repr(negative_prompt))
    print('Prompts:')
    for i, prompt in enumerate(prompts):
        unused = '   (not used: image_%s follows the target picture)' % VIEW_LETTERS[i] if i == target_index else ''
        print('    image_%s = %r%s' % (VIEW_LETTERS[i], prompt, unused))
    if target_image is not None:
        print('Target picture for image_%s: %r  (weight %s, blur %s px, detail %s)' % (target_view, target_image, target_weight, target_blur, target_detail))

    s = get_model(model_name, c.half_precision, c.save_memory, embeddings)
    device = s.device
    if image_size > DEFAULT_IMAGE_SIZE:
        check_gpu_memory(illusion, image_size, c.half_precision, c.save_memory)
    labels = encode_prompts(s, prompts, negative_prompt)

    try:
        images = [make_image_network(device, illusion.num_features, image_size) for _ in range(illusion.layers)] #One network per layer
        if checkpoint is not None:
            if len(checkpoint['images']) != illusion.layers:
                raise ConfigError('The checkpoint has %i layer(s), but %s has %i' % (len(checkpoint['images']), illusion.name, illusion.layers))
            for image, state in zip(images, checkpoint['images']):
                load_state(image, state)
        parameters = lambda: itertools.chain(*[image.parameters() for image in images])
        def layer_images():
            if checkpoint_layers(image_size) and torch.is_grad_enabled():
                #Recompute activations in the backward pass instead of keeping them (see checkpoint_layers)
                return [activation_checkpoint(image, use_reentrant=False) for image in images]
            return [image() for image in images]
        #Each returns the current layers seen through one view. train_views may add random augmentation (printer_sim).
        views       = [lambda view=view: view(*layer_images()) for view in illusion.views]
        train_views = [lambda view=view: view(*layer_images()) for view in illusion.train_views]

        if init_image is not None:
            if illusion.layers > 1:
                print('Note: %s has %i layers, so many combinations of them can reproduce the picture; the fit finds one of them.' % (illusion.name, illusion.layers))
            fit_to_picture(parameters(), views[init_index], init_image, c.fit_steps, device, image_size)

        optim = torch.optim.SGD(parameters(), lr=c.lr) #Plain SGD has no internal state, so saving the networks alone is enough to resume exactly

        def blur(img):
            if target_blur <= 0:
                return img
            sigma = target_blur * image_size / DEFAULT_IMAGE_SIZE #target_blur is in pixels of a 256 image, so it means the same at any size
            kernel_size = 2 * int(np.ceil(3 * sigma)) + 1
            return TF.gaussian_blur(img, kernel_size=kernel_size, sigma=sigma)

        if target_index is not None:
            target_picture = load_picture(target_image, device, image_size)
            target_blurred = blur(target_picture)

        def target_step():
            #Instead of a Stable Diffusion step, the target view gets a plain pixel loss toward the picture (after blurring both),
            #plus optionally toward its full detail. The gradient flows back through the view into the same network the other views use.
            view = views[target_index]()
            loss = F.mse_loss(blur(view), target_blurred)
            if target_detail:
                loss = loss + target_detail * F.mse_loss(view, target_picture)
            loss = target_weight * TARGET_LOSS_SCALE * loss
            loss.backward()

        def target_error():
            #Average difference between the blurred target view and the blurred target picture, from 0 to 1
            with torch.no_grad():
                return (blur(views[target_index]()) - target_blurred).abs().mean().item()

        def sd_step(index):
            s.train_step(labels[index].embedding, train_views[index]()[None],
                         noise_coef=c.noise_coef * weights[index], guidance_scale=c.guidance_scale)

        def display_image():
            #The views in a row, then (if the illusion saves them) the layers in a row below
            tiles = [rp.as_numpy_image(view()) for view in views]
            if illusion.save_layers:
                tiles += [rp.as_numpy_image(layer) for layer in layer_images()]
            return rp.tiled_images(tiles, length=len(views), border_thickness=0)

        s.max_step = c.max_step
        s.min_step = c.min_step
        settled_max_step = min(c.max_step, c.settle_max_step)

        def settle_schedule(step):
            #Highest noise level and learning rate factor for a step: full strength until settle_start, then a smooth
            #(cosine) decline to the settled values at settle_end, which are kept after it
            if not c.settle or step <= c.settle_start:
                return c.max_step, 1.0
            progress = min(1.0, (step - c.settle_start) / (c.settle_end - c.settle_start))
            eased = (1 - math.cos(math.pi * progress)) / 2
            return round(c.max_step + (settled_max_step - c.max_step) * eased), 1 + (c.settle_lr - 1) * eased

        if c.resume is not None:
            #Continue in the same folder, numbering new frames after the existing ones
            output_folder = os.path.normpath(c.resume)
            frames_folder = os.path.join(output_folder, 'frames')
            os.makedirs(frames_folder, exist_ok=True)
            existing_frames = [int(m.group(1)) for f in os.listdir(frames_folder) for m in [re.fullmatch(r'ims_(\d+)\.png', f)] if m]
            frame_index = max(existing_frames) + 1 if existing_frames else 0
            start_step = checkpoint['step'] if checkpoint is not None else frame_index * c.save_interval #Older runs: estimated from the frames
        else:
            output_folder = new_output_folder(c.output_root, illusion, prompts, c.name)
            frame_index = 0
            start_step = 0

        if target_index is not None:
            #Shows what the target view is actually matched against
            rp.save_image(rp.as_numpy_image(target_blurred), os.path.join(output_folder, 'target_blurred.png'))

        saved_target = None if target_image is None else dict(path=target_image, view=target_view, weight=target_weight, weight_scale=CURRENT_TARGET_WEIGHT_SCALE,
                                                              blur=target_blur, detail=target_detail)

        def checkpoint_now(step):
            save_checkpoint(output_folder, [state_for_checkpoint(image) for image in images], step, prompts, negative_prompt, illusion, model_name, saved_target, embeddings, image_size)

        def save_progress(step):
            nonlocal frame_index
            with torch.no_grad():
                im = display_image()
            rp.save_image(im, os.path.join(output_folder, 'frames', 'ims_%04i.png' % frame_index))
            rp.save_image(im, os.path.join(output_folder, 'latest.png')) #Open this file to watch progress
            frame_index += 1
            checkpoint_now(step)

        def save_final(step):
            with torch.no_grad():
                for i, view in enumerate(views):
                    rp.save_image(rp.as_numpy_image(view()), os.path.join(output_folder, 'image_%s.png' % VIEW_LETTERS[i]))
                if illusion.save_layers:
                    for i, layer in enumerate(layer_images()):
                        rp.save_image(rp.as_numpy_image(layer), os.path.join(output_folder, 'layer_%i.png' % (i + 1)))
                rp.save_image(display_image(), os.path.join(output_folder, 'final.png'))
            checkpoint_now(step)
            print()
            print('Saved results to folder:', repr(os.path.abspath(output_folder)))
            for i, description in enumerate(illusion.descriptions):
                print('    image_%s.png = %s' % (VIEW_LETTERS[i], description))
            if illusion.save_layers:
                for i, description in enumerate(illusion.layer_descriptions):
                    print('    layer_%i.png = %s' % (i + 1, description))
            if illusion.layers > 1:
                print('    Print the %s on transparency film to make the real thing.' % ('layer_N.png files' if illusion.save_layers else 'image_a..image_%s files' % VIEW_LETTERS[illusion.layers - 1]))
            if target_index is not None:
                print('    image_%s differs from the blurred target picture by %.1f%% on average (see target_blurred.png)' % (target_view, 100 * target_error()))
            print('Continue this run later with:')
            print('    python generate.py 1000 --resume "%s"' % output_folder)

        print()
        print('Training steps %i to %i' % (start_step, start_step + c.steps))
        print('Every %i steps we save an image in the form [%s], where' % (c.save_interval, ', '.join('image_' + VIEW_LETTERS[i] for i in range(len(views)))))
        for i, description in enumerate(illusion.descriptions):
            print('    image_%s = (%s)' % (VIEW_LETTERS[i], description))
        if illusion.save_layers:
            print('    with the layers below them: %s' % ', '.join(illusion.layer_descriptions))
        if c.settle:
            current_max_step, current_lr_factor = settle_schedule(start_step)
            print('Settling from step %i to %i: highest noise level %i -> %i, learning rate x1 -> x%s (now: %i, x%.2g)'
                  % (c.settle_start, c.settle_end, c.max_step, settled_max_step, c.settle_lr, current_max_step, current_lr_factor))
        print('Watch progress in:', os.path.abspath(os.path.join(output_folder, 'latest.png')))
        print()
        print('Press Ctrl+C at any time to stop early and save the current image')
        print()
        print('Please expect this to take quite a while to get good images! The longer you wait the better they\'ll be')

        #Save the starting point: the random initial image of a new run, or the reproduced picture after a restart
        if start_step == 0 or init_image is not None:
            save_progress(start_step)

        display_eta = rp.eta(c.steps, title='Status') if c.steps else None
        other_indices = [i for i in range(len(views)) if i != target_index]
        completed = start_step #Number of finished training steps
        interrupted = False
        try:
            for iter_num in range(start_step, start_step + c.steps):
                display_eta(iter_num - start_step) #Print the remaining time
                s.max_step, lr_factor = settle_schedule(iter_num)
                for group in optim.param_groups:
                    group['lr'] = c.lr * lr_factor #Applies to the target picture's pull too, so the balance between views stays the same
                if target_index is None:
                    #Train a randomly chosen view toward its prompt
                    sd_step(random.randrange(len(views)))
                else:
                    #Every step: pull the target view toward the picture (cheap), and train another view toward its prompt
                    target_step()
                    sd_step(random.choice(other_indices))
                optim.step()
                optim.zero_grad()
                completed = iter_num + 1
                if not completed % c.save_interval:
                    save_progress(completed)
        except KeyboardInterrupt:
            interrupted = True
            print()
            print('Interrupted early after %i steps' % completed)

        save_final(completed)
        #Clean up the progress display now; if it's left for Python's shutdown, rp prints a harmless but alarming traceback
        del display_eta
        return RunResult(output_folder=output_folder, start_step=start_step, end_step=completed, interrupted=interrupted)
    finally:
        if device.type == 'cuda':
            torch.cuda.empty_cache()
