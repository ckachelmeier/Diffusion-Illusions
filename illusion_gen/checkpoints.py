#checkpoint.pt in each run folder: the image network plus the settings needed to continue the run
import os

import torch

CHECKPOINT_NAME = 'checkpoint.pt'

#Target weights were rescaled (same as in gen.py). Checkpoints saved before that have no 'weight_scale' in their target
#and used weights 1/0.03 times smaller; current ones save weight_scale=2.
CURRENT_TARGET_WEIGHT_SCALE = 2
OLD_TARGET_WEIGHT_FACTOR = 1 / 0.03


def load_checkpoint(folder):
    #Returns the checkpoint as a dict in the current format, or None if the folder has none.
    #Checkpoints written by gen.py (prompt_a / prompt_b / number_of_squares) are converted.
    path = os.path.join(folder, CHECKPOINT_NAME)
    if not os.path.exists(path):
        return None
    checkpoint = torch.load(path, map_location='cpu')
    if 'prompts' not in checkpoint:
        checkpoint['prompts']  = [checkpoint['prompt_a'], checkpoint['prompt_b']]
        checkpoint['illusion'] = 'twisting_squares'
        checkpoint['illusion_params'] = dict(squares=checkpoint['number_of_squares'])
    if 'images' not in checkpoint:
        checkpoint['images'] = [checkpoint['image']] #Single-layer illusions save just 'image'
    checkpoint.setdefault('illusion_params', {})
    checkpoint.setdefault('target', None)
    checkpoint.setdefault('model_name', None)
    checkpoint.setdefault('embeddings', None)
    checkpoint.setdefault('image_size', 256) #Older checkpoints were all 256x256
    return checkpoint


def save_checkpoint(folder, image_states, step, prompts, negative_prompt, illusion, model_name, target, embeddings=None, image_size=256):
    #image_states: one network state per layer.
    #Write to a temporary file first, so stopping mid-save can't corrupt the existing checkpoint
    path = os.path.join(folder, CHECKPOINT_NAME)
    #One layer is saved as 'image', as before (and as gen.py reads it); several as an 'images' list
    images = dict(image=image_states[0]) if len(image_states) == 1 else dict(images=list(image_states))
    data = dict(
        **images,
        step            = step,
        prompts         = list(prompts),
        negative_prompt = negative_prompt,
        illusion        = illusion.name,
        illusion_params = dict(illusion.params),
        model_name      = model_name,
        embeddings      = list(embeddings) if embeddings else None,
        target          = target,
        image_size      = image_size,
    )
    if illusion.name == 'twisting_squares' and 'squares' in illusion.params and len(prompts) == 2:
        #Also in gen.py's format, so gen.py can resume these runs too
        data.update(prompt_a=prompts[0], prompt_b=prompts[1], number_of_squares=illusion.params['squares'])
    torch.save(data, path + '.tmp')
    os.replace(path + '.tmp', path)
