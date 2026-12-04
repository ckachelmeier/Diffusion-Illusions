#Textual inversion: teach Stable Diffusion 1.5 a new word for a person (or object, or style) from a handful of photos.
#Only a few 768-number vectors are trained; the model itself is unchanged, so the result is a tiny file.
#Usage (any Python works to start it; it relaunches itself with the project's .venv):
#    python train_embedding.py --images FOLDER --token "<myface>"                Train (default 3000 steps)
#    python train_embedding.py --images FOLDER --token "<myface>" --init-word woman --vectors 4
#    python train_embedding.py --images FOLDER --resume untracked/embeddings/myface.safetensors --steps 1000
#    python train_embedding.py --help                                          All options
#Then use the token in prompts:
#    python generate.py --embeddings untracked/embeddings/myface.safetensors --prompts "a portrait of <myface>" ...
#
#Photos: 5-20 of the same person, different angles, lighting, expressions and backgrounds. Each is center-cropped to a
#square, so crop them to roughly head-and-shoulders first. The crops used are saved next to the embedding to check.
#
#Fits in 6 GB of GPU memory (GTX 1060): the UNet runs in 16-bit with gradient checkpointing, and the VAE stays on the CPU.
#Ctrl+C saves the embedding so far and stops; --resume continues from it.

import argparse
import math
import os
import random
import re
import sys
import time

from illusion_gen.env import ensure_venv, fix_console_encoding

ensure_venv(__file__)
fix_console_encoding()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

#Captions the photos are trained with ({} = the token). Varied, so the token learns the subject rather than one phrasing.
TEMPLATES = [
    'a photo of {}', 'a close-up photo of {}', 'a portrait of {}', 'a good photo of {}', 'a cropped photo of {}',
    'a bright photo of {}', 'a dark photo of {}', 'a photo of the face of {}', 'a headshot of {}', 'a snapshot of {}',
    'a clear photo of {}', 'a candid photo of {}', 'a picture of {}', 'an image of {}', 'a nice photo of {}',
]
IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
DEFAULT_MODEL = 'stable-diffusion-v1-5/stable-diffusion-v1-5'


def make_parser():
    parser = argparse.ArgumentParser(description='Train a textual inversion embedding for Stable Diffusion 1.5 from a folder of photos.')
    parser.add_argument('--images', required=True, metavar='FOLDER', help='Folder of training photos (png/jpg/webp), 5-20 is typical.')
    parser.add_argument('--token', help='The new word, e.g. "<myface>". Lowercase; the angle brackets keep it from clashing with real words. Not needed with --resume.')
    parser.add_argument('--init-word', default='person', help='Existing word the embedding starts from, close to the subject: person, man, woman, face, dog... (default person).')
    parser.add_argument('--vectors', type=int, default=2, help='Vectors per token (default 2). More can hold more detail but overfit sooner; 1-4 is typical.')
    parser.add_argument('--steps', type=int, default=3000, help='Training steps (default 3000). With --resume: how many MORE steps.')
    parser.add_argument('--lr', type=float, default=2e-3, help='Learning rate (default 2e-3), lowered along a cosine curve to 10%% of it by the last step.')
    parser.add_argument('--resolution', type=int, default=512, help='Training image size (default 512, what SD 1.5 was trained at).')
    parser.add_argument('--no-flip', dest='flip', action='store_false', help='Do not also train on mirrored copies of the photos.')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='Stable Diffusion 1.5 model or dreambooth of it (default %s). Use the same one in generate.py.' % DEFAULT_MODEL)
    parser.add_argument('--output', metavar='FILE', help='Where to save the embedding (default untracked/embeddings/<token>.safetensors).')
    parser.add_argument('--resume', metavar='FILE', help='Continue training this embedding (its token and step count are used).')
    parser.add_argument('--save-interval', type=int, default=500, help='Also save a numbered copy every this many steps, to pick one before it overfits (default 500, 0 = off).')
    parser.add_argument('--sample-interval', type=int, default=500, help='Generate a sample picture every this many steps (default 500, 0 = off). Takes ~30-60 s on a GTX 1060.')
    parser.add_argument('--sample-prompts', nargs='+', default=['a photo of {}', 'a painting of {} in the style of van gogh'],
                        metavar='PROMPT', help='Prompts for the sample pictures, {} = the token (default: a photo, and a painting to check it generalizes).')
    parser.add_argument('--seed', type=int, help='Random seed, for repeatable runs (samples always use a fixed seed).')
    return parser


def safe_name(token):
    return re.sub(r'[^A-Za-z0-9_-]+', '', token) or 'embedding'


def load_photos(folder, resolution):
    paths = sorted(os.path.join(folder, f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS)
    if not paths:
        sys.exit('Error: no png/jpg/webp/bmp pictures found in %r' % folder)
    photos = []
    for path in paths:
        photo = ImageOps.exif_transpose(Image.open(path)).convert('RGB') #Phone photos are often stored sideways with a rotation tag
        photos.append(ImageOps.fit(photo, (resolution, resolution), Image.LANCZOS)) #Center crop to a square
    return paths, photos


def save_contact_sheet(photos, path, thumb=160):
    columns = min(len(photos), 6)
    rows = math.ceil(len(photos) / columns)
    sheet = Image.new('RGB', (columns * thumb, rows * thumb), 'white')
    for i, photo in enumerate(photos):
        sheet.paste(photo.resize((thumb, thumb), Image.LANCZOS), ((i % columns) * thumb, (i // columns) * thumb))
    sheet.save(path)


def encode_photos(vae, photos, flip):
    #VAE latent distribution (mean, std) of each photo and its mirror image, computed once on the CPU.
    #A fresh latent is sampled from it every step, like the standard training scripts.
    distributions = []
    with torch.no_grad():
        for photo in photos:
            for variant in [photo, ImageOps.mirror(photo)] if flip else [photo]:
                pixels = torch.from_numpy(np.array(variant)).permute(2, 0, 1).float() / 127.5 - 1
                dist = vae.encode(pixels[None]).latent_dist
                distributions.append((dist.mean, dist.std))
    return distributions


def save_embedding(path, token, vectors, metadata):
    from safetensors.torch import save_file
    #{token: [vectors, 768]} is the format diffusers' load_textual_inversion, ComfyUI and A1111 all read
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_file({token: vectors.detach().float().cpu().contiguous()}, path + '.tmp', metadata={k: str(v) for k, v in metadata.items()})
    os.replace(path + '.tmp', path)


def load_embedding(path):
    from safetensors import safe_open
    with safe_open(path, framework='pt') as f:
        keys = list(f.keys())
        if len(keys) != 1:
            sys.exit('Error: %r holds %i tensors; expected one embedding saved by this script' % (path, len(keys)))
        return keys[0], f.get_tensor(keys[0]), f.metadata() or {}


def main():
    args = make_parser().parse_args()
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    start_step = 0
    resumed_vectors = None
    if args.resume:
        token, resumed_vectors, metadata = load_embedding(args.resume)
        start_step = int(metadata.get('step', 0))
        args.vectors = len(resumed_vectors)
        if metadata.get('model') and metadata['model'] != args.model:
            print('Note: this embedding was trained on %r, but --model is %r.' % (metadata['model'], args.model))
        if args.output is None:
            args.output = args.resume
    else:
        if not args.token:
            sys.exit('Error: give --token, the new word for the subject, e.g. --token "<myface>"')
        token = args.token
    if token != token.lower() or ' ' in token:
        sys.exit('Error: the token must be lowercase with no spaces (the CLIP tokenizer lowercases prompts), not %r' % token)
    if args.vectors < 1:
        sys.exit('Error: --vectors must be at least 1')
    output = args.output or os.path.join('untracked', 'embeddings', safe_name(token) + '.safetensors')
    output_base = os.path.splitext(output)[0]
    total_steps = start_step + args.steps

    if not torch.cuda.is_available():
        sys.exit('Error: no CUDA GPU found. Textual inversion on the CPU would take days.')
    device = torch.device('cuda')

    paths, photos = load_photos(args.images, args.resolution)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    save_contact_sheet(photos, output_base + '-crops.png')
    print('%i photos from %r; the square crops used are in %s' % (len(photos), args.images, output_base + '-crops.png'))

    from transformers import CLIPTextModel, CLIPTokenizer
    from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
    from transformers import logging as transformers_logging
    transformers_logging.set_verbosity_error()

    print('Loading %s ...' % args.model)
    tokenizer    = CLIPTokenizer.from_pretrained(args.model, subfolder='tokenizer')
    text_encoder = CLIPTextModel.from_pretrained(args.model, subfolder='text_encoder')
    vae          = AutoencoderKL.from_pretrained(args.model, subfolder='vae') #Stays on the CPU, in 32-bit
    unet         = UNet2DConditionModel.from_pretrained(args.model, subfolder='unet', torch_dtype=torch.float16)
    noise_scheduler = DDPMScheduler.from_pretrained(args.model, subfolder='scheduler')
    scaling_factor = vae.config.scaling_factor

    print('Encoding photos%s ...' % (' and their mirror images' if args.flip else ''))
    latent_distributions = encode_photos(vae, photos, args.flip)

    #Add the new token(s). A token with N vectors is written as N tokens: <t> <t>_1 ... <t>_N-1 (diffusers' convention)
    tokens = [token] + ['%s_%i' % (token, i) for i in range(1, args.vectors)]
    if tokenizer.add_tokens(tokens) != len(tokens):
        sys.exit('Error: %r is already a word the tokenizer knows; pick another token, e.g. "<%s>"' % (token, safe_name(token)))
    token_ids = tokenizer.convert_tokens_to_ids(tokens)
    text_encoder.resize_token_embeddings(len(tokenizer))
    token_embedding = text_encoder.get_input_embeddings()

    if resumed_vectors is not None:
        initial = resumed_vectors.float()
    else:
        init_ids = tokenizer.encode(args.init_word, add_special_tokens=False)
        if not init_ids:
            sys.exit('Error: --init-word %r is empty' % args.init_word)
        initial = token_embedding.weight[init_ids].detach().mean(0).repeat(args.vectors, 1)
    reference_norm = token_embedding.weight[:len(tokenizer) - len(tokens)].detach().norm(dim=1).mean().item() #Typical size of an existing word's vector
    learned = torch.nn.Parameter(initial.clone().to(device)) #The only thing that trains, kept in 32-bit

    #Swap the learned vectors in wherever the new tokens appear, so gradients flow only to them (not the whole vocabulary)
    def use_learned_vectors(module, inputs, output):
        ids = inputs[0]
        for i, token_id in enumerate(token_ids):
            output = torch.where((ids == token_id)[..., None], learned[i].to(output.dtype), output)
        return output
    token_embedding.register_forward_hook(use_learned_vectors)

    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.to(device)
    unet.to(device)
    unet.enable_gradient_checkpointing() #Recompute activations in the backward pass instead of storing them: much less memory
    unet.train() #Some diffusers versions only checkpoint in train mode; SD's UNet has no dropout, so nothing else changes

    prompt_text = ' '.join(tokens)
    def encode_text(prompts):
        ids = tokenizer(prompts, padding='max_length', max_length=tokenizer.model_max_length, truncation=True, return_tensors='pt').input_ids
        return text_encoder(ids.to(device))[0]

    def sample(step):
        #A quick 30-step DDIM picture per sample prompt, with a fixed seed so samples are comparable across steps
        scheduler = DDIMScheduler.from_pretrained(args.model, subfolder='scheduler')
        scheduler.set_timesteps(30)
        pictures = []
        generator = torch.Generator('cpu').manual_seed(0)
        with torch.no_grad():
            uncond = encode_text([''])
            for prompt in args.sample_prompts:
                cond = encode_text([prompt.replace('{}', prompt_text)])
                embeddings = torch.cat([uncond, cond]).half()
                latents = torch.randn((1, 4, args.resolution // 8, args.resolution // 8), generator=generator).to(device) * scheduler.init_noise_sigma
                for t in scheduler.timesteps:
                    noise_uncond, noise_cond = unet(torch.cat([latents] * 2).half(), t, encoder_hidden_states=embeddings).sample.float().chunk(2)
                    latents = scheduler.step(noise_uncond + 7.5 * (noise_cond - noise_uncond), t, latents).prev_sample
                pixels = vae.decode(latents.cpu() / scaling_factor).sample[0] #On the CPU: decoding at 512 px takes more GPU memory than is left
                pixels = ((pixels.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                pictures.append(Image.fromarray(pixels))
        sheet = Image.new('RGB', (args.resolution * len(pictures), args.resolution))
        for i, picture in enumerate(pictures):
            sheet.paste(picture, (i * args.resolution, 0))
        folder = output_base + '-samples'
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, 'step_%05i.png' % step)
        sheet.save(path)
        return path

    def metadata(step):
        return dict(token=token, step=step, vectors=args.vectors, init_word=args.init_word, model=args.model,
                    images=len(photos), lr=args.lr, resolution=args.resolution)

    optimizer = torch.optim.AdamW([learned], lr=args.lr, weight_decay=0)
    #Cosine from lr down to 10% of it over the whole schedule (including steps done before a resume)
    lr_at = lambda step: args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(step / max(total_steps, 1), 1))))
    scaler = torch.amp.GradScaler('cuda') #The UNet's 16-bit backward pass can underflow without loss scaling

    free_gib = torch.cuda.mem_get_info()[0] / 2**30
    print()
    print('GPU: %s, %.1f GB free after loading' % (torch.cuda.get_device_name(device), free_gib))
    if free_gib < 1.5:
        print('    WARNING: probably not enough free GPU memory to train. If steps are very slow, Windows is spilling into')
        print('             system RAM: close other programs using the GPU (web browsers use it too).')
    print('Token: %s  (%i vector%s, starting from %r)   Steps: %i to %i   Output: %s' % (
        token, args.vectors, 's' if args.vectors > 1 else '', args.init_word if resumed_vectors is None else args.resume, start_step, total_steps, output))
    print()

    if args.sample_interval and start_step == 0:
        print('Sample before training (just the init word):', sample(0))

    step = start_step
    loss_average = None
    started = time.time()
    try:
        while step < total_steps:
            for group in optimizer.param_groups:
                group['lr'] = lr_at(step)
            mean, std = random.choice(latent_distributions)
            latents = ((mean + std * torch.randn_like(std)) * scaling_factor).to(device)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (1,), device=device)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            if noise_scheduler.config.prediction_type == 'v_prediction':
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                target = noise

            text_embeddings = encode_text([random.choice(TEMPLATES).format(prompt_text)])
            prediction = unet(noisy_latents.half(), timesteps, encoder_hidden_states=text_embeddings.half()).sample
            loss = F.mse_loss(prediction.float(), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1

            loss_average = loss.item() if loss_average is None else 0.98 * loss_average + 0.02 * loss.item()
            if step % 10 == 0 or step == total_steps:
                done = step - start_step
                per_step = (time.time() - started) / done
                remaining = per_step * (total_steps - step)
                print('step %i/%i  loss %.4f  vector size %.2f (words are ~%.2f)  %.2f s/step  %s left' % (
                    step, total_steps, loss_average, learned.detach().norm(dim=1).mean().item(), reference_norm,
                    per_step, time.strftime('%H:%M:%S', time.gmtime(remaining))), flush=True)
                if done == 10:
                    print('    (peak GPU memory used by training: %.1f GB)' % (torch.cuda.max_memory_allocated() / 2**30))
            if args.save_interval and step % args.save_interval == 0 and step < total_steps:
                save_embedding('%s-%05i.safetensors' % (output_base, step), token, learned, metadata(step))
                save_embedding(output, token, learned, metadata(step))
            if args.sample_interval and step % args.sample_interval == 0:
                print('Sample:', sample(step))
    except KeyboardInterrupt:
        print('\nStopped at step %i.' % step)

    save_embedding(output, token, learned, metadata(step))
    print()
    print('Saved %s (step %i)' % (output, step))
    print('Use it with:  python generate.py --embeddings %s --prompts "a portrait of %s" ...' % (output, token))
    if args.save_interval:
        print('Numbered copies (%s-NNNNN.safetensors) keep earlier steps, in case later ones look overcooked.' % output_base)


if __name__ == '__main__':
    main()
