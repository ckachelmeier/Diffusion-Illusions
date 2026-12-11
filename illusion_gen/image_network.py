#The learnable image: an implicit neural representation (Fourier features fed into a per-pixel MLP).
#Previously used in "TRITON: Neural Neural Textures make Sim2Real Consistent" (tritonpaper.github.io),
#based on Fourier Feature Networks (bmild.github.io/fourfeat)
import copy

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from source.learnable_textures import LearnableImageFourier

from .config import DEFAULT_IMAGE_SIZE #Learnable image size in pixels. Checkpoints only fit networks of the same size

HIDDEN_DIM = 256


def make_image_network(device, num_features=256, size=DEFAULT_IMAGE_SIZE):
    return LearnableImageFourier(height=size, width=size, num_features=num_features, hidden_dim=HIDDEN_DIM, scale=10).to(device)


def checkpoint_layers(size):
    #At 512, recompute each layer network's activations in the backward pass instead of keeping them: 8 layers keep
    #~0.07 GB instead of ~12 GB, for one extra network forward pass per step. 256 runs are left as they were.
    return size > DEFAULT_IMAGE_SIZE


def network_memory_gib(layers, size, num_features):
    #GPU memory the layer networks need during a training step, in GiB (measured with autograd's saved tensors).
    #Each network keeps its Fourier features (2*num_features floats per pixel) for good. The backward pass keeps
    #~6 hidden-size activations per pixel per layer; with checkpoint_layers only one layer's at a time, plus ~2 more
    #for that layer's gradients.
    pixels = size * size
    fixed = layers * (2 * num_features + 2) * pixels * 4
    activations = 6 * HIDDEN_DIM * pixels * 4
    working = activations + 2 * HIDDEN_DIM * pixels * 4 if checkpoint_layers(size) else layers * activations
    return (fixed + working) / 2**30


#Checkpoints leave out the network's precomputed Fourier features (134 MB), since they're fixed and can be recomputed
#exactly from its random frequency table (feature_extractor.freqs). That keeps checkpoints ~2 MB instead of ~136 MB.
def state_for_checkpoint(image):
    return {k: v for k, v in image.state_dict().items() if k != 'features'}


def load_state(image, state):
    image.load_state_dict(state, strict='features' in state) #Older checkpoints include the features
    if 'features' not in state:
        #Recompute on the CPU, the same way LearnableImageFourier.__init__ does, so the result is bit-identical
        with torch.no_grad():
            cpu_feature_extractor = copy.deepcopy(image.feature_extractor).cpu()
            image.features.copy_(cpu_feature_extractor(image.uv_grid.cpu()))


def load_picture(path, device, size=DEFAULT_IMAGE_SIZE):
    #Load a picture as a [3, size, size] tensor with values between 0 and 1
    picture = Image.open(path).convert('RGB').resize((size, size), Image.LANCZOS)
    return torch.tensor(np.asarray(picture), dtype=torch.float32, device=device).permute(2, 0, 1) / 255


def fit_to_picture(parameters, view, path, steps, device, size=DEFAULT_IMAGE_SIZE):
    #Retrain the image network(s) so that view() (e.g. the twisted view) reproduces a picture: the "approximate restart".
    #parameters: those of every layer network the view is made from
    target = load_picture(path, device, size)
    print()
    print('Retraining the network to reproduce %r for %i steps...' % (path, steps))
    optim = torch.optim.Adam(parameters, lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, max(steps, 1), eta_min=1e-5)
    loss = None
    for _ in range(steps):
        loss = F.mse_loss(view(), target)
        optim.zero_grad()
        loss.backward()
        optim.step()
        schedule.step()
    if loss is not None:
        psnr = -10 * np.log10(max(loss.item(), 1e-12))
        print('    Done. Match quality: %.1f dB PSNR (30+ is very close; below ~25 you\'ll see noticeable softening)' % psnr)
