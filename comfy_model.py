"""Ideogram 4.6 as ideogram-deforum's flight loop expects it (paint and repaint), run on ComfyUI's own model, text encoder and VAE.

The sampler is the one in ideogram-deforum's model.py: plain Euler steps on Ideogram's 12-step schedule, one prediction per prompt,
averaged by share while a prompt travels in. In ComfyUI's terms: sigma = 1 - t, and conditionings with a `strength` are averaged
by that strength, which is the same average."""
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sample
import comfy.samplers
from comfy_extras.nodes_ideogram4 import ideogram4_sigmas

MU, STD, ALPHA = 1.25, 2.25, 0.25                                                    # Ideogram 4.6's schedule


class Guider(comfy.samplers.CFGGuider):
    """No negative prompt and no CFG: Ideogram 4.6 dev is sampled with the prediction of the prompt alone."""

    def set_conds(self, positive):
        self.inner_set_conds({"positive": positive})


def euler(model, x, sigmas, extra_args=None, callback=None, disable=None, early=0, new=None):
    """Euler steps from sigma to sigma.

    The first `early` steps lay out places that were never painted: where `new` is 1 the model decides, elsewhere the picture is
    held on its straight path from noise to itself."""
    extra_args = extra_args or {}
    s_in = x.new_ones([x.shape[0]])
    noise, z0 = model.noise.to(x), model.latent_image.to(x)
    new = new.to(x) if new is not None else None
    for i in range(len(sigmas) - 1):
        sigma, after = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        velocity = (x - denoised) / sigma
        if i < early:
            velocity = new * velocity + (1 - new) * (noise - z0)
        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigma, "sigma_hat": sigma, "denoised": denoised})
        x = x + velocity * (after - sigma)
    return x


class ComfyIdeogram:
    def __init__(self, model, clip, vae):
        self.model, self.clip, self.vae, self.conds = model, clip, vae, {}

    # captions -------------------------------------------------------------------------------------------------------------

    def cond(self, text):
        if text not in self.conds:
            self.conds[text] = self.clip.encode_from_tokens_scheduled(self.clip.tokenize(text))
        return self.conds[text]

    def positive(self, prompts):
        """[(share, caption), ...] as one conditioning: ComfyUI averages the predictions by strength."""
        prompts = [(share, text) for share, text in prompts if share > 0.02]
        total = sum(share for share, _ in prompts)
        return [[c, {**options, "strength": share / total}] for share, text in prompts for c, options in self.cond(text)]

    # pictures -------------------------------------------------------------------------------------------------------------

    def encode(self, picture):
        return self.vae.encode(torch.from_numpy(np.asarray(picture)).float()[None] / 255)

    def decode(self, z):
        image = self.vae.decode(z)
        image = image.reshape(-1, *image.shape[-3:])[0]
        return (image.clamp(0, 1) * 255).round().byte().cpu().numpy()

    @staticmethod
    def sigmas(w, h, steps):
        return ideogram4_sigmas(steps, w, h, MU, STD, ALPHA)

    def run(self, prompts, latent, seed, sigmas, **options):
        guider = Guider(self.model)
        guider.set_conds(self.positive(prompts))
        noise = comfy.sample.prepare_noise(latent, seed)
        sampler = comfy.samplers.KSAMPLER(euler, extra_options=options)
        z = guider.sample(noise, latent, sampler, torch.as_tensor(sigmas, dtype=torch.float32), disable_pbar=True, seed=seed)
        comfy.model_management.throw_exception_if_processing_interrupted()
        return self.decode(z)

    # what the flight asks for ----------------------------------------------------------------------------------------------

    def paint(self, prompts, w, h, steps=12, seed=1):
        """A picture from nothing."""
        latent = torch.zeros([1, 128, h // 16, w // 16])
        return self.run(prompts, latent, seed, self.sigmas(w, h, steps))

    def repaint(self, picture, prompts, w, h, start, steps=12, seed=1, unknown=None):
        """The picture noised back to time `start` (0 = noise, 1 = picture) and painted from there. Places marked `unknown`
        were never painted: they start from pure noise while the known part is held on its path."""
        latent, cut = self.encode(picture), 1 - start
        late = [cut] + [s for s in self.sigmas(w, h, steps).tolist() if s < cut - 0.02]
        if unknown is None:
            return self.run(prompts, latent, seed, late)
        early = [s for s in self.sigmas(w, h, 7).tolist() if s > cut + 0.03]          # finding a layout needs no fine clock
        new = (F.interpolate(torch.from_numpy(np.asarray(unknown, np.float32))[None, None], (h // 16, w // 16), mode="area") > 0.02).float()
        return self.run(prompts, latent, seed, early + late, early=len(early), new=new)
