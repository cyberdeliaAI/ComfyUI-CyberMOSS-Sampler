"""Initial noise contraction and seeded restart / ancestral noise."""

import math

import torch


def contract_noise(noise: torch.Tensor, strength: float) -> torch.Tensor:
    """1 leaves initial noise unchanged; 0 removes it.

    This does not change later restart or ancestral noise. The preset value
    is 0.70; lower values are available for experimentation.
    """
    if not math.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("contraction must be finite and between 0 and 1")
    return noise if strength == 1.0 else noise * strength


def make_step_noise(seed, batch_index=None):
    """Keep the original unindexed stream and give each batch index its own stream.

    Draw once per distinct index per step. Repeating, reordering or selecting
    indices then leaves every image's sequence of draws intact.
    """
    def generator(index):
        # An odd stride keeps distinct indices apart even on 32-bit RNGs.
        stream_seed = (int(seed) + 0x5EED + index * 0x9E3779B9) & 0xffffffffffffffff
        return torch.Generator(device="cpu").manual_seed(stream_seed)

    if batch_index is None:
        gen = generator(0)
        return lambda x: torch.randn(x.shape, generator=gen, device="cpu").to(x)

    indices = tuple(int(i) for i in batch_index)
    generators = {i: generator(i) for i in set(indices)}

    def draw(x):
        samples = {i: torch.randn(x.shape[1:], generator=gen, device="cpu")
                   for i, gen in generators.items()}
        return torch.stack([samples[i] for i in indices]).to(x)

    return draw
