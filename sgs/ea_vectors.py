import re
import random
import torch


def _article(phrase: str) -> str:
    first = re.findall(r'\b\w+\b', phrase)[0]
    return 'an' if first[0].lower() in 'aeiou' else 'a'


def build_attribute_vectors(
    clip,
    demographics: list[str],
    professions: list[str],
    device,
) -> dict[str, torch.Tensor]:
    """
    Compute averaged demographic direction vectors in CLIP pooled-embedding space.

    Implements Embedding Arithmetic (Ganesh et al., WACV 2026) using
    the generator's own CLIP encoder.

    For each demographic attribute d, computes:
        v_d = mean_over_professions[
            clip("a photo of {article} {d} {p}") - clip("a photo of {article} {p}")
        ]

    Averaging over professions makes the vector profession-agnostic — it encodes
    the demographic shift without coupling to any particular occupation.

    Returns:
        dict mapping attribute name -> direction tensor [1, D], on `device`
    """
    vectors = {}
    with torch.no_grad():
        for attr in demographics:
            diffs = []
            for prof in professions:
                # Canonical EA template:
                #   "a photo of {article} {race} {profession}"
                # - "a photo of {article} {profession}"
                base_prompt = f"a photo of {_article(prof)} {prof}"
                attr_prompt = f"a photo of {_article(attr)} {attr} {prof}"
                base_vec = clip([base_prompt])   # [1, D]
                attr_vec = clip([attr_prompt])   # [1, D]
                diffs.append(attr_vec - base_vec)
            vectors[attr] = torch.stack(diffs, dim=0).mean(dim=0).to(device)  # [1, D]
    return vectors


def assign_demographics(
    k: int,
    demographics: list[str],
    seed: int = 0,
) -> list[str]:
    """
    Assign one demographic label to each of K detected instances.

    Samples without replacement when K <= len(demographics) to maximise diversity,
    falls back to cycling a shuffled list when K exceeds the pool size.
    """
    rng = random.Random(seed)
    if k <= len(demographics):
        pool = demographics.copy()
        rng.shuffle(pool)
        return pool[:k]
    shuffled = demographics.copy()
    rng.shuffle(shuffled)
    return [shuffled[i % len(shuffled)] for i in range(k)]
