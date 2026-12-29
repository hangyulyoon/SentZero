"""Training objectives of SentZero (Sec. 3.3 - 3.4 of the paper).

Shapes: N sentences, B images, L patches. `owner[n]` is the index of the image
sentence n was extracted for, i.e. its only positive image.
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F

FN_STRATEGIES = ("attraction", "masking", "transition", "none")


def multi_positive_nce(similarity, owner, temperature, fn_mask=None, fn_as_positive=False, eps=1e-8):
    """Contrastive loss L_con over the (N, B) sentence-image cosine grid.

    Image-to-text is a multi-positive NCE (an image has several sentences, each
    competing against the sentences of the other images); text-to-image is the
    usual InfoNCE (a sentence has one image). L_con is their average.

    `fn_mask` (N, B) is only used by the two baseline strategies of Table 3:
    the marked false-negative pairs are removed from the denominators
    (masking), or relabeled as positives with `fn_as_positive` (transition).
    """
    exp = torch.exp(similarity.float() / temperature)
    positive = torch.zeros_like(exp, dtype=torch.bool)
    positive[torch.arange(exp.size(0)), owner] = True
    negative = ~positive
    if fn_mask is not None:
        if fn_as_positive:
            positive = positive | fn_mask
            negative = ~positive
        else:
            negative = negative & ~fn_mask

    pos = exp * positive
    neg = exp * negative
    image_to_text = pos / (pos + neg.sum(dim=0, keepdim=True) + eps)
    text_to_image = pos / (pos + neg.sum(dim=1, keepdim=True) + eps)
    return -((image_to_text + eps).log()[positive].mean() + (text_to_image + eps).log()[positive].mean()) / 2


def false_negative_mask(input_ids, owner, num_images):
    """(N, B) bool: sentence n also appears, verbatim, among the sentences of
    image b although it was extracted for another image."""
    _, sentence_id = torch.unique(input_ids, dim=0, return_inverse=True)
    same_sentence = (sentence_id[:, None] == sentence_id[None, :]).float()
    mask = (same_sentence @ F.one_hot(owner, num_images).float()) > 0
    mask[torch.arange(mask.size(0)), owner] = False
    return mask


def patch_attraction_loss(patch_similarity, fn_mask, patch_ratio):
    """False-negative loss L_fn: mean (1 - cos) between each false-negative
    sentence and the top `patch_ratio` most similar patches of the image.

    patch_similarity: (B, N, L) sentence-to-patch cosines, fn_mask: (N, B).
    """
    if not fn_mask.any():
        return patch_similarity.new_zeros((), dtype=torch.float32)
    num_patches = patch_similarity.size(-1)
    k = max(1, min(num_patches, int(round(num_patches * patch_ratio))))
    image_idx, sentence_idx = fn_mask.T.nonzero(as_tuple=True)
    top = patch_similarity[image_idx, sentence_idx].topk(k, dim=-1).values
    return (1.0 - top.float()).mean()


# ---------------------------------------------------------------------------
# Multi-GPU helpers: the loss is computed over the batch of all processes.
# ---------------------------------------------------------------------------
def is_distributed():
    return dist.is_available() and dist.is_initialized()


def gather(tensor):
    """Concatenate a tensor across processes (differentiable). The first
    dimension may differ between processes."""
    if not is_distributed():
        return tensor
    size = torch.tensor([tensor.size(0)], device=tensor.device)
    sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    padded = tensor.new_zeros((int(max(sizes)), *tensor.shape[1:]))
    padded[: tensor.size(0)] = tensor
    gathered = dist.nn.all_gather(padded)
    return torch.cat([g[: int(s)] for g, s in zip(gathered, sizes)], dim=0)


def image_index_offset(num_local_images, device):
    """Number of images held by the processes before this one."""
    if not is_distributed():
        return 0
    size = torch.tensor([num_local_images], device=device)
    sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, size)
    return int(sum(sizes[: dist.get_rank()]))
