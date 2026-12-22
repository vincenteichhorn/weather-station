import math

import torch


def laplace_nll(predictions: tuple[torch.Tensor, torch.Tensor], targets: torch.Tensor) -> torch.Tensor:
    means, log_variances = predictions
    scales = torch.exp(0.5 * log_variances) / math.sqrt(2)
    return (torch.log(scales) + (targets - means).abs() / scales).mean()
