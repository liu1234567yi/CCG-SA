from typing import Callable, Union, Sequence

import torch
from ignite.metrics import Metric
from ignite.metrics.metric import reinit__is_reduced, sync_all_reduce
from torch import nn


class AveLoss(Metric):
    def __init__(
        self,
        output_transform: Callable = lambda x: x,
        device: Union[str, torch.device] = torch.device("cpu"),
    ) -> None:
        super(AveLoss, self).__init__(output_transform, device=device)
    @reinit__is_reduced
    def reset(self) -> None:
        self.loss = []
        self.num = 0
    @reinit__is_reduced
    def update(self, output: Sequence[torch.Tensor]) -> None:
        self.loss.append(output)
        self.num = self.num + 1
    @sync_all_reduce("loss")
    def compute(self) -> Union[float, torch.Tensor]:
        return sum(self.loss)/self.num