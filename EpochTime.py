from typing import Callable, Union, Sequence

import torch
from ignite.metrics import Metric
from ignite.metrics.metric import reinit__is_reduced, sync_all_reduce
from torch import nn


class EpochTime(Metric):
    def __init__(
        self,
        output_transform: Callable = lambda x: x,
        device: Union[str, torch.device] = torch.device("cpu"),
    ) -> None:
        super(EpochTime, self).__init__(output_transform, device=device)
    @reinit__is_reduced
    def reset(self) -> None:
        self.time = []
    @reinit__is_reduced
    def update(self, output: Sequence[torch.Tensor]) -> None:
        self.time.append(output)
    @sync_all_reduce("time")
    def compute(self) -> Union[float, torch.Tensor]:
        return sum(self.time)