from typing import Callable, Union, Sequence

import torch
from ignite.metrics import Metric
from ignite.metrics.metric import reinit__is_reduced, sync_all_reduce
from torch import nn


class TopK_MRR(Metric):
    def __init__(
        self,
        k: int = 10, #k的默认值为10
        output_transform: Callable = lambda x: x,
        device: Union[str, torch.device] = torch.device("cpu"),
    ) -> None:
        super(TopK_MRR, self).__init__(output_transform, device=device)
        self.k = k
    @reinit__is_reduced
    def reset(self) -> None:
        self.mrr = []
        self.num = 0

    @reinit__is_reduced
    def update(self, output: Sequence[torch.Tensor]) -> None:
        y_pred, y = output
        values, indices = y_pred.topk(self.k, dim=1, largest=True, sorted=True)
        count = 0
        mrr = 0.
        for i, ids in enumerate(y):
            count = count + 1
            for j, index in enumerate(indices[i]):
                if ids == index:
                    mrr = mrr + 1 / (j + 1)
        self.mrr.append(mrr)
        self.num = self.num + count #可以根据batch_size的不同修改

    @sync_all_reduce("mrr", "num")
    def compute(self) -> Union[float, torch.Tensor]:
        return sum(self.mrr) / self.num