from collections.abc import Callable

import torch


def perf_kernel(kernels: list[tuple[Callable, bool]]):
    pass


def perf_e2e(compiled: torch.nn.Module, kernels: list[tuple[Callable, bool]]):
    pass
