"""Small torchrun/DDP utilities shared by Oryu training stages."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    enabled: bool

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def initialize_distributed(requested_device: str = "auto") -> DistributedContext:
    """Initialize a single-process or torchrun process group and choose this rank's device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid torchrun rank/world-size environment.")

    if requested_device == "auto":
        if torch.cuda.is_available():
            if world_size > 1:
                device = torch.device("cuda", local_rank)
            else:
                device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        requested = torch.device(requested_device)
        if requested.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested, but CUDA is not available.")
            if world_size > 1:
                device = torch.device("cuda", local_rank)
            else:
                device = requested
        elif requested.type == "mps":
            if world_size > 1:
                raise RuntimeError("Distributed MPS training is not supported.")
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS was requested, but MPS is not available.")
            device = requested
        else:
            device = requested

    if world_size > 1:
        if device.type == "cuda":
            torch.cuda.set_device(device)
            backend = "nccl"
        else:
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                timeout=timedelta(minutes=30),
            )
    return DistributedContext(rank, local_rank, world_size, device, world_size > 1)


def barrier(context: DistributedContext) -> None:
    if context.enabled and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(value: float, context: DistributedContext) -> float:
    if not context.enabled:
        return float(value)
    tensor = torch.tensor(value, dtype=torch.float64, device=context.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= context.world_size
    return float(tensor.item())


def broadcast_string(value: str | None, context: DistributedContext) -> str:
    if not context.enabled:
        if value is None:
            raise ValueError("A value is required in single-process mode.")
        return value
    values = [value if context.is_main else None]
    dist.broadcast_object_list(values, src=0)
    if not isinstance(values[0], str):
        raise RuntimeError("Rank zero failed to broadcast a run directory.")
    return values[0]


def gather_objects(value, context: DistributedContext):
    if not context.enabled:
        return [value]
    gathered = [None for _ in range(context.world_size)]
    dist.all_gather_object(gathered, value)
    return gathered


def cleanup_distributed(context: DistributedContext) -> None:
    """Destroy the process group after the caller's final coordinated operation.

    Do not insert an extra barrier here: callers already synchronize around
    checkpoint writes, and an additional collective during exception cleanup
    can deadlock if one rank has already failed.
    """
    if context.enabled and dist.is_initialized():
        dist.destroy_process_group()
