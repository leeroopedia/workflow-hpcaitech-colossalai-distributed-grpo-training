"""
Ray-based distributed communication primitives.

Provides efficient tensor broadcasting across Ray actor processes
and a shared variable actor for producer-consumer data exchange.
"""

import copy
from typing import Any, Dict, Optional

import ray
import ray.util.collective as cc
import torch
import torch.distributed.distributed_c10d as c10d
from packaging.version import Version


def ray_broadcast_object(
    obj: Any,
    src: int = 0,
    device: Optional[torch.device] = None,
    group_name: str = "default",
) -> Any:
    """
    Broadcast a Python object across Ray collective group members.

    Uses torch.distributed serialization to convert objects to tensors
    and broadcasts via Ray collective communication.

    Args:
        obj: Python object to broadcast (only used on src rank).
        src: Source rank that holds the object.
        device: Device for intermediate tensor storage.
        group_name: Ray collective group name.

    Returns:
        The broadcast object on all ranks.
    """
    rank = cc.get_rank(group_name)
    if rank == src:
        if Version(torch.__version__) >= Version("2.3.0"):
            obj_tensor, size_tensor = c10d._object_to_tensor(obj, device=device, group=None)
        elif Version(torch.__version__) >= Version("1.13.0"):
            obj_tensor, size_tensor = c10d._object_to_tensor(obj, device=device)
        else:
            obj_tensor, size_tensor = c10d._object_to_tensor(obj)
        obj_tensor = obj_tensor.to(device)
        size_tensor = size_tensor.to(device)
    else:
        size_tensor = torch.empty(1, dtype=torch.int64, device=device)
    cc.broadcast(size_tensor, src, group_name)
    if rank != src:
        obj_tensor = torch.empty(size_tensor.item(), dtype=torch.uint8, device=device)
    cc.broadcast(obj_tensor, src, group_name)
    if rank != src:
        if Version(torch.__version__) >= Version("2.3.0"):
            obj = c10d._tensor_to_object(obj_tensor, size_tensor.item(), group=None)
        else:
            obj = c10d._tensor_to_object(obj, size_tensor.item())
    return obj


def ray_broadcast_tensor_dict(
    tensor_dict: Optional[Dict[str, torch.Tensor]],
    src: int = 0,
    device: Optional[torch.device] = None,
    group_name: str = "default",
    backend: str = "nccl",
    offload_to_cpu: bool = False,
    pin_memory: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Broadcast a dictionary of tensors across Ray collective group.

    Handles metadata synchronization, dtype conversion for gloo backend,
    and optional CPU offloading for memory efficiency.

    Args:
        tensor_dict: Dict of named tensors to broadcast (on src rank).
        src: Source rank holding the tensor dict.
        device: Target device for tensors.
        group_name: Ray collective group name.
        backend: Communication backend ("nccl" or "gloo").
        offload_to_cpu: Whether to offload received tensors to CPU.
        pin_memory: Whether to pin memory for received tensors.

    Returns:
        Dict of broadcast tensors on all ranks.
    """
    rank = cc.get_rank(group_name)
    if tensor_dict is None:
        tensor_dict = {}
    if rank == src:
        metadata = [(k, v.shape, v.dtype) for k, v in tensor_dict.items()]
    else:
        metadata = None
    metadata = ray_broadcast_object(metadata, src, device, group_name)
    for k, shape, dtype in metadata:
        if rank == src:
            tensor = tensor_dict[k].to(device) if offload_to_cpu else tensor_dict[k]
        else:
            tensor = tensor_dict.get(
                k, torch.zeros(shape, dtype=dtype, device=device, pin_memory=pin_memory)
            )
        if backend == "gloo" and dtype == torch.bfloat16:
            tensor = tensor.view(torch.float16)
        cc.broadcast(tensor, src, group_name)
        if backend == "gloo" and dtype == torch.bfloat16:
            tensor = tensor.view(torch.bfloat16)
        if rank != src:
            tensor_dict[k] = tensor.cpu() if offload_to_cpu else tensor
    return tensor_dict


@ray.remote
class SharedVariableActor:
    """
    Ray actor for shared data exchange between producers and consumers.

    Manages a data queue with reference counting to support multiple
    consumer readers, and provides atomic process locks and signal
    propagation for coordination.

    Args:
        number_of_readers: Number of consumer processes that read each item.
        buffer_size_limit: Maximum items in the data queue.
    """

    def __init__(self, number_of_readers: int = 0, buffer_size_limit: int = 1000):
        self.data_queue = []
        self.data_uid = 0
        self.number_of_readers = number_of_readers
        self.queue_size = 0
        self.signals: Dict[str, Any] = {}
        self.process_locks: Dict[str, int] = {}
        self.buffer_size_limit = buffer_size_limit

    def pickup_rollout_task(self, num_tasks: int) -> bool:
        """Check if producers should generate more rollouts based on queue pressure."""
        ret = False
        if self.queue_size < (
            self.buffer_size_limit / max(0.1, self.signals.get("sample_utilization", 1.0))
        ):
            ret = True
            self.queue_size += num_tasks
        return ret

    def append_data(self, data: Dict) -> bool:
        """Append generated experience data to the shared queue."""
        self.data_queue.append([self.data_uid, data, 0])
        self.data_uid += 1
        return True

    def get_data(self, data_uid: int) -> Optional[Dict]:
        """Retrieve data by UID with reference counting for multi-reader support."""
        if not self.data_queue:
            return None
        to_pop_index = None
        ret = None
        for i, (uid, data, access_count) in enumerate(self.data_queue):
            if uid == data_uid:
                self.data_queue[i][2] += 1
                ret = copy.deepcopy(data)
                if self.data_queue[i][2] == self.number_of_readers:
                    to_pop_index = i
                break
        if to_pop_index is not None:
            self.data_queue.pop(to_pop_index)
            self.queue_size -= data["input_ids"].size(0)
        return ret

    def acquire_process_lock(self, key: str) -> int:
        """Atomic lock acquisition. Returns 0 on success, 1 if already locked."""
        if key not in self.process_locks:
            self.process_locks[key] = 1
            return 0
        if self.process_locks[key] == 0:
            self.process_locks[key] = 1
            return 0
        return 1

    def release_process_lock(self, key: str) -> None:
        """Release a previously acquired process lock."""
        assert self.process_locks.get(key, 0) == 1, (
            f"Releasing a process lock {key} that is not locked."
        )
        self.process_locks[key] = 0

    def set_signal(self, key: str, signal: Any) -> None:
        """Set a named signal value for inter-process communication."""
        self.signals[key] = signal

    def get_signal(self) -> Dict[str, Any]:
        """Get all current signal values."""
        return self.signals
