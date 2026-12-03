# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event

import torch

from vllm.logger import init_logger
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

logger = init_logger(__name__)


def _flat_pixels(item: MultiModalKwargsItem) -> MultiModalFieldElem | None:
    elem = item.get("pixel_values")
    if elem is None or type(elem.field) is not MultiModalFlatField:
        return None
    if elem.field.dim != 0 or elem.field.keep_on_cpu:
        return None
    return elem


def _scheduled_pixels(
    cache: EncoderCache, scheduled: dict[str, list[int]]
) -> list[MultiModalFieldElem]:
    pixels: list[MultiModalFieldElem] = []
    layout = None
    for req_id, indices in scheduled.items():
        for index in indices:
            feature = cache.mm_features[req_id][index]
            if feature.data is None or feature.identifier in cache.encoder_outputs:
                continue
            if feature.modality != "image":
                return []
            elem = _flat_pixels(feature.data)
            if elem is None or not isinstance(elem.data, torch.Tensor):
                return []
            tensor = elem.data
            if not (tensor.is_cpu and tensor.ndim == 2 and tensor.is_contiguous()):
                return []
            tensor_layout = (tensor.dtype, tensor.shape[1])
            if layout is not None and layout != tensor_layout:
                return []
            layout = tensor_layout
            # Snapshot the data references; cache entries can be replaced.
            pixels.append(MultiModalFieldElem(data=tensor, field=elem.field))
    return pixels


class PixelPackWorker:
    """Stage at most one group of image tensors on the host for an encoder step."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._executor: ThreadPoolExecutor | None = None
        self._job: tuple[list[MultiModalFieldElem], Future[torch.Tensor]] | None = None
        self._idle = Event()
        self._idle.set()

    def submit(self, cache: EncoderCache, scheduled: dict[str, list[int]]) -> None:
        # A previous step's result must never be consumed by this step. If its
        # copy is still running, let it finish without queueing more tensors.
        self._job = None
        if not scheduled or not self._idle.is_set():
            return
        try:
            pixels = _scheduled_pixels(cache, scheduled)
            if len(pixels) < 2:
                return
            ordinal = self.device.index
            if ordinal is None:
                ordinal = torch.accelerator.current_device_index()
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1)
            self._idle.clear()
            self._job = pixels, self._executor.submit(self._pack, pixels, ordinal)
        except Exception as exc:
            # submit() can enqueue the work before thread creation fails.
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None
            self._idle.set()
            logger.warning_once(
                "Could not schedule pixel packing (%s)", type(exc).__name__
            )

    def _pack(self, pixels: list[MultiModalFieldElem], ordinal: int) -> torch.Tensor:
        try:
            with torch.accelerator.device_index(ordinal), torch.inference_mode():
                packed = pixels[0].field.reduce_data(pixels, pin_memory=True)
                assert isinstance(packed, torch.Tensor)
                return packed
        finally:
            self._idle.set()

    def take(
        self, items: Sequence[MultiModalKwargsItem]
    ) -> MultiModalKwargsItem | None:
        if self._job is None:
            return None
        sources, future = self._job
        if len(sources) != len(items):
            return None
        for source, item in zip(sources, items):
            elem = _flat_pixels(item)
            if elem is None or elem.data is not source.data:
                return None
        self._job = None
        try:
            return MultiModalKwargsItem(
                {
                    "pixel_values": MultiModalFieldElem(
                        field=sources[0].field, data=future.result()
                    )
                }
            )
        except Exception as exc:
            logger.warning_once("Could not prepack pixels (%s)", type(exc).__name__)
            return None

    def close(self) -> None:
        self._job = None
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._idle.set()
