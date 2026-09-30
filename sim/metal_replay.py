"""Queued replay of fixed-binding Metal graphs; no shader or Tensor changes.

Integration is specific to tinygrad 0.14.0. The original graph owns the ICB,
bindings, and pipelines. Rebinding uses its synchronized path; unchanged
bindings only submit the immutable ICB on the same ordered command queue.
"""
import ctypes

from tinygrad import TinyJit, UOp
from tinygrad.engine.realize import graph_cache
from tinygrad.helpers import PROFILE, dedup, getenv
from tinygrad.runtime.graph.metal import MetalGraph
from tinygrad.runtime.ops_metal import metal, to_ns_str, wait_check
from tinygrad.uop.ops import Ops


class _QueuedMetalGraph:
    def __init__(self, graph: MetalGraph):
        self.graph = graph
        self.estimates = graph.estimates
        self._inputs: tuple[UOp, ...] | None = None
        self._resources = None
        self._zero = metal.MTLSize(0, 0, 0)
        self._label = to_ns_str(f"batched {len(graph.calls)}")

    def __call__(self, input_uops: tuple[UOp, ...], var_vals: dict[str, int], wait=False):
        graph = self.graph
        # Match the Metal queue's 1,024-command-buffer capacity and bound retained
        # command buffers. Completed batches are released by device synchronize().
        if len(graph.dev.mtl_buffers_in_flight) >= 1024:
            graph.dev.synchronize()

        if PROFILE or var_vals or input_uops != self._inputs:
            # The original graph waits for its most recent submission before
            # changing the ICB. All earlier uses precede it on this same queue.
            self._inputs = None
            elapsed = graph(input_uops, var_vals, wait=wait)
            if not PROFILE and not var_vals:
                resources = dedup(graph.all_resources + [u.buffer._buf.buf for u in input_uops])
                self._resources = (metal.MTLBuffer * len(resources))(*resources)
                self._inputs = input_uops  # Retain dynamic input buffers for queued submissions.
            return elapsed

        # No ICB, binding, or launch-parameter mutation on this path. Keeping
        # submissions on graph.dev's queue preserves intermediate/output ordering.
        command_buffer = graph.dev.mtl_queue.commandBuffer().retained()
        encoder = command_buffer.computeCommandEncoder().retained()
        encoder.useResources_count_usage(
            ctypes.cast(self._resources, ctypes.POINTER(metal.MTLResource)), len(self._resources),
            metal.MTLResourceUsageRead | metal.MTLResourceUsageWrite,
        )
        # Preserve tinygrad's required M1/M2 pipeline-residency workaround.
        if getenv("FIX_METAL_ICB", graph.needs_icb_fix):
            for pipeline in graph.all_pipelines:
                encoder.setComputePipelineState(pipeline)
                encoder.dispatchThreadgroups_threadsPerThreadgroup(self._zero, self._zero)
        encoder.executeCommandsInBuffer_withRange(graph.icb, graph.range)
        encoder.endEncoding()
        command_buffer.setLabel(self._label)
        command_buffer.commit()
        graph.command_buffer = command_buffer
        graph.dev.mtl_buffers_in_flight.append(command_buffer)
        if wait:
            wait_check(command_buffer)
            return command_buffer.GPUEndTime() - command_buffer.GPUStartTime()
        return None


def _enable_queued_replay(jit: TinyJit) -> None:
    captured = jit.captured
    if captured is None:
        return
    for call in captured.linear.src:
        ast = call.src[0]
        if ast.op != Ops.CUSTOM_FUNCTION or ast.arg != "graph":
            continue
        graph = graph_cache.get(ast)
        # Symbolic arguments/launch dimensions need mutable parameter storage.
        # Preserve normal replay for those graphs, profiling, and non-Metal paths.
        if isinstance(graph, MetalGraph) and not graph.vars and not graph.launch_dims_replace:
            graph_cache[ast] = _QueuedMetalGraph(graph)
