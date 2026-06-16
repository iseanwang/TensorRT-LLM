"""Nova-style single-GPU SM partitioning (arXiv:2509.21301).

Confines LLM *decode* to a small CUDA green-context SM partition so that a
concurrent vision-encode / prefill worker can run on the complementary SM
partition of the same GPU. Entirely disabled (no-op, zero overhead) unless the
environment variable ``NOVA_SMPART=1`` is set.

Env vars:
    NOVA_SMPART     : "1" to enable decode SM confinement (default off)
    NOVA_DECODE_SMS : number of SMs reserved for the decode partition (default 16)
    NOVA_DEV        : CUDA device id for the green context (default 0)

EXPERIMENTAL / PoC. NOTE: in our own measurements (B200/A40/GB10, real models +
fair concurrent baseline) static SM partitioning gives no net serving-throughput
benefit -- at best a decode-latency QoS knob at a vision-throughput cost. See the
PR description before relying on this.
"""
import os

_PARTITION = None


def _enabled() -> bool:
    return os.environ.get("NOVA_SMPART", "0") == "1"


class _DecodePartition:
    """Holds a CUDA green context covering NOVA_DECODE_SMS SMs and lets callers
    confine a region of kernel launches to it via enter()/exit()."""

    def __init__(self):
        self.decode_sms = int(os.environ.get("NOVA_DECODE_SMS", "16"))
        self.device_id = int(os.environ.get("NOVA_DEV", "0"))
        self._depth = 0
        from torch.cuda.green_contexts import GreenContext
        self._gctx = GreenContext.create(num_sms=self.decode_sms,
                                         device_id=self.device_id)

    def enter(self):
        self._gctx.set_context()
        self._depth += 1

    def exit(self):
        if self._depth > 0:
            self._gctx.pop_context()
            self._depth -= 1


def get_decode_partition():
    """Return the process-wide decode SM partition, or None if NOVA_SMPART!=1."""
    global _PARTITION
    if _PARTITION is None and _enabled():
        _PARTITION = _DecodePartition()
    return _PARTITION
