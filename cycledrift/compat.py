"""Runtime fixes for the pinned stack (torch 2.4.0, transformers 5.9.0, diffusers 0.38.0).

Imported first by the package (cycledrift/__init__.py), so it runs before transformers or diffusers are imported.
1. transformers 5.9 imports `torch.distributed.tensor.device_mesh`, which torch 2.4 does not have; the same class
   lives at `torch.distributed.device_mesh`.
2. diffusers 0.38 registers custom ops whose annotations are strings (`from __future__ import annotations`), which
   torch 2.4's schema inference cannot read; they are resolved to types before the check.
3. diffusers 0.38 still passes `local_dir_use_symlinks` to huggingface_hub 1.x, which warns on every model load, and
   torch 2.4's own gradient checkpointing calls the deprecated `torch.cpu.amp.autocast`; both warnings are silenced.
"""
import sys
import typing
import warnings

import torch

try:
    import torch.distributed.device_mesh
    sys.modules.setdefault('torch.distributed.tensor.device_mesh', torch.distributed.device_mesh)
except ImportError:
    pass

try:
    import torch._custom_op.impl as _custom_op_impl

    _infer_schema = _custom_op_impl.infer_schema

    def _infer_schema_with_resolved_annotations(fn, mutates_args=(), *args, **kwargs):
        if any(isinstance(v, str) for v in fn.__annotations__.values()):
            try:
                hints = typing.get_type_hints(fn)
                fn.__annotations__ = {k: hints.get(k, v) for k, v in fn.__annotations__.items()}
            except Exception:
                pass
        return _infer_schema(fn, mutates_args, *args, **kwargs)

    _custom_op_impl.infer_schema = _infer_schema_with_resolved_annotations
except (AttributeError, ImportError):
    pass

warnings.filterwarnings('ignore', message='The `local_dir_use_symlinks` argument is deprecated')
warnings.filterwarnings('ignore', message=r'`torch.cpu.amp.autocast\(args...\)` is deprecated')
