"""
Copyright (c) 2026 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import pytest
import torch

from flashinfer.utils import get_compute_capability


def skip_if_sm90_cannot_build_fp4_operands(device=None):
    """Skip at an operand-preparation point that quantizes on the device.

    SM90 has no public block-scale quantization API, so a test that builds its
    FP4 operands with ``fp4_quantize`` / ``nvfp4_quantize`` cannot be set up
    there. Call this only before that preparation, never around the operation
    under test, so an error raised by the operation itself still fails the
    test. Tests that receive already packed operands do not need it.
    """
    device = torch.device("cuda") if device is None else torch.device(device)
    if get_compute_capability(device)[0] == 9:
        pytest.skip(
            "SM90 has no block-scale quantization API to build the FP4 operands."
        )
