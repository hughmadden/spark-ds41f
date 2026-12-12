# Decision

**Retain for further evaluation.** The [Linux controller](runs/controller.txt)
passed with six PyTorch skips. Those six [passed in the image](runs/torch.txt).
The [release selector](runs/release-selection.txt) found no classification errors.
The [focused tests](runs/focused.txt) exercised both panel counts, both shard
widths, compact outputs, copy-index order and JIT affinity restoration. The
[existing prefill and exchange tests](runs/prefill.txt) also passed. The runs
include TileLang deprecation warnings and a Triton floating-point fusion warning.

These results cover a single device. Simulated layouts cannot establish collective
progress on eight physical ranks. This image has no two-boot Sonar comparison,
same-width end-to-end determinism record, vision smoke or load qualification.
Do not infer a performance gain, application quality or full context capacity
from the unit tests. Keep the original image and configuration for rollback.
