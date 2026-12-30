"""Check the original UVCGAN API against an independent Gaussian U-statistic."""

import os

import pytest
import torch
from torch.nn.functional import normalize


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("PLB_PARITY") not in {"fixture", "real"}, reason="Run just test-plb"
)
@pytest.mark.parametrize(("reference_count", "generated_count"), [(32, 32), (11, 17)])
def test_plb_gaussian_mmd(reference_count: int, generated_count: int) -> None:
    from external.PLB.uvcgan.metrics.distribution_metrics import GaussianMMD

    generator = torch.Generator().manual_seed(42)
    reference = normalize(torch.randn(reference_count, 64, generator=generator))
    generated = normalize(torch.randn(generated_count, 64, generator=generator))

    plb_metric = GaussianMMD()

    def kernel_mean(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        distances = (x.double()[:, None] - y.double()[None, :]).square().sum(dim=-1)
        if x is y:
            distances = distances[~torch.eye(len(x), dtype=torch.bool)]
        return torch.stack(
            [torch.exp(-distances / (2 * sigma**2)).mean() for sigma in (0.1, 0.2, 0.5, 1.0)]
        ).mean()

    expected = (
        kernel_mean(reference, reference)
        + kernel_mean(generated, generated)
        - 2 * kernel_mean(reference, generated)
    )
    torch.testing.assert_close(plb_metric(reference, generated), expected, atol=1e-12, rtol=1e-12)
