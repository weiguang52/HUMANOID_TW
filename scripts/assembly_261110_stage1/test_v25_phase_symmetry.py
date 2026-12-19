"""Check gated clocks in both policy and critic mirror layouts."""
from test_v12_symmetry import sym, torch
phase = torch.arange(8, dtype=torch.float64) * (torch.pi / 4)
clock = torch.stack((phase.sin(), phase.cos()), dim=1)
for dim in (101, 104):
    x = torch.zeros((16, dim), dtype=torch.float64)
    x[8:, dim-101+6] = .05
    x[8:, -2:] = clock
    y = sym.mirror_observation(x)
    assert torch.equal(y[:8, -2:], x[:8, -2:])
    torch.testing.assert_close(y[8:, -2:], clock.roll(4, 0), atol=1e-12, rtol=0)
    assert torch.equal(sym.mirror_observation(y)[:, -2:], x[:, -2:])
print('GATED_CLOCK_OK')
