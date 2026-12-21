"""Exercise dynamic inference without building device-specific kernels in the test suite."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from cathamip import CatHamIPCalculator


def test_compiled_inference_with_changing_shapes(monkeypatch, calc):
    graphs = []
    compile_module = torch.nn.Module.compile

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def trace(module, **kwargs):
        compile_module(module, backend=backend, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "compile", trace)
    compiled = CatHamIPCalculator(compile_model=True)
    assert (
        compiled.spin_model.state_dict().keys() == calc.spin_model.state_dict().keys()
    )
    small = bulk("Si", "diamond", a=5.43, cubic=True)
    small.positions[1] += [0.07, 0.01, -0.02]
    large = small.repeat((2, 1, 1))
    for properties in (["energy", "forces", "stress"], ["delta_h"]):
        before = len(graphs)
        for index, atoms in enumerate((small, large, small)):
            calc.calculate(atoms, properties)
            compiled.calculate(atoms, properties)
            for name in properties:
                actual = compiled.results[name]
                expected = calc.results[name]
                if name == "delta_h":
                    actual = np.stack(actual["blocks"])
                    expected = np.stack(expected["blocks"])
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
            if index == 0:
                first = len(graphs)
                assert first > before
            else:
                assert len(graphs) == first


def test_compile_model_accepts_only_bool():
    with pytest.raises(TypeError, match="compile_model"):
        CatHamIPCalculator(compile_model="auto")
