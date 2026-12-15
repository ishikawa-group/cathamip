import cathamip
from cathamip.calculator import CatHamIPCalculator


def test_public_calculator():
    assert set(cathamip.__all__) == {
        "CatHamIPCalculator",
        "CatHamIPTorchSim",
        "ElectronicStructure",
        "list_models",
        "finetune",
    }
    assert cathamip.CatHamIPCalculator is CatHamIPCalculator
    assert set(cathamip.list_models()) == {
        "cathamip_pbe_v1_ft",
        "cathamip_pbe_v1_pretrained",
    }
