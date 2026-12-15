"""CatHamIP ASE calculator, TorchSim interface, and electronic structure analysis."""

__all__ = [
    "CatHamIPCalculator",
    "CatHamIPTorchSim",
    "ElectronicStructure",
    "finetune",
    "list_models",
]


def __getattr__(name):
    if name == "finetune":
        from .fine_tuning import finetune

        return finetune
    if name in ("CatHamIPCalculator", "list_models"):
        from . import calculator

        return getattr(calculator, name)
    if name == "CatHamIPTorchSim":
        from .torchsim import CatHamIPTorchSim

        return CatHamIPTorchSim
    if name == "ElectronicStructure":
        from .electronic.structure import ElectronicStructure

        return ElectronicStructure
    raise AttributeError(name)
