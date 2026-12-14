"""Label-efficient joint selection of an encoder and a ridge penalty."""
from .joint import (Audit, Selection, audit, audit_population, choose_fixed, choose_population,
                    population_fallback, probabilities, stakes)
from .pilot import PENALTIES, run_pilot, propose_population
from .api import prepare_comparison, compare, audit_score
from .labels import LabelCache, ArrayLabelProvider

__version__ = "1.0.0"
__all__ = [
    "PENALTIES", "run_pilot", "propose_population",
    "Audit", "Selection", "audit", "audit_population", "choose_fixed", "choose_population",
    "population_fallback", "probabilities", "stakes",
    "prepare_comparison", "compare", "audit_score", "LabelCache", "ArrayLabelProvider",
]
