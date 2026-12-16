"""Label-efficient joint selection of an encoder and a ridge penalty."""
from .joint import (Audit, Selection, audit, audit_population, choose_fixed, choose_population,
                    population_fallback, probabilities, stakes)
from .main_audit import prepare as prepare_population_audit, audit as run_population_audit
from .purchase_limit import purchase_limit, select as select_with_limit
from .pilot import PENALTIES, run_pilot, propose_population
from .api import prepare_comparison, compare, audit_score
from .labels import LabelCache, ArrayLabelProvider

__version__ = "1.0.0"
__all__ = [
    "prepare_population_audit", "run_population_audit", "purchase_limit", "select_with_limit",
    "PENALTIES", "run_pilot", "propose_population",
    "Audit", "Selection", "audit", "audit_population", "choose_fixed", "choose_population",
    "population_fallback", "probabilities", "stakes",
    "prepare_comparison", "compare", "audit_score", "LabelCache", "ArrayLabelProvider",
]
