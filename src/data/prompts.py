"""Class names and zero-shot prompt templates for EuroSAT, DTD and Flowers102.

Templates and class names follow the CLIP prompt-engineering setup of
Radford et al. (2021) as distributed by LAION CLIP_benchmark
(``en_zeroshot_classification_templates.json`` / ``en_classnames.json``).
Class-name order matches the label ids of the torchvision datasets:
  * EuroSAT: alphabetical ImageFolder order (AnnualCrop, Forest, ...).
  * DTD: alphabetical folder order (``torchvision.datasets.DTD.classes``).
  * Flowers102: label id ``i`` <-> official category ``i + 1``.
"""

from __future__ import annotations

from typing import Dict, List

EUROSAT_CLASSNAMES: List[str] = [
    "annual crop land",
    "forest",
    "brushland or shrubland",
    "highway or road",
    "industrial buildings or commercial buildings",
    "pasture land",
    "permanent crop land",
    "residential buildings or homes or apartments",
    "river",
    "lake or sea",
]

DTD_CLASSNAMES: List[str] = [
    "banded", "blotchy", "braided", "bubbly", "bumpy", "chequered", "cobwebbed",
    "cracked", "crosshatched", "crystalline", "dotted", "fibrous", "flecked",
    "freckled", "frilly", "gauzy", "grid", "grooved", "honeycombed", "interlaced",
    "knitted", "lacelike", "lined", "marbled", "matted", "meshed", "paisley",
    "perforated", "pitted", "pleated", "polka-dotted", "porous", "potholed",
    "scaly", "smeared", "spiralled", "sprinkled", "stained", "stratified",
    "striped", "studded", "swirly", "veined", "waffled", "woven", "wrinkled",
    "zigzagged",
]

FLOWERS102_CLASSNAMES: List[str] = [
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea",
    "english marigold", "tiger lily", "moon orchid", "bird of paradise", "monkshood",
    "globe thistle", "snapdragon", "colt's foot", "king protea", "spear thistle",
    "yellow iris", "globe flower", "purple coneflower", "peruvian lily",
    "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy",
    "prince of wales feathers", "stemless gentian", "artichoke", "sweet william",
    "carnation", "garden phlox", "love in the mist", "mexican aster",
    "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily",
    "poinsettia", "bolero deep blue", "wallflower", "marigold", "buttercup",
    "oxeye daisy", "common dandelion", "petunia", "wild pansy", "primula",
    "sunflower", "pelargonium", "bishop of llandaff", "gaura", "geranium",
    "orange dahlia", "pink and yellow dahlia", "cautleya spicata",
    "japanese anemone", "black-eyed susan", "silverbush", "californian poppy",
    "osteospermum", "spring crocus", "bearded iris", "windflower", "tree poppy",
    "gazania", "azalea", "water lily", "rose", "thorn apple", "morning glory",
    "passion flower", "lotus", "toad lily", "anthurium", "frangipani", "clematis",
    "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia", "cyclamen",
    "watercress", "canna lily", "hippeastrum", "bee balm", "air plant", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia",
    "blanket flower", "trumpet creeper", "blackberry lily",
]

CLASSNAMES: Dict[str, List[str]] = {
    "eurosat": EUROSAT_CLASSNAMES,
    "dtd": DTD_CLASSNAMES,
    "flowers102": FLOWERS102_CLASSNAMES,
}

# Prompt-ensemble templates ("{}" is replaced by the class name).
TEMPLATES: Dict[str, List[str]] = {
    "eurosat": [
        "a centered satellite photo of {}.",
        "a centered satellite photo of a {}.",
        "a centered satellite photo of the {}.",
    ],
    "dtd": [
        "a photo of a {} texture.",
        "a photo of a {} pattern.",
        "a photo of a {} thing.",
        "a photo of a {} object.",
        "a photo of the {} texture.",
        "a photo of the {} pattern.",
        "a photo of the {} thing.",
        "a photo of the {} object.",
    ],
    "flowers102": [
        "a photo of a {}, a type of flower.",
    ],
}

# Single-prompt setting: the first template of each ensemble.
SINGLE_TEMPLATE: Dict[str, str] = {name: tpls[0] for name, tpls in TEMPLATES.items()}


def _check(dataset: str) -> str:
    key = dataset.lower()
    if key not in TEMPLATES:
        raise KeyError(f"Unknown dataset '{dataset}'. Choose from {sorted(TEMPLATES)}.")
    return key


def get_class_names(dataset: str) -> List[str]:
    return list(CLASSNAMES[_check(dataset)])


def get_templates(dataset: str, ensemble: bool = True) -> List[str]:
    """Prompt templates: the full ensemble, or ``[single template]``."""
    key = _check(dataset)
    return list(TEMPLATES[key]) if ensemble else [SINGLE_TEMPLATE[key]]


def format_prompts(class_name: str, templates: List[str]) -> List[str]:
    return [t.format(class_name) for t in templates]


def build_prompts(dataset: str, ensemble: bool = True) -> List[List[str]]:
    """Return ``prompts[c]`` = list of filled templates for class ``c``."""
    templates = get_templates(dataset, ensemble=ensemble)
    return [format_prompts(name, templates) for name in get_class_names(dataset)]
