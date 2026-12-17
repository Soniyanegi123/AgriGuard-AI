"""Helper utilities, class label parsing, and general agricultural guidance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINED_MODEL_DIR = PROJECT_ROOT / "trained_model"
MODEL_PATH = TRAINED_MODEL_DIR / "plant_disease_cnn.keras"
CLASS_NAMES_PATH = TRAINED_MODEL_DIR / "class_names.json"
METRICS_PATH = TRAINED_MODEL_DIR / "metrics.json"

DEFAULT_CONFIDENCE_THRESHOLD = 65.0

# Curated general agricultural guidance keyed by disease keywords (lowercase).
# Displayed strictly as general informational reference — never a substitute for an agronomist.
DISEASE_GUIDANCE: dict[str, dict[str, str]] = {
    "healthy": {
        "description": "No visible foliar disease symptoms were detected by the model on the submitted leaf image.",
        "guidance": (
            "Continue regular crop scouting, balanced irrigation, and proper soil nutrient management. "
            "Maintain adequate plant spacing for airflow and avoid prolonged leaf wetness."
        ),
    },
    "scab": {
        "description": "Fungal scab typically appears as olive-green to dark brown velvety lesions on leaves and fruit.",
        "guidance": (
            "Remove and dispose of fallen infected leaves to reduce overwintering inoculum. "
            "Prune to improve canopy airflow and consult local agricultural extension guidelines for protective fungicides."
        ),
    },
    "black rot": {
        "description": "A fungal disease causing dark necrotic leaf spots, often with a purplish margin or concentric rings.",
        "guidance": (
            "Prune out dead or infected twigs and remove mummified fruit. "
            "Avoid overhead watering and follow regionally approved integrated pest management recommendations."
        ),
    },
    "rust": {
        "description": "Rust fungi produce yellow, orange, or reddish-brown pustules on leaf surfaces.",
        "guidance": (
            "Reduce leaf wetness duration by watering at the soil level. "
            "Remove heavily affected plant debris and consider resistant cultivars for future planting."
        ),
    },
    "powdery mildew": {
        "description": "Presents as white to grayish powdery fungal growth on upper leaf surfaces, stems, or buds.",
        "guidance": (
            "Improve sunlight penetration and air circulation around plants. "
            "Remove severely infected shoots and consult a local extension officer before applying sulfur or bio-fungicides."
        ),
    },
    "early blight": {
        "description": "A fungal disease characterized by dark brown concentric ring spots ('target' pattern), typically starting on lower leaves.",
        "guidance": (
            "Practice crop rotation, mulch around the base of plants to reduce soil splash, and water at the root zone. "
            "Remove severely blighted lower leaves promptly."
        ),
    },
    "late blight": {
        "description": "A serious water-mold disease causing irregular water-soaked lesions that quickly turn dark brown or black.",
        "guidance": (
            "Isolate or destroy heavily infected plant material to prevent rapid spread during cool, wet weather. "
            "Contact local agricultural extension services promptly for regional late-blight advisories."
        ),
    },
    "bacterial spot": {
        "description": "Causes small, dark, water-soaked spots on leaves that may enlarge and develop yellow halos.",
        "guidance": (
            "Use certified disease-free seed or transplants, avoid working in fields when foliage is wet, "
            "and practice multi-year crop rotation away from susceptible hosts."
        ),
    },
    "leaf spot": {
        "description": "Localized necrotic lesions caused by fungal or bacterial pathogens under humid conditions.",
        "guidance": (
            "Remove infected leaf debris, avoid overhead irrigation, and increase spacing between plants to lower humidity."
        ),
    },
    "mosaic virus": {
        "description": "Viral infection causing mottled light and dark green mosaic patterns, curling, or stunted leaf growth.",
        "guidance": (
            "There is no chemical cure for plant viruses. Remove and destroy infected plants, disinfect tools, "
            "and manage insect vectors such as aphids or whiteflies."
        ),
    },
    "yellow leaf curl": {
        "description": "A viral disease commonly spread by whiteflies, causing upward leaf curling, yellowing, and reduced vigor.",
        "guidance": (
            "Control whitefly populations with reflective mulches or approved traps, remove symptomatic plants early, "
            "and select tolerant or resistant varieties."
        ),
    },
    "spider mites": {
        "description": "Tiny sap-feeding pests causing fine yellow stippling, bronzing, and occasional webbing on leaves.",
        "guidance": (
            "Inspect the undersides of leaves closely. Encourage beneficial predatory mites, avoid dusty dry stress, "
            "and seek local IPM guidance for severe infestations."
        ),
    },
}


def parse_plantvillage_label(raw_label: str) -> dict[str, str]:
    """
    Parse PlantVillage labels into plant name, disease name,
    and health status.
    Supports single, double, and triple underscores.
    """
    cleaned = raw_label.strip()

    if "___" in cleaned:
        plant_part, condition_part = cleaned.split("___", 1)
    elif "__" in cleaned:
        plant_part, condition_part = cleaned.split("__", 1)
    elif "_" in cleaned:
        plant_part, condition_part = cleaned.split("_", 1)
    else:
        plant_part, condition_part = "Unknown Plant", cleaned

    plant_name = " ".join(
        plant_part.replace("(", "")
        .replace(")", "")
        .replace("_", " ")
        .split()
    ).title()

    if plant_name.lower() == "pepper bell":
        plant_name = "Bell Pepper"

    condition_raw = " ".join(condition_part.replace("_", " ").split())

    if condition_raw.lower() == "healthy":
        disease_name = "Healthy"
        health_status = "Healthy"
    else:
        disease_name = condition_raw.title()
        health_status = "Disease Detected"

    return {
        "plant_name": plant_name,
        "disease_name": disease_name,
        "health_status": health_status,
    }


def get_disease_guidance(disease_name: str) -> dict[str, str]:
    """Return general informational description and guidance for a predicted disease."""
    lowered = disease_name.lower().strip()
    if lowered == "healthy":
        return DISEASE_GUIDANCE["healthy"]

    for keyword, info in DISEASE_GUIDANCE.items():
        if keyword != "healthy" and keyword in lowered:
            return info

    return {
        "description": (
            "The model detected visual patterns associated with this condition on the submitted leaf image."
        ),
        "guidance": (
            "Compare symptoms across multiple leaves in the field, isolate severely affected plants if possible, "
            "and consult a qualified local agronomist or agricultural extension service for confirmed diagnosis and treatment."
        ),
    }


def load_class_names(path: Path | str = CLASS_NAMES_PATH) -> list[str]:
    """Load the saved class names JSON list if present."""
    class_file = Path(path)
    if not class_file.exists():
        return []
    data = json.loads(class_file.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(x) for x in data]
    return []


def load_model_metrics(path: Path | str = METRICS_PATH) -> dict[str, Any]:
    """Load actual saved evaluation metrics JSON if present."""
    metrics_file = Path(path)
    if not metrics_file.exists():
        return {}
    data = json.loads(metrics_file.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}
