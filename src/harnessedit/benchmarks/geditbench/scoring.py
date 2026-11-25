"""Official per-axis minima, geometric sample score and native reward."""
import math

PROTOCOL_ID = "geditbench-en-viescore-min-geometric"
PATCHES = ("explicit_image_roles", "bounded_json_retries_without_guessed_scores", "png_transport")
CATEGORY_LABELS = {
    "background_change": "Background", "color_alter": "Color", "material_alter": "Material",
    "motion_change": "Motion", "ps_human": "Portrait", "style_change": "Style",
    "subject-add": "Add", "subject-remove": "Remove", "subject-replace": "Replace",
    "text_change": "Text", "tone_transfer": "Tone",
}
CATEGORIES = tuple(CATEGORY_LABELS)


def validate_scores(values):
    if (not isinstance(values, list) or len(values) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value)
            or not 0 <= value <= 10 or value != int(value) for value in values)):
        raise ValueError("GEdit Judge requires exactly two integer scores in [0,10]")
    return [int(value) for value in values]


def score(semantics, quality):
    semantics, quality = validate_scores(semantics), validate_scores(quality)
    sc, pq = min(semantics), min(quality)
    overall = math.sqrt(sc * pq)
    return {"SC": sc, "PQ": pq, "SC_scores": semantics, "PQ_scores": quality,
            "score_origin": overall, "score_percentage": 10 * overall, "learning_reward": overall / 10}
