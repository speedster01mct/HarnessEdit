"""Native three-axis sample scores; reporting averages the nine categories."""
PROTOCOL_ID = "imgedit-basic-three-axis-mean"
PATCHES = ("json_score_output", "explicit_two_image_roles", "validate_axis_order_and_caps")
CATEGORY_LABELS = {
    "add": "Add", "adjust": "Adjust", "extract": "Extract", "replace": "Replace",
    "remove": "Remove", "background": "Background", "style": "Style",
    "compose": "Hybrid", "action": "Action",
}
CATEGORIES = tuple(CATEGORY_LABELS)


def score(values):
    if (not isinstance(values, list) or len(values) != 3
            or any(type(value) is not int or not 1 <= value <= 5 for value in values)):
        raise ValueError("ImgEdit scores must be exactly three integers from 1 to 5")
    if any(value > values[0] for value in values[1:]):
        raise ValueError("ImgEdit second and third scores must not exceed the first score")
    origin = round(sum(values) / 3, 2)
    return {"scores": values, "score_origin": origin, "score_percentage": round(20 * origin, 8),
            "learning_reward": origin / 5}
