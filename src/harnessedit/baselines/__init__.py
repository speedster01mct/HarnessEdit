"""Model-independent external editing methods."""
import harnessedit.baselines.prompt_edit as prompt_edit

METHODS = (*prompt_edit.METHODS, "editthinker")
NATIVE_METHODS = (*prompt_edit.NATIVE_METHODS, "editthinker")
LABELS = {**prompt_edit.LABELS, "editthinker": "EditThinker-8B"}


def configure(config, method, settings_path="configs/runtime/external_baselines.yaml"):
    if method == "editthinker":
        from harnessedit.baselines.editthinker import configure as configure_thinker
        return configure_thinker(config, settings_path)
    return prompt_edit.configure(config, method, settings_path)


check_service = prompt_edit.check_service
