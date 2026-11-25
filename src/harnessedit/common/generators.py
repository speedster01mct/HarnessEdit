"""Generator names normalized at input boundaries; old asset bytes stay unchanged."""
QWEN = "qwen_image2.1"
FLUX = "flux2_klein_9b"
OLD_QWEN = "qwen_image_edit_local"
ALIASES = {OLD_QWEN: QWEN, "qwen image2.1": QWEN, "qwen": QWEN,
           "Qwen-Image-2.1": QWEN, "flux": FLUX}


def generator_id(value):
    return ALIASES.get(value, value)


def generator_names(value):
    canonical = generator_id(value)
    return (canonical, OLD_QWEN) if canonical == QWEN else (canonical,)
