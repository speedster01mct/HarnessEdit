"""Shared local-image request construction for editing command-line tools."""
import hashlib
from pathlib import Path
import uuid

from harnessedit.backends.image_payloads import image_metadata, normalize_png
from harnessedit.schemas import ImageItem, TaskRequest, validate_task_id


def load_request(image_paths, instruction, task_id='', *, preserve_image_bytes=False):
    if not image_paths:
        raise ValueError('at least one --image is required')
    instruction = instruction.strip()
    if not instruction:
        raise ValueError('instruction must not be empty')
    task_id = task_id.strip() or f'edit-{uuid.uuid4().hex[:12]}'
    validate_task_id(task_id)
    images = []
    for index, value in enumerate(image_paths):
        path = Path(value).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f'input image not found: {path}')
        try:
            source = path.read_bytes()
            data = source if preserve_image_bytes else normalize_png(source)
            metadata = image_metadata(data)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f'invalid input image {path}: {exc}') from exc
        images.append(ImageItem(image_id=f'img_{index}', data=data, source_path=str(path),
            sha256=hashlib.sha256(data).hexdigest(), width=int(metadata['width']), height=int(metadata['height'])))
    return TaskRequest(task_id=task_id, text_instruction=instruction, images=images)
