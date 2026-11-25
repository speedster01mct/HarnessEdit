# Spatial Layout in Edits

## Description

Use for requested movement, alignment, relative positions, spacing, or layer order in an existing image.
Prevent swapped relationships and global composition drift. Skip positional words used only to identify
a target whose position must stay unchanged.
Use the separate viewpoint or assembly method when the task changes the camera or combines components.

## Instructions

- Describe the requested target-to-reference relation, preserving the reference object's identity and position.
- Separate locating a target in the source from the target's desired final position.
- Change only the requested geometry, spacing, alignment, or layer order; retain unrequested counts, scale, camera, and framing.
- Preserve original identities and appearances while moving objects. Restore the old footprint and update necessary contact or occlusion.
- Do not invent a new composition, swap unrelated objects, or reinterpret left/right as a new camera viewpoint unless the user explicitly requests that viewpoint change.
- Verify each requested relationship and every explicitly preserved relationship separately.
