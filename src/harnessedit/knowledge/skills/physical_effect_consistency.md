# Physical Effect Consistency

## Description

Editing guidance for physical side effects caused by addition, removal, movement, replacement, material, or local-light changes.

## Instructions

- Apply only physical consequences that are necessary for the requested edit.
- When removing or moving an object, reconstruct its former background and resolve contact, occlusion, shadow, reflection, and local illumination.
- When adding or replacing an object, match support, scale, perspective, contact shadow, surrounding reflections, and occlusion.
- When changing material or a local light source, update only directly affected highlights, shadows, reflections, transparency, or texture response.
- Treat the necessary affected area as soft context around the target; do not assume an object contour is the complete edit range.
- Preserve unrelated objects, global lighting, background, camera, and composition unless the instruction explicitly changes them.
