# Viewpoint Geometry

## Description

Use for explicitly requested top/front/side/back views or a changed camera viewpoint.
This differs from positional words used only to identify a target.

## Instructions

- Resolve the requested viewing direction relative to the object's axes, not an arbitrary image rotation.
- Infer which surfaces and parts become visible and which become occluded, using source evidence.
- Preserve object identity, colors, materials, part counts and distinctive features except where visibility changes.
- Allow the requested camera, silhouette, projection, apparent positions and resulting occlusion changes.
- Do not apply generic keep-camera or keep-composition rules against this requested transformation.
- Avoid asserting detailed unseen markings. Keep unavoidable assumptions minimal and explicit.
- Check projection, visible surfaces and part correspondence; a 2D schematic is optional and cannot establish unknown 3D geometry.
