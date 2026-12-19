# Model card: RoadNet

- **Task:** pothole segmentation on road photos (per-pixel pothole mask), plus a simple severity estimate.
- **Architecture:** small U-Net, about 0.5M parameters, trained from random weights (no pretrained backbone).
- **Input:** RGB image stretched to 256x256, values divided by 255 (no mean/std). **Output:** 1x256x256 logits.
- **Training data:** fill in: dataset name(s), licence, number of images, share of no-pothole images, where they were taken.
- **Metrics:** fill in after training: validation IoU, plus false-positive checks on manholes, patches and shadows.
- **Severity:** from the share of each third of the image (left/center/right) covered by the mask: >5% high, >1.5% medium, else low.
  This is a rough heuristic on image area, not a real-world measurement of pothole size or depth.

## Limitations
- Trained on a small dataset, so it may miss water-filled potholes, dark or night scenes, and road types it has not seen.
- Boxes used as labels give rough masks, so mask shapes are approximate.
- Not a safety system. Do not rely on it for driving decisions or for road-repair decisions without human review.
