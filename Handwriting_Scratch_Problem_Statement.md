# Problem Statement: Crossed-Out Handwriting Detection

## Background

Student handwritten answer sheets often contain crossed-out, cancelled, scribbled, or overwritten work. These regions can confuse OCR and automated grading because the system may read deleted work as part of the final answer.

The goal is to build a simple method that can identify these regions and help decide how they should be handled.

## Dataset

This dataset contains 100 images from internal student submissions.

The images include:

- full answer-sheet pages
- cropped answer regions
- crossed-out text
- cancelled equations
- scribbled-out diagrams
- overwritten corrections
- messy or ambiguous working

Some examples are obvious. Some are intentionally ambiguous. The dataset is for exploration and prototype evaluation, not a perfect ground-truth benchmark.

## Task

Given an image, identify regions that contain crossed-out, cancelled, scribbled, or overwritten handwriting.

The output may be any of the following:

- a page-level flag saying whether the image contains cancelled work
- bounding boxes around cancelled or crossed-out regions
- masks or polygons for more precise localization
- a label for the type of region
- a decision on whether the region should be ignored, hidden, or reviewed

## Suggested Labels

Use simple labels such as:

- `crossed_out`
- `cancelled_work`
- `scribbled_out`
- `overwritten`
- `unclear`
- `valid_answer`

## Handling Options

A solution may choose one or more approaches:

- detect the crossed-out or cancelled region
- locate its spatial position on the page
- hide or mask the region before OCR
- keep the original image but tell OCR/grading to ignore that region
- mark uncertain cases for manual review

Removal or cleanup is optional. The first priority is reliable detection and localization.

## Expected Output

A useful solution should produce something like:

```text
image_id: kk_003.jpg
has_cancelled_work: true
regions:
  - label: crossed_out
    box: [x1, y1, x2, y2]
    recommendation: ignore_for_grading
```

The exact output format is flexible as long as it is clear and repeatable.

## Evaluation

We care about practical usefulness more than perfect model architecture.

A good solution should:

- find the main crossed-out or cancelled regions
- avoid marking normal handwriting as deleted
- preserve the actual final answer
- provide usable spatial locations
- explain when a case is uncertain

Minimum success:

- detect obvious crossed-out or cancelled regions in most strong examples

Good success:

- return usable boxes or masks and classify whether the region should be ignored

Excellent success:

- show that OCR or grading improves when cancelled regions are ignored or masked

## Notes

Do not assume every messy mark should be removed. Some corrections are part of the final answer. When uncertain, mark the region as `unclear` instead of deleting it.
