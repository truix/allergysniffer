# AllergySniffer

Predict allergen content from a photograph of a packaged food product.

## The problem with one model

A single image classifier looking at a product photo has to solve two unrelated
problems at once: recognising the product from its overall appearance, and
reading the ingredient panel. Those need different receptive fields, different
augmentations and different failure modes. Asking one backbone to do both gives
you a model that is mediocre at each.

## Two towers

```
  product image ──► Tower 1 (global)  ─┐
                    1280-d              ├──► fusion ──► 10 allergen heads
  panel crop    ──► Tower 2 (OCR)     ─┘              + calorie / macro heads
                    1280-d
```

- **Tower 1** sees the whole product and learns brand, packaging and category.
- **Tower 2** sees a crop of the ingredient panel and learns to read.
- The concatenated 2560-d embedding feeds per-allergen heads plus auxiliary
  calorie and macronutrient regression, which acts as a regulariser: a model that
  can estimate macros has understood something real about the product.

Built on PyTorch Lightning. `create_dataset.py`, `crop_images.py` and
`add_allergens.py` build the training set; `food_ds.py` holds the dataset and
normalisation statistics.

## Data

Product data and images are not included. See PUBLISH_CHECKLIST.md for the
source and its attribution terms.

## Status

Alpha. Trains and converges. This is the direct predecessor of AllergistApp.
