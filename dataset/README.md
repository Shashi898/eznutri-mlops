# EzNutri MLOps — Dataset

## How to Add Training Data

Create one folder per food class. Each folder name becomes the class label.

```
dataset/
  biryani/
    img_001.jpg
    img_002.jpg
    ...
  dal/
    img_001.jpg
    ...
  chapati/
    ...
```

## Rules
- Minimum 50 images per class (200+ recommended for good accuracy)
- Images can be any size — they are resized to 224×224 during training
- Supported formats: .jpg, .jpeg, .png, .bmp
- Class folder names become the food labels shown to users (spaces replaced by underscores)

## Recommended Classes for Indian Market
```
biryani  dal  chapati  idli  dosa  samosa  chicken_curry
paneer   rice  bread   egg   soup  salad   pizza  burger
fried_food  dessert  noodles_pasta  seafood  vegetable_fruit
```

## After Adding Data
Run the pipeline:
```powershell
cd E:\eznutri-mlops
.\scripts\run_pipeline.ps1
```

The pipeline will:
1. Detect all class folders automatically
2. Load the previous model and fine-tune on new data
3. Evaluate against the promotion gate (≥70% top-1, ≥85% top-3)
4. Promote if it passes — copies to server/models/primary/ automatically
