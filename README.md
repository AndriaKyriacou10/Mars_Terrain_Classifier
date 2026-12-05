# Mars Terrain Segmentation
Pixel-level terrain classification of Mars rover images into **soil, bedrock, sand and big rock**: the information a rover needs to plan a safe drive. Built on NASA JPL's AI4Mars dataset (Curiosity Navcam images) with DeepLabV3+.

## Demo
![Gradio Demo](assets/app_demo.gif)

A Gradio app: upload a Navcam image and get the predicted terrain drawn on top.

```bash
python app.py
```
 
Uploads are converted to greyscale to match the training data. The sky and the rover's own body were excluded from training, so predictions there are not meaningful.



## Results
Mean IoU and per-class IoU on the two expert-labelled test splits. All runs are scored against the full-resolution (1024×1024) labels.
 
**`test_min3`**: pixels labelled unanimously by 3 experts (the most reliable labels)
 
| Model | mIoU | soil | bedrock | sand | big rock |
|---|---|---|---|---|---|
| All-soil baseline | 0.13 | 0.51 | 0.00 | 0.00 | 0.00 |
| Run 1: resized to 512 | 0.828 | 0.982 | ?0.947 | 0.963 | 0.380 |
| Run 2: random 512 crops | 0.79 | 0.985 | 0.944 | 0.975 | 0.267 |
 
**`test_min1`**: pixels labelled by at least 1 expert (more pixels, including boundaries and harder regions)
 
| Model | mIoU | soil | bedrock | sand | big rock |
|---|---|---|---|---|---|
| All-soil baseline | 0.11 | 0.46 | 0.00 | 0.00 | 0.00 |
| Run 1: resized to 512 | 0.67 | 0.909 | 0.813 | 0.851 | 0.116 |
| Run 2: random 512 crops | 0.67 | 0.916 | 0.802 | 0.868 | 0.091 |
 
- Both models are far above the all-soil baseline, which reaches only 0.11–0.13 mIoU despite about 50% pixel accuracy. That gap is why IoU is reported instead of accuracy.
- `test_min3` scores are higher than `test_min1` because unanimous labels keep only the clearest pixels, mostly in the interior of regions. `test_min1` is the more realistic number.
- Training on full-resolution crops (run 2) raised sand IoU on `test_min1` from 0.85 to 0.87 at equal mIoU. This is from a single run per setup, so treat it as suggestive.
## Approach
### Data
Training uses the Curiosity Navcam images from [AI4Mars](https://huggingface.co/datasets/hassanjbara/AI4MARS). Of the 18130 training images, 16064 (88.6%) have labels; the rest are discarded because there is nothing to learn from. After masking (below), images with no labelled pixels left are also removed, leaving 15901 images. These are split 90/10 into training and validation. (The validation set is the last 10% rather than a random sample, to reduce near-duplicate consecutive frames appearing in both sets.)

### Masks
Each image comes with two masks where available: a rover mask marking the rover's own body, and a range mask marking terrain more than 30 m from the camera. The labellers were told to ignore both regions, so any label pixel inside either mask is set to **255** (**"IGNORE"**). These pixels are excluded from both the loss and the evaluation metrics.

### Class Imbalance
In a random sample of 2000 training images, the classes are distributed as follows:

|                  | soil  | bedrock | sand  | big rock |
|------------------|-------|---------|-------|----------|
| Class Share      | 37.0% | 50.7%   | 11.4% | 0.84%    |
| Loss Weights     | 0.630 | 0.493   | 0.886 | 0.992    |



With unweighted cross-entropy, the loss is dominated by bedrock and soil: the gradient from sand and big rock is small by comparison, so the model has little incentive to learn them. This matters because mean IoU weights all four classes equally. Following the AI4Mars authors, each class is weighted by **1 − share**, so a mistake on a rare class costs more.


### Model and training
- Model: DeepLabV3+ with a ResNet-50 encoder pretrained on ImageNet (segmentation-models-pytorch). Navcam images are greyscale, so the single channel is repeated to 3 and normalised with ImageNet statistics to match the pretrained weights.
- Loss: weighted cross-entropy, with ignored pixels (255) left out.
Optimiser: AdamW, learning rate 2e-4, batch size 8, mixed precision (AMP), 10 epochs, fixed seed.
- Augmentation: random horizontal flips (applied to image and label together) and random brightness (×0.8–1.2, image only).
- Checkpoint: the epoch with the best validation mIoU.
- Hardware: a single RTX 3070 Ti Laptop GPU (8 GB), about 2 hours for 10 epochs.

Two input strategies were compared, with everything else kept identical:

- Run 1: whole images resized from 1024 to 512.
- Run 2: random 512×512 crops at full resolution during training, with full 1024×1024 images at validation and test time.

### Metric
IoU (intersection over union) per class, computed from a confusion matrix accumulated over the whole test set, and mean IoU across the four classes. Pixel accuracy is misleading here: the all-soil baseline gets about 50% accuracy while finding no sand, bedrock or big rock at all.

## Error Analysis
![Sand Failure Example](assets/sand_failure.png)

**Sand in narrow gaps between bedrock is predicted as bedrock.** On `test_min1`, 10.4% of true sand pixels are predicted as bedrock, while only 0.4% are predicted as soil. The images with the most missed sand all show the same pattern: sand in narrow strips and troughs between bedrock slabs, or a thin layer of sand over rock.

The first hypothesis was resolution: shrinking images to 512 removes the fine texture that identifies sand, and DeepLabV3+'s wide context, mostly bedrock in these scenes, pulls the prediction towards bedrock. Training on full-resolution crops (run 2) improved sand where it forms wider patches, but the thin strips and sand layers are still mostly missed. **So resolution is not the main bottleneck.** These regions are genuinely hard to tell apart from bedrock, and some are arguably ambiguous even to a human labeller.

**Big rock is a precision problem, not a recall problem.** On `test_min3`, 97% of true big-rock pixels are found, yet its IoU is only 0.38. A tiny fraction of bedrock pixels predicted as big rock outnumbers the real big-rock pixels, because bedrock is so much more common. On `test_min1`, big rock is also missed more often, mostly predicted as bedrock (21%) or soil (18%).

## How to run
 
```bash
pip install -r requirements.txt
 
python train.py --mode resize                         # train and save best_model_{mode}.pt. Use --mode to choose either 'resize' or 'crop' training mode

python test.py --split test_min1                      # evaluate on a test split, writes a results CSV

python test.py --split test_min1 --examples --top 5   # show the images with the most missed sand

python app.py                                         # launch the Gradio demo
```


## Acknowledgements
 
Dataset: AI4Mars, NASA Jet Propulsion Laboratory. R. M. Swan et al., *AI4MARS: A Dataset for Terrain-Aware Autonomous Driving on Mars*, CVPR Workshops 2021.