# IE7615 Project 2 — Text-to-Image Generation

This project uses CLIP and Stable Diffusion v1.5 for text-to-image generation. The goal is to generate images based on text prompts and evaluate the quality and consistency of the generated images.

## Dataset

- Flickr30k
- 2,500 images
- 5,000 image-caption pairs

## Milestone 1 — Dataset Preparation and Baseline Model

- Prepared the image-caption dataset.
- Implemented the baseline text-to-image generation model.
- Generated sample images using different text prompts.

## Milestone 2 — Model Training and Implementation

- Integrated the text encoder with the diffusion model.
- Implemented conditional image generation.
- Explored classifier-free guidance (CFG) and noise scheduling.
- Recorded training results and preliminary observations.

## Milestone 3 — Model Evaluation

- Quantitative evaluation using FID and Inception Score.
- Qualitative evaluation of prompt-image alignment.
- Parameter sensitivity analysis, including guidance scale and embedding choice.
- Visualization and comparison of generated images.

## Repository Structure

| File / Folder | Description |
|---|---|
| `early_samples/` | Preliminary generated images |
| `output/` | Generated image samples |
| `plots/` | Evaluation figures and plots |
| `tables/` | Quantitative evaluation results |
| `project2_1.ipynb` | Initial project notebook |
| `project2_1.py` | Python implementation |
| `proj2_1 purposal.docx` | Project proposal |
| `Milestone2_Observations.pdf` | Milestone 2 observations |
| `training_log.csv` | Model training records |
| `Milestone3_Evaluation.ipynb` | Model evaluation notebook |
| `Milestone3_Report.pdf` | Evaluation methods and results |

## Tools and Frameworks

- Python
- PyTorch
- CLIP
- Stable Diffusion v1.5
- Hugging Face Diffusers
- Google Colab

## Project Status

- [x] Milestone 1 — Dataset Preparation and Baseline Model
- [x] Milestone 2 — Model Training and Implementation
- [x] Milestone 3 — Model Evaluation
- [ ] Final Presentation and Report

## Course

IE7615 — Neural Networks and Deep Learning

Northeastern University
