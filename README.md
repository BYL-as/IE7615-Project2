# Generative Project 2 Final Submission

This project evaluates pretrained Stable Diffusion 1.4 and 1.5 on Flickr30k captions. It extends the team’s 50-caption, two-seed pilot to a 100-caption checkpoint comparison and a 75-caption guidance and embedding sweep, each with three matched seeds. The final results cover 700 archived pilot outputs and 1,025 additional Colab T4 outputs.

GitHub address:https://github.com/BYL-as/IE7615-Project2

## Submission

|Deliverable|File|
|-|-|
|Final report with ethical reflection|[PDF report](report/Final_Report.pdf)|
|Presentation with speaker notes|[Slides](presentation/Final_Presentation.pptx)|
|Narrated project walkthrough|[Demo video](presentation/Demo.mp4)|
|Curated generated examples|[Gallery](gallery/README.md)|
|Executed notebook|[Evaluation notebook](code/Final_Evaluation.ipynb)|
|Full evaluation protocol|[Colab code](code/)|
|Metrics, plots, cohort, and run records|[Results](results/)|

The 10 minute, 19 second demo uses synthetic narration and walks through the actual saved run data and compares three outputs for a caption with a specific spatial relation. The PowerPoint speaker notes contain the full narration.

## Results

Both checkpoints used 25-step DDIM with leading spacing, guidance 7.5, and final-layer CLIP conditioning. Two safety-filtered caption–seed pairs were excluded from both settings, leaving 298 measured images per model and 100 references.

|Checkpoint|FID ↓|Inception Score ↑, mean ± split SD|Mean CLIP cosine ↑|
|-|-:|-:|-:|
|Stable Diffusion 1.5|235.00|13.79 ± 1.64|0.3331|
|Stable Diffusion 1.4|236.12|13.23 ± 0.98|0.3335|

On the matched 75-caption sweep, raising guidance from 1 to 7.5 improved mean CLIP cosine by 0.0528 with final-layer conditioning. The gain held on the added captions and at each tested seed. Final-layer conditioning led the penultimate variant at all tested guidance values. The paired alignment difference between checkpoints was inconclusive.

[Checkpoint metrics](results/model_metrics.csv), [sweep metrics](results/sweep_metrics.csv), [paired estimates](results/paired_sensitivity.csv), and [caption and seed checks](results/robustness.csv).

## Independent human evaluation

The original AI-assisted qualitative review was supplemented by a human evaluation of 16 generated images across four prompts, with eight images per checkpoint. One human evaluator assessed subjects and counts, attributes, actions and relations, and visual quality. Each criterion was scored from 0 to 2 (0 = does not meet the criterion, 1 = partially meets the criterion, 2 = fully meets the criterion), for a maximum total of 8 per image.

|Checkpoint|Mean total human rating (out of 8)|
|-|-:|
|Stable Diffusion 1.4|4.50|
|Stable Diffusion 1.5|4.75|

The two checkpoints received similar overall human ratings. Visual quality was the lowest-rated criterion for both models. These findings are consistent with the earlier observation of similar checkpoint performance, but are descriptive rather than conclusive because of the limited sample and single evaluator.

The [qualitative review table](results/qualitative_review.csv) preserves the original AI-assisted observations and includes the additional human ratings. Unrated images are left blank.

## Inspect the delivered results

Open `code/Final\_Evaluation.ipynb` to view the executed outputs. For a Colab replay, upload the final ZIP to `/content/Milestone4\_Final\_Submission.zip`, leave `RUN\_GPU\_EVALUATION = False`, and run the notebook. The replay reads the archived tables and renders the saved plots.

The result inspector uses only the Python standard library. This example prints the six baseline comparisons for the demo caption.

```bash
python code/inspect\_results.py --prompt E051 \\
  --setting sd14\_cfg7.5\_last --setting sd15\_cfg7.5\_last
```

The [run log](results/generation_scores.csv) records all 1,725 outputs, including source, seed, safety flag, revision, image digest, and CLIP cosine where available. The [cohort file](results/evaluation_prompts.csv) maps captions to reference filenames and the sensitivity subset. The [gallery manifest](gallery/manifest.csv) traces the 16 display examples to those runs. The gallery contains four verified original PNGs and twelve previews from the expanded evaluation grid. The package contains complete recorded tables and selected generated pixels. Recreating the full image collection requires the Colab reproduction workflow.

## Reproduce in Colab

Use a Colab GPU runtime. In the extracted submission or the repository’s `milestone4` folder on the remote runtime, install the project dependencies and run the full cohort from scratch.

```bash
python -m pip install -r code/requirements-colab.txt
python code/run\_colab.py --fresh
```

The fresh route uses `results/evaluation\_prompts.csv` and the pinned Flickr30k mirror and checkpoints. It recovers the references by filename, generates all cases, and writes metrics and plots under `/content/milestone4\_fresh/evaluation`. Runtime and batch effects can change pixels and point estimates compared with the archived study.

To rerun the extension protocol with the original 700 pilot PNGs, place the team’s original `milestone3\_inputs.zip` and `milestone3\_results\_9e7780172a85.zip` in `/content` and use `python code/run\_colab.py`. This path verifies and reuses the pilot images and writes results to `/content/milestone3\_expanded/evaluation`. The executed final notebook also contains the archived-pilot workflow. The [environment record](results/expanded_environment.json) gives the actual Colab hardware, package versions, and checkpoint revisions.

Model and dataset sources are linked in the report. All images in the curated gallery are synthetic. The original AI-assisted qualitative observations are supplemented by the human evaluation described above. The reference metadata and source hashes are recorded in the [reference audit](results/reference_audit.json).

