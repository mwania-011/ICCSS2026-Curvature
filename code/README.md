# Tier-1 Curvature-Aware Representation Learning Codebase

This package separates the research code into two clean tracks:

1. **Contrastive robustness track**
   - `train_contrastive.py`
   - trains Euclidean / Hyperbolic-Projection / Poincare variants on STS-B
   - evaluates clean, word-dropout noise, token-dropout noise
   - can optionally export embeddings for geometry analysis

2. **Supervised benchmark track**
   - `train_supervised_classifier.py`
   - trains RoBERTa classifiers on SNLI / MNLI / SST-2 / AG News
   - produces strong downstream reference baselines

3. **Analysis track**
   - `analyze_geometry.py`
   - radial norm analysis, clean-vs-noisy distance histograms, curvature sweep plots
   - supports the paper's geometric mechanism claim

4. **Retrieval track**
   - `eval_beir.py`
   - optional retrieval evaluation on BEIR datasets using exported embeddings
   - requires additional packages (`beir`, `faiss-cpu` or `faiss-gpu`)

5. **Aggregation**
   - `aggregate_results.py`
   - collects JSON metric files and writes paper-ready CSV summaries

## Typical workflow

### A. Main paper experiments (contrastive robustness)
```bash
python train_contrastive.py --geometry euclid --seed 0 --output_dir outputs/euclid_s0
python train_contrastive.py --geometry hyp_proj --seed 0 --output_dir outputs/hypproj_s0
python train_contrastive.py --geometry poincare --seed 0 --output_dir outputs/poincare_s0
```

### B. Geometry analysis
```bash
python analyze_geometry.py \
  --checkpoint outputs/poincare_s0/best.pt \
  --geometry poincare \
  --output_dir outputs/poincare_s0/geometry
```

### C. Supervised reference baselines
```bash
python train_supervised_classifier.py --task snli  --output_dir outputs/snli_ref
python train_supervised_classifier.py --task mnli  --output_dir outputs/mnli_ref
python train_supervised_classifier.py --task sst2  --output_dir outputs/sst2_ref
python train_supervised_classifier.py --task agnews --output_dir outputs/agnews_ref
```

### D. Aggregate all results
```bash
python aggregate_results.py --root outputs --output_csv outputs/final_summary.csv
```

## Paper positioning guidance

- Use `train_contrastive.py` results as the **main method**.
- Use `train_supervised_classifier.py` results as **reference supervised baselines**.
- Do **not** claim the supervised baseline results came from the contrastive hyperbolic method.

## Notes

- The code is designed to be modular and publication-oriented, but no code alone guarantees Tier-1 acceptance.
- For BEIR evaluation, install optional dependencies and use datasets appropriate to your paper scope.
