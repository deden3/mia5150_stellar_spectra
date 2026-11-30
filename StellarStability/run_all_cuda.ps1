#BACKBONE="/path/to/Qwen2.5-1.5B-Instruct"

# Original methods: block outliers, random zero masking,
# and Gaussian replacement; 0–100%.
python StellarStability/compare_contamination_methods.py  --experiment contaminations --models MLP Transformer LLM --device cuda  --llm-batch-size 16 --output StellarStability/all_models_contaminations_20261105

# Random pixels: compare all four replacements; 0–30%.
python StellarStability/compare_contamination_methods.py --experiment fills --mask-pattern random --fills zero one interpolation outliers --models MLP Transformer LLM --device cuda --llm-batch-size 16 --output StellarStability/all_models_random_fills_20261105

# Dmitri's five-pixel blocks: same four replacements; 0–30%.
python StellarStability/compare_contamination_methods.py --experiment fills --mask-pattern blocks --fills zero one interpolation outliers --models MLP Transformer LLM --device cuda --llm-batch-size 16 --output StellarStability/all_models_block_fills_20261105



