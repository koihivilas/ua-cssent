# ua-cssent
Sentiment analysis of Ukrainian and code-switched social media

This directory contains a cleaned publication copy of the experimental notebooks used in the thesis on multiclass sentiment analysis of Ukrainian-Russian code-mixed texts. All personal paths, credentials, tokens, and other non-research content were removed.

This release contains code only. It does not include scraped Telegram data, COSMUS or COSMUS+ datasets, raw model reasoning files, checkpoints, API credentials, or large experimental archives.

## Notebook Order

1. `01_cosmus_eda.ipynb` - exploratory analysis of the COSMUS dataset.
2. `02_llm_api_baselines.ipynb` - DeepSeek, Gemini, and Kimi API baselines in zero-shot and few-shot settings.
3. `03_telegram_data_collection.ipynb` - Telegram message collection and automatic initial annotation.
4. `04_telegram_comment_collection.ipynb` - Telegram comment collection and annotation preparation.
5. `05a_encoder_mbert_cosmus.ipynb` - mBERT fine-tuning on COSMUS.
6. `05b_encoder_ukr_roberta_cosmus.ipynb` - UkrRoBERTa fine-tuning on COSMUS.
7. `05c_encoder_xlm_roberta_base_cosmus.ipynb` - XLM-RoBERTa Base fine-tuning on COSMUS.
8. `05d_encoder_xlm_roberta_large_cosmus.ipynb` - XLM-RoBERTa Large fine-tuning on COSMUS.
9. `05e_encoder_modern_liberta_cosmus.ipynb` - Modern-LiBERTa fine-tuning on COSMUS.
10. `06_modern_liberta_hyperparameter_search.ipynb` - Modern-LiBERTa hyperparameter search.
11. `07_gemini_soft_label_distillation.ipynb` - Gemini soft-label construction for CSSent distillation.
12. `08_code_switch_augmentation.ipynb` - code-switch-aware augmentation.
13. `09_csa_strategy_selection.ipynb` - CSA strategy evaluation and selection.
14. `10a_cssent_modern_liberta_ablation.ipynb` - CSSent ablation study with Modern-LiBERTa.
15. `10b_cssent_xlm_roberta_large_ablation.ipynb` - CSSent ablation study with XLM-RoBERTa Large.
16. `11a_mamaylm_4b_prompting.ipynb` - MamayLM 4B prompting experiments.
17. `11b_mamaylm_12b_prompting.ipynb` - MamayLM 12B prompting experiments.
18. `12a_mamaylm_4b_qlora.ipynb` - MamayLM 4B QLoRA fine-tuning.
19. `12b_mamaylm_12b_qlora.ipynb` - MamayLM 12B QLoRA fine-tuning.
20. `13_encoder_calibration_ece.ipynb` - encoder calibration analysis using ECE and reliability diagrams.
21. `14_encoder_xai_lime_shap.ipynb` - LIME and SHAP analysis for encoder models.
22. `15_cosmus_plus_build_filtering_iaa.ipynb` - COSMUS+ filtering, manual agreement assessment, and dataset construction.
23. `16_cosmus_plus_encoder_training.ipynb` - encoder training and evaluation on COSMUS+.
24. `17_model_case_studies.ipynb` - selected model error and disagreement case studies.
25. `18_gemini_thinking_metadata.ipynb` - aggregate metadata analysis without releasing raw reasoning text.

## Requirements

The collection was developed for notebook environments with GPU access, primarily Google Colab. Training the larger encoders and MamayLM models requires an appropriate GPU runtime. Reproduction also requires external datasets, model checkpoints or retraining, and API access for API-based stages.
