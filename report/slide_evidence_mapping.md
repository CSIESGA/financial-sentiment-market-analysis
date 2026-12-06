# Slide Evidence Mapping

Internal n=726; external n=400 (unverified ChatGPT labels); market n=124/89/66 grouped events. Metric definitions are in slides.

|Slide|Exhibit / purpose|Source|
|---|---|---|
|1|Cover|Interview brief|
|2|A classification score is only the starting point|Interview brief pp. 1–2; experiment_log.md|
|3|A reproducible pipeline separates selection from evaluation|AGENTS.md; README.md; notebooks/01–07|
|4|Neutral dominates the original corpus|results/eda_summary.json; preprocessing_summary.json|
|5|Minimal cleaning preserves financial meaning|results/preprocessing_summary.json; src/data/preprocessing.py|
|6|Four models isolate different representation choices|src/model_a/features.py; src/model_b/encoder.py; src/model_c/model.py; src/model_d/model.py|
|7|Validation chooses hyperparameters, not the test set|results/model_a/summary.json; model_b/summary.json; model_c/summary.json|
|8|Fine-tuned BERT leads the fair internal comparison|results/model_[a–d]/summary.json (test); A baseline_test|
|9|Fine-tuning improves minority-class recognition|results/model_[a–d]/summary.json (test.confusion_matrix)|
|10|External data tests behavior beyond the training corpus|results/external/summary.json; experiment_log.md; docs/external/annotation_v1.md|
|11|All models lose macro-F1 outside the original corpus|results/external/summary.json; model_[a–d]/summary.json|
|12|Lexical features over-predict neutral on external headlines|results/external/summary.json (per_class; confusion_matrix); experiment_log.md|
|13|Deployment choices trade performance against inference cost|results/model_[a–d]/summary.json (latency, model bytes); external/summary.json|
|14|Market analysis uses strictly future trading sessions|src/market/event_alignment.py; return_calculation.py; results/market/summary.json|
|15|Continuous sentiment preserves probability information|src/market/pipeline.py; return_calculation.py; statistical_analysis.py|
|16|Longer horizons sharply reduce usable observations|results/market/summary.json (event_status, group_counts)|
|17|Multiple testing is central to the research design|src/market/statistical_analysis.py; results/market/statistical_results.json|
|18|FinBERT shows an exploratory 3-day association|results/market/statistical_results.json (D, 3D); summary.json|
|19|No association survives multiplicity correction|results/market/summary.json (multiple_testing); statistical_results.json|
|20|Effects vary across models, sectors and horizons|results/market/figures/correlations.png; industry.png; statistical_results.json|
|21|FinSent makes research results inspectable|Phase 8 verification; frontend/index.html; docs/demo_guide.md|
|22|Local architecture isolates models and private data|backend/main.py; backend/services; results/phase8_test_log.txt|
|23|The next study must address labels, time and dependence|experiment_log.md; results/market/summary.json; results/external/summary.json|
|24|Three lessons from the end-to-end PoC|All aggregate experiment summaries; GitHub repository|
|25|Appendix · exact held-out model metrics|results/model_[a–d]/summary.json; external/summary.json|
|26|Appendix · internal class metrics|results/model_[a–d]/summary.json; external/summary.json|
|27|Appendix · external class metrics|results/model_[a–d]/summary.json; external/summary.json|
|28|Appendix · BERT training configuration|results/model_c/summary.json; notebooks/04_model_c_colab.ipynb|
|29|Appendix · market results by industry|results/market/figures/industry.png; results/market/statistical_results.json|
|30|Appendix · reproducibility and references|README.md; experiment_log.md; Kaggle; model cards; papers|
|31|Appendix · FinSent live analyzer input|User-supplied local screenshot · report/assets/screenshots/inference.png|
|32|Appendix · FinSent market dashboard|User-supplied local screenshot · report/assets/screenshots/market.png|