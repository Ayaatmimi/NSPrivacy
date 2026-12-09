# Paper-to-code map

The [reviewer guide](REPRODUCIBILITY.md) describes which experiments can be replayed and how to train from the original flows.

| Component | Source |
|---|---|
| Fixed CIC-IDS2017 partition | [Raw-flow preparation](NSPrivacy/experiments/cicids2017_service_signatures/prepare_seven.py) and [held-out feature alignment](NSPrivacy/experiments/cicids2017_service_signatures/prepare_test_fields.py) |
| Private class tables and synthetic student | [Release and fitting](NSPrivacy/experiments/cicids2017_service_signatures/train_base.py), [student objective](NSPrivacy/experiments/cicids2017_service_signatures/nsprivacy_grouped_distillation.py) |
| Service-signature lookup | [Class-specific corrections](NSPrivacy/experiments/cicids2017_service_signatures/routed_model.py) |
| Table III and Table IV test evaluation | [Student evaluation](NSPrivacy/experiments/cicids2017_service_signatures/test_trajectory.py), [tabular baselines](NSPrivacy/experiments/cicids2017_service_signatures/baselines), [downstream Tab-PE](NSPrivacy/experiments/cicids2017_service_signatures/tabpe) |
| Membership inference and PUE | [Per-fit scoring](NSPrivacy/experiments/cicids2017_service_signatures/dependency_distillation.py) and [cross-fit aggregation](verify_results.py) |
| Policy ablations, training dynamics and sensitivity | [Matched synthetic training](NSPrivacy/experiments/cicids2017_service_signatures/test_trajectory.py) and [runnable stages](run_cicids.sh) |
| Timings and memory | [Per-fit profiling measurements](NSPrivacy/experiments/cicids2017_service_signatures/evidence/cost.csv) |
| Clinical private gradient training | [Private optimizer and accountant](NSPrivacy/dp_pipeline/nsprivacy_dp.py), [local aggregate run checker](NSPrivacy/experiments/summarize_mimic.py) |
