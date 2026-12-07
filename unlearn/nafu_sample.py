if __package__:
    from .nafu_client import (
        apply_weight_modulation,
        build_dual_scaling_masks,
        build_weighted_removal_probe,
        collect_penultimate_embeddings,
        compute_attribution_sensitivity,
        compute_dataset_complexity,
        compute_difficulty,
        compute_model_delta,
        eval_model,
        extract_output_unit_frequency_masks,
        find_final_classifier,
        one_step_block_local_refinement,
        run_entry,
        run_nafu_unlearning,
        save_nafu_artifacts,
        verify_model_delta,
    )
else:
    from nafu_client import (
        apply_weight_modulation,
        build_dual_scaling_masks,
        build_weighted_removal_probe,
        collect_penultimate_embeddings,
        compute_attribution_sensitivity,
        compute_dataset_complexity,
        compute_difficulty,
        compute_model_delta,
        eval_model,
        extract_output_unit_frequency_masks,
        find_final_classifier,
        one_step_block_local_refinement,
        run_entry,
        run_nafu_unlearning,
        save_nafu_artifacts,
        verify_model_delta,
    )


def main():
    run_entry("sample")


if __name__ == "__main__":
    main()
