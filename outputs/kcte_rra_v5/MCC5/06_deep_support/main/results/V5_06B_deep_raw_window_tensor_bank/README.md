# V5_06B_deep_raw_window_tensor_bank

做什么：从 V5 raw manifest 和 window index 构建 deep raw-window tensor bank。

输入：
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\00_raw\raw_manifest.csv
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\03_windows\window_index.csv
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\02_splits\fixed_split_assignments.csv

输出：
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\07_deep_tensors\V5_06B_deep_raw_window_tensor_bank\X_raw_windows_float32.npy
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\07_deep_tensors\V5_06B_deep_raw_window_tensor_bank\y_label_id_int64.npy
- ${ORIGINAL_ROOT}\data\kcte_rra_v5\MCC5\07_deep_tensors\V5_06B_deep_raw_window_tensor_bank\tensor_bank_index.csv
- ${ORIGINAL_ROOT}\outputs\kcte_rra_v5\MCC5\06_deep_support\main\results\V5_06B_deep_raw_window_tensor_bank

结果：
- status=PASS
- main_status=DEEP_RAW_WINDOW_TENSOR_BANK_READY
- shape=(9024, 3, 8192)
- n_test_files_in_bank=0
