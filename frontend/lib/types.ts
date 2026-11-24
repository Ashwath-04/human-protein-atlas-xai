export type InputMode = "hpa_4channel" | "packed_4channel" | "demo_rgb";

export interface Prediction {
  label: string;
  class_id: number;
  probability: number;
  threshold: number;
  predicted: boolean;
}

export interface PredictResponse {
  predictions: Prediction[];
  top_predictions: Prediction[];
  all_probabilities: Prediction[];
  model: string;
  num_classes: number;
  input_mode: InputMode;
  image_size: number;
  threshold_strategy: string;
  model_trained: boolean;
  warnings: string[];
  inference_ms: number;
  disclaimer: string;
}

export interface ExplainResponse {
  prediction: PredictResponse;
  selected_class: Prediction;
  images: {
    original: string;
    channels: { red: string; green: string; blue: string; yellow: string };
    heatmap: string;
    overlay: string;
    saliency_overlay: string;
  };
  method: string;
  cam_resolution: number;
  channel_attribution: Record<"red" | "green" | "blue" | "yellow", number>;
  explain_ms: number;
  interpretation_note: string;
}

export interface Health {
  status: "ok" | "degraded";
  model_loaded: boolean;
  model_trained: boolean;
  device: string;
  version: string;
}

export interface MetricSummary {
  macro_f1: number;
  macro_f1_present: number;
  n_classes_present: number;
  micro_f1: number;
  samples_f1: number;
  macro_precision: number;
  macro_recall: number;
  micro_precision: number;
  micro_recall: number;
  exact_match_ratio: number;
  hamming_loss: number;
  macro_roc_auc: number | null;
  macro_average_precision: number | null;
  n_samples: number;
}

export interface PerClass {
  class_id: number;
  class: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  roc_auc?: number;
  average_precision?: number;
}

export interface HistoryRow {
  epoch: number;
  train_loss: number;
  val_bce: number;
  "val_macro_f1@0.5": number;
  "val_macro_f1@best_global": number;
  best_global_t: number;
  epoch_seconds: number;
}

export interface Results {
  status: "pending" | "synthetic" | "trained";
  reason?: string;
  run_name?: string;
  mode?: string;
  image_size?: number;
  tta?: boolean;
  checkpoint_epoch?: number;
  selected_strategy?: "global" | "per_class";
  thresholds?: { global: number; per_class: Record<string, number> };
  split_counts?: { train: number; val: number; test: number };
  test?: Record<"fixed_0.5" | "global" | "per_class", MetricSummary>;
  val?: Record<"fixed_0.5" | "global" | "per_class", MetricSummary>;
  test_per_class?: PerClass[];
  history?: HistoryRow[];
  train_config?: {
    run?: Record<string, unknown>;
    train?: Record<string, unknown>;
    augment?: Record<string, unknown>;
    model?: Record<string, unknown>;
  };
  dataset?: {
    n_images: number;
    class_counts: Record<string, number>;
    labels_per_image: Record<string, number>;
    mean_labels_per_image: number;
    imbalance_ratio_max_min: number;
    native_sizes: Record<string, number>;
    duplicates: { pairs: number; rows_merged: number; groups: number; label_conflicts: number };
  } | null;
}

export interface Sample {
  id: string;
  labels: string[];
  split: string;
}
