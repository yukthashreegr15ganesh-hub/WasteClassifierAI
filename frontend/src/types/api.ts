export interface TopPrediction {
  category: string;
  confidence: number;
  probability: number;
}

export interface DisposalGuidance {
  category: string;
  display_name: string;
  recyclable_status: string;
  bin_suggestion: string;
  description: string;
  common_examples: string[];
  general_recycling_guidance: string[];
  local_rules_disclaimer: string;
  preparation_tips: string[];
}

export interface ImageMetadata {
  filename: string;
  format: string;
  width: number;
  height: number;
  size_bytes: number;
  sha256: string;
}

export interface PredictionResponse {
  prediction_id: number;
  predicted_category: string;
  confidence: number;
  top_three: TopPrediction[];
  gradcam_available: boolean;
  gradcam_image: string | null;
  gradcam_explanation: string;
  disposal_guidance: DisposalGuidance;
  image_metadata: ImageMetadata;
  created_at: string;
}

export interface HistoryItem {
  id: number;
  image_filename: string;
  image_format: string;
  image_width: number;
  image_height: number;
  image_size_bytes: number;
  image_sha256: string;
  predicted_category: string;
  confidence: number;
  top_three: TopPrediction[];
  gradcam_available: boolean;
  created_at: string;
}

export interface HistorySummary {
  total_predictions: number;
  most_frequent_category: string | null;
  category_distribution: Record<string, number>;
}

export interface HistoryResponse {
  items: HistoryItem[];
  total: number;
  summary: HistorySummary;
}

export interface ModelEvaluationSnapshot {
  test_accuracy: number;
  macro_f1: number;
  macro_precision: number;
  macro_recall: number;
  best_epoch: number;
  epochs: number;
  total_parameters: number;
}

export interface ModelInfoResponse {
  model_name: string;
  selected_architecture: string;
  num_classes: number;
  classes: string[];
  used_pretrained_weights: boolean;
  total_parameters: number;
  gradcam_supported: boolean;
  gradcam_target_layer: string;
  device: string;
  preprocessing: {
    image_size: number;
    normalization_mean: number[];
    normalization_std: number[];
    train_augmentations: string[];
    eval_preprocessing: string[];
  };
  evaluation_summary: {
    selected_model_test_metrics: {
      test_accuracy?: number;
      macro_precision?: number;
      macro_recall?: number;
      macro_f1?: number;
      test_samples?: number;
      confusion_matrix?: number[][];
    };
    model_comparison: Record<string, ModelEvaluationSnapshot>;
  };
}

export interface ClassesResponse {
  classes: DisposalGuidance[];
  total: number;
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  database_ready: boolean;
  selected_architecture: string | null;
  device: string;
}
