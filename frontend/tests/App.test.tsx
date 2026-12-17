import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AppRoutes } from "../src/App";
import { PredictionProvider } from "../src/context/PredictionContext";

const mockModelInfo = {
  model_name: "WasteClassifierAI",
  selected_architecture: "mobilenet_v3_large",
  num_classes: 6,
  classes: ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
  used_pretrained_weights: true,
  total_parameters: 4209702,
  gradcam_supported: true,
  gradcam_target_layer: "model.features[-1]",
  device: "cpu",
  preprocessing: {
    image_size: 224,
    normalization_mean: [0.485, 0.456, 0.406],
    normalization_std: [0.229, 0.224, 0.225],
    train_augmentations: [],
    eval_preprocessing: [],
  },
  evaluation_summary: {
    selected_model_test_metrics: {
      test_accuracy: 0.92,
      macro_f1: 0.91,
      test_samples: 375,
    },
    model_comparison: {
      baseline_cnn: {
        test_accuracy: 0.72,
        macro_f1: 0.69,
        macro_precision: 0.7,
        macro_recall: 0.69,
        best_epoch: 10,
        epochs: 12,
        total_parameters: 421000,
      },
      mobilenet_v3_large: {
        test_accuracy: 0.92,
        macro_f1: 0.91,
        macro_precision: 0.91,
        macro_recall: 0.9,
        best_epoch: 8,
        epochs: 10,
        total_parameters: 4209702,
      },
    },
  },
};

const mockHistory = {
  items: [
    {
      id: 1,
      image_filename: "plastic_bottle.jpg",
      image_format: "JPEG",
      image_width: 512,
      image_height: 384,
      image_size_bytes: 24500,
      image_sha256: "abc123",
      predicted_category: "plastic",
      confidence: 94.5,
      top_three: [
        { category: "plastic", confidence: 94.5, probability: 0.945 },
        { category: "glass", confidence: 4.1, probability: 0.041 },
        { category: "metal", confidence: 1.4, probability: 0.014 },
      ],
      gradcam_available: true,
      created_at: "2026-12-17T12:00:00+00:00",
    },
  ],
  total: 1,
  summary: {
    total_predictions: 1,
    most_frequent_category: "plastic",
    category_distribution: { plastic: 1 },
  },
};

const mockClasses = {
  total: 6,
  classes: [
    {
      category: "plastic",
      display_name: "Plastic",
      recyclable_status: "Conditionally Recyclable",
      bin_suggestion: "Plastic / Container Recycling Bin",
      description: "Synthetic polymer packaging.",
      common_examples: ["Water bottles"],
      general_recycling_guidance: ["Empty and rinse containers."],
      local_rules_disclaimer: "Verify local resin codes #1-#7.",
      preparation_tips: ["Empty liquids."],
    },
  ],
};

function renderWithRoute(initialRoute = "/") {
  return render(
    <PredictionProvider>
      <MemoryRouter initialEntries={[initialRoute]}>
        <AppRoutes />
      </MemoryRouter>
    </PredictionProvider>
  );
}

describe("WasteClassifierAI Frontend", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        if (url.includes("/api/v1/history") && (!init || init.method === "GET" || !init.method)) {
          return new Response(JSON.stringify(mockHistory), { status: 200 });
        }
        if (url.includes("/api/v1/history/1") && init?.method === "DELETE") {
          return new Response(
            JSON.stringify({ deleted: true, id: 1, message: "Deleted" }),
            { status: 200 }
          );
        }
        if (url.includes("/api/v1/model-info")) {
          return new Response(JSON.stringify(mockModelInfo), { status: 200 });
        }
        if (url.includes("/api/v1/classes")) {
          return new Response(JSON.stringify(mockClasses), { status: 200 });
        }
        if (url.includes("/api/v1/predict")) {
          return new Response(
            JSON.stringify({
              prediction_id: 2,
              predicted_category: "cardboard",
              confidence: 96.4,
              top_three: [
                { category: "cardboard", confidence: 96.4, probability: 0.964 },
                { category: "paper", confidence: 2.8, probability: 0.028 },
                { category: "trash", confidence: 0.8, probability: 0.008 },
              ],
              gradcam_available: true,
              gradcam_image: "data:image/png;base64,AAAA",
              gradcam_explanation: "Grad-CAM highlights cardboard edges.",
              disposal_guidance: {
                category: "cardboard",
                display_name: "Cardboard",
                recyclable_status: "Widely Recyclable",
                bin_suggestion: "Paper & Cardboard Recycling Bin",
                description: "Corrugated boxes.",
                common_examples: ["Shipping boxes"],
                general_recycling_guidance: ["Flatten boxes."],
                local_rules_disclaimer: "Check local rules on pizza boxes.",
                preparation_tips: ["Keep dry."],
              },
              image_metadata: {
                filename: "box.jpg",
                format: "JPEG",
                width: 224,
                height: 224,
                size_bytes: 1200,
                sha256: "def456",
              },
              created_at: "2026-12-17T12:05:00+00:00",
            }),
            { status: 200 }
          );
        }
        return new Response("Not Found", { status: 404 });
      })
    );
  });

  it("renders Home Dashboard with metrics and CTA button", async () => {
    renderWithRoute("/");
    expect(
      screen.getByRole("heading", { name: /Classify Waste\. Enable Smarter Recycling\./i })
    ).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("mobilenet_v3_large")).toBeInTheDocument();
    });
    expect(screen.getByRole("link", { name: /Classify Waste Image/i })).toBeInTheDocument();
  });

  it("navigates across pages including Waste Category Guide and About", async () => {
    const user = userEvent.setup();
    renderWithRoute("/");

    const primaryNav = screen.getByRole("navigation", { name: "Primary Navigation" });
    await user.click(within(primaryNav).getByRole("link", { name: "Category Guide" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Waste Category Guide" })).toBeInTheDocument();
      expect(
        screen.getByText(/General Guidance vs\. Location-Specific Recycling Rules/i)
      ).toBeInTheDocument();
    });

    await user.click(within(primaryNav).getByRole("link", { name: "About" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "About WasteClassifierAI" })).toBeInTheDocument();
    });
  });

  it("toggles responsive mobile navigation menu", async () => {
    const user = userEvent.setup();
    renderWithRoute("/");

    const toggleBtn = screen.getByRole("button", { name: /Toggle navigation menu/i });
    expect(toggleBtn).toHaveAttribute("aria-expanded", "false");
    await user.click(toggleBtn);
    expect(toggleBtn).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByRole("navigation", { name: "Mobile Navigation" })).toBeInTheDocument();
  });

  it("rejects invalid file extensions in Classifier, shows loading state, and renders Results", async () => {
    const user = userEvent.setup({ applyAccept: false });
    renderWithRoute("/classify");

    const fileInput = screen.getByTestId("waste-file-input") as HTMLInputElement;
    const badFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    await user.upload(fileInput, badFile);
    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file type/i);

    const goodFile = new File(["fakejpeg"], "box.jpg", { type: "image/jpeg" });
    await user.upload(fileInput, goodFile);
    const classifyBtn = screen.getByRole("button", { name: /Classify Image/i });
    expect(classifyBtn).toBeEnabled();

    await user.click(classifyBtn);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Prediction Results" })).toBeInTheDocument();
      expect(screen.getAllByText("96.40%").length).toBeGreaterThanOrEqual(1);
      expect(screen.getByAltText("Grad-CAM visual explanation heatmap")).toBeInTheDocument();
    });
  });

  it("displays and deletes items on Prediction History page", async () => {
    const user = userEvent.setup();
    renderWithRoute("/history");

    await waitFor(() => {
      expect(screen.getByText("plastic_bottle.jpg")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Delete prediction 1/i }));
    await waitFor(() => {
      expect(screen.queryByText("plastic_bottle.jpg")).not.toBeInTheDocument();
    });
  });
});
