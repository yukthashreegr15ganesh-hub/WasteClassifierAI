import React, { useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { AlertCircle, FileImage, Loader2, Sparkles, UploadCloud, X } from "lucide-react";
import { classifyWasteImage } from "../services/api";
import { usePredictionContext } from "../context/PredictionContext";
import { formatBytes } from "../utils/categoryTheme";

const ACCEPTED_MIME_TYPES = ["image/jpeg", "image/jpg", "image/png", "image/webp"];
const ACCEPTED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MAX_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

export function ClassifierPage() {
  const navigate = useNavigate();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const { setLatestPrediction } = usePredictionContext();

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const validateAndSelectFile = (file: File) => {
    setErrorMsg(null);
    const lowerName = file.name.toLowerCase();
    const hasValidExt = ACCEPTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
    const hasValidMime = !file.type || ACCEPTED_MIME_TYPES.includes(file.type.toLowerCase());

    if (!hasValidExt || !hasValidMime) {
      setErrorMsg("Unsupported file type. Please upload a JPEG, PNG, or WEBP image.");
      return;
    }

    if (file.size === 0) {
      setErrorMsg("The selected file is empty.");
      return;
    }

    if (file.size > MAX_FILE_BYTES) {
      setErrorMsg("File exceeds the 10 MB maximum upload limit.");
      return;
    }

    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = () => {
      setPreviewUrl(typeof reader.result === "string" ? reader.result : null);
    };
    reader.readAsDataURL(file);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      validateAndSelectFile(file);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      validateAndSelectFile(file);
    }
  };

  const handleClear = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setErrorMsg(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const handleClassify = async () => {
    if (!selectedFile) {
      setErrorMsg("Please select or drop a waste image first.");
      return;
    }

    setIsLoading(true);
    setErrorMsg(null);
    try {
      const result = await classifyWasteImage(selectedFile);
      setLatestPrediction(result, previewUrl);
      navigate("/results");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to classify image.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div className="space-y-2">
        <h1 className="text-2xl font-bold text-forest-900 sm:text-3xl">Waste Image Classifier</h1>
        <p className="text-sm text-forest-700">
          Upload a clear photo of a single waste item (JPEG, PNG, or WEBP up to 10 MB). The trained
          PyTorch model will classify it and generate a Grad-CAM heatmap.
        </p>
      </div>

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800"
        >
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
          <span>{errorMsg}</span>
        </div>
      )}

      <div className="rounded-2xl border border-green-200 bg-white p-6 shadow-sm">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          className={`flex flex-col items-center justify-center rounded-2xl border-2 border-dashed p-8 text-center transition ${
            isDragging
              ? "border-emerald-500 bg-emerald-50"
              : "border-green-300 bg-mint-50/70 hover:border-emerald-400"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
            onChange={handleFileChange}
            className="hidden"
            aria-label="Upload waste image"
            data-testid="waste-file-input"
          />

          <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-emerald-100 text-emerald-700">
            <UploadCloud className="h-7 w-7" />
          </div>
          <p className="mt-4 text-base font-semibold text-forest-900">
            Drag and drop a waste image here
          </p>
          <p className="mt-1 text-xs text-forest-700">
            Supports JPEG, PNG, and WEBP · Maximum 10 MB
          </p>
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            disabled={isLoading}
            className="mt-4 rounded-xl border border-emerald-300 bg-white px-5 py-2.5 text-sm font-semibold text-emerald-800 shadow-sm transition hover:bg-emerald-50 disabled:opacity-50"
          >
            Browse Image
          </button>
        </div>

        {selectedFile && (
          <div className="mt-6 rounded-2xl border border-green-200 bg-mint-50 p-4">
            <div className="flex items-center justify-between gap-4">
              <div className="flex items-center gap-3 min-w-0">
                <FileImage className="h-5 w-5 shrink-0 text-emerald-700" />
                <div className="min-w-0">
                  <p className="truncate text-sm font-semibold text-forest-900">
                    {selectedFile.name}
                  </p>
                  <p className="text-xs text-forest-700">
                    {formatBytes(selectedFile.size)} · {selectedFile.type || "image"}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={handleClear}
                disabled={isLoading}
                className="rounded-lg p-1.5 text-forest-700 hover:bg-green-200/60"
                aria-label="Remove selected image"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {previewUrl && (
              <div className="mt-4 overflow-hidden rounded-xl border border-green-200 bg-white p-2">
                <img
                  src={previewUrl}
                  alt="Selected waste item preview"
                  className="mx-auto max-h-72 rounded-lg object-contain"
                />
              </div>
            )}
          </div>
        )}

        <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-xs text-forest-700">
            Images are resized to 224×224 and normalized identically to model training.
          </p>
          <button
            type="button"
            onClick={handleClassify}
            disabled={!selectedFile || isLoading}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-emerald-600 px-6 py-3 text-sm font-semibold text-white shadow-sm transition hover:bg-emerald-700 disabled:cursor-not-allowed disabled:bg-emerald-300"
          >
            {isLoading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Classifying Image...
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Classify Image
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
