// SPDX-License-Identifier: AGPL-3.0-only
import type { DiffusionLoadProgress } from "../api";

const stages: Record<string, string> = {
  preparing: "Preparing the model",
  prefetching: "Checking model files",
  loading_pipeline: "Loading image pipeline",
  loading_quantized_weights: "Loading quantized weights",
  materializing_weights: "Preparing weights",
  placement: "Placing model components",
  reading_weights: "Reading weights",
  quantization: "Quantizing weights",
  device_transfer: "Moving weights to the device",
  attention: "Setting up attention",
  compilation: "Compiling the model",
};

export function imageLoadStatus(
  p: DiffusionLoadProgress,
  bytes = (n: number) => `${n} B`,
) {
  const cancelling = p.phase === "cancelling";
  const download =
    p.phase === "downloading" &&
    p.bytes_total > 0 &&
    p.bytes_downloaded < p.bytes_total;
  const elapsed = cancelling ? p.cancel_elapsed_s : p.stage_elapsed_s;
  const time = elapsed == null ? "" : ` · ${Math.floor(elapsed)}s`;
  const stage =
    p.load_stage && Object.hasOwn(stages, p.load_stage)
      ? stages[p.load_stage]
      : null;
  const brief = cancelling
    ? "Cancelling image load"
    : p.phase === "saving_chat_context"
      ? "Saving chat context"
      : download
        ? "Downloading model files"
        : (stage ?? "Loading image model");
  const detail = cancelling
    ? p.cancel_stuck
      ? "The worker is still busy. New loads must wait for cleanup"
      : "Waiting for the worker to stop and release memory"
    : p.phase === "saving_chat_context"
      ? "Saving the chat model’s context so it can resume"
      : p.bytes_total > 0 && !download
        ? "Model files available"
        : "Preparing the model";
  return {
    brief: brief + time,
    title: `${brief}…`,
    message: detail + time,
    progressPercent: download
      ? Math.min(99, (100 * p.bytes_downloaded) / p.bytes_total)
      : null,
    progressLabel: download
      ? `${bytes(p.bytes_downloaded)} of ${bytes(p.bytes_total)}`
      : null,
  };
}

export async function waitForImageCleanup(
  read: () => Promise<DiffusionLoadProgress>,
  update: (progress: DiffusionLoadProgress) => void,
  pause = () => new Promise<void>((resolve) => setTimeout(resolve, 1500)),
) {
  let failures = 0;
  for (;;) {
    let progress: DiffusionLoadProgress;
    try {
      progress = await read();
      failures = 0;
    } catch (error) {
      if (
        ++failures >= 3 ||
        (error instanceof Error && error.name === "AbortError")
      )
        throw error;
      await pause();
      continue;
    }
    if (progress.phase === "error")
      throw new Error(progress.error || "Image load cleanup failed.");
    if (progress.phase !== "cancelling") return;
    update(progress);
    await pause();
  }
}
