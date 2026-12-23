// SPDX-License-Identifier: AGPL-3.0-only
import { getAuthSessionEpoch } from "@/features/auth";
import { toast } from "@/lib/toast";
import { getDiffusionLoadProgress } from "../api";
import { imageLoadStatus, waitForImageCleanup } from "./load-stage";

export async function monitorImageCleanup() {
  const session = getAuthSessionEpoch();
  function checkSession() {
    if (session !== getAuthSessionEpoch())
      throw new DOMException("Session changed", "AbortError");
  }
  const id = toast.loading("Cancelling image load…", { duration: Number.POSITIVE_INFINITY });
  try {
    await waitForImageCleanup(
      async () => {
        checkSession();
        const progress = await getDiffusionLoadProgress(
          AbortSignal.timeout(10000),
        );
        checkSession();
        return progress;
      },
      (progress) =>
        toast.loading("Cancelling image load…", {
          id,
          description: imageLoadStatus(progress).message,
          duration: Number.POSITIVE_INFINITY,
        }),
    );
  } finally {
    toast.dismiss(id);
  }
}
