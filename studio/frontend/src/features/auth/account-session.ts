// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useSyncExternalStore } from "react";
import {
  ensureLoginMode,
  getConfirmedLoginMode,
  getLoginMode,
  subscribeLoginMode,
} from "./login-client";
import {
  AUTH_SESSION_CLEARED_EVENT,
  AUTH_SESSION_STORED_EVENT,
  getAuthToken,
  getAuthSessionEpoch,
  getAuthSessionMark,
} from "./session";

/** Display policy only; the server validates the token and enforces owner access. */
// Reserved: validate_account_username rejects it, so no managed account can take it.
export const OWNER_USERNAME = "unsloth";

export function sessionAccount(
  token: string | null,
): { username: string; isOwner: boolean; tsidp: boolean } | null {
  if (!token) return null;
  try {
    const payload = JSON.parse(
      atob(token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/")),
    );
    if (typeof payload.sub !== "string") return null;
    return {
      username: payload.sub,
      tsidp: typeof payload.tsidp === "string",
      isOwner: payload.role
        ? payload.role === "owner"
        : payload.sub === OWNER_USERNAME,
    };
  } catch {
    return null;
  }
}

function subscribeSession(listener: () => void): () => void {
  const events = [
    AUTH_SESSION_STORED_EVENT,
    AUTH_SESSION_CLEARED_EVENT,
    "storage",
  ];
  for (const event of events) window.addEventListener(event, listener);
  return () => {
    for (const event of events) window.removeEventListener(event, listener);
  };
}
export function isAccountOwner(): boolean {
  return sessionAccount(getAuthToken())?.isOwner ?? false;
}

export function useTsidpSession(): boolean {
  return useSyncExternalStore(
    subscribeSession,
    () => sessionAccount(getAuthToken())?.tsidp ?? false,
    () => false,
  );
}

export function useTsidpSessionMark(): string | null {
  return useSyncExternalStore(
    subscribeSession,
    () => sessionAccount(getAuthToken())?.tsidp ? getAuthSessionMark() : null,
    () => null,
  );
}

export function useOwnerSessionMark(): string | null {
  return useSyncExternalStore(
    subscribeSession,
    () => {
      const account = sessionAccount(getAuthToken());
      if (!account?.isOwner) return null;
      return JSON.stringify([account.username, getAuthSessionMark(), getAuthSessionEpoch()]);
    },
    () => null,
  );
}

export function useIsAccountOwner(): boolean {
  return useSyncExternalStore(subscribeSession, isAccountOwner, () => false);
}
export function useConfirmedLoginMode() {
  return useSyncExternalStore(
    subscribeLoginMode,
    getConfirmedLoginMode,
    () => null,
  );
}
export function useLoginMode() {
  const mode = useSyncExternalStore(
    subscribeLoginMode,
    getLoginMode,
    () => "single" as const,
  );
  useEffect(ensureLoginMode, []);
  return mode;
}
/** The server enforces the same owner-only rule for unsandboxed tool calls. */
export function useFullAccessAllowed(): boolean {
  return useIsAccountOwner();
}

/** Remount account-specific views on sign-in, sign-out and cross-tab switches. */
export function useSessionKey(): string {
  return useSyncExternalStore(
    subscribeSession,
    () => JSON.stringify([getAuthSessionMark(), getAuthSessionEpoch()]),
    () => "",
  );
}
