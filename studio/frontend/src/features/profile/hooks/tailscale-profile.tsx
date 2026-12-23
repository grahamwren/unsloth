// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { authFetch, getAuthSessionMark } from "@/features/auth";
import { useTsidpSessionMark } from "@/features/auth/account-session";

type Profile = {
  sub: string;
  name?: string;
  username?: string;
  email?: string;
  picture?: string;
  node?: string;
  tailnet?: string;
};

const ProfileContext = createContext<Profile | null>(null);

// Keep provider defaults out of the editable, persisted personalization store.
export function TailscaleProfileProvider({ children }: { children: ReactNode }) {
  const mark = useTsidpSessionMark();
  const [loaded, setLoaded] = useState<{ mark: string; profile: Profile } | null>(null);
  useEffect(() => {
    setLoaded(null);
    if (!mark) return;
    const controller = new AbortController();
    const { signal } = controller;
    void authFetch("/api/auth/account", { signal, cache: "no-store" })
      .then(async (response) => {
        if (!response.ok) return;
        const { tailscale } = await response.json();
        if (tailscale && !signal.aborted && mark === getAuthSessionMark()) {
          setLoaded({ mark, profile: tailscale });
        }
      })
      .catch(() => {}); // Optional profile. Never log a provider response.
    return () => controller.abort();
  }, [mark]);

  return (
    <ProfileContext.Provider value={loaded && loaded.mark === mark ? loaded.profile : null}>
      {children}
    </ProfileContext.Provider>
  );
}

export function useTailscaleProfile() {
  return useContext(ProfileContext);
}

// Only load known avatar hosts. Other HTTPS pictures remain visible as text.
export function avatarUrl(picture?: string): string | null {
  return picture && /^https:\/\/(?:avatars\.githubusercontent\.com|lh[0-9]+\.googleusercontent\.com|(?:www\.|secure\.)?gravatar\.com)\/[^\\\s#]+$/.test(picture)
    ? picture
    : null;
}
