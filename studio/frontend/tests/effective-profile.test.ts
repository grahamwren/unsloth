// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import assert from "node:assert/strict";
import test from "node:test";
import { loadWithStubs, stubJsxRuntime, type StubElement } from "./helpers/module-stubs.ts";
import { addressName } from "../src/features/profile/utils/address-name.ts";
import { decodeJwtSubject } from "../src/features/profile/utils/jwt-subject.ts";
import { initialsFromName } from "../src/features/profile/utils/avatar-initials.ts";

test("account identity supplies the sidebar name and avatar unless a display name is set", () => {
  const { avatarUrl } = loadWithStubs<{ avatarUrl: (value?: string) => string | null }>(
    new URL("../src/features/profile/hooks/tailscale-profile.tsx", import.meta.url),
    {
      react: { createContext: () => ({}) },
      "react/jsx-runtime": {},
      "@/features/auth": {},
      "@/features/auth/account-session": {},
    },
  );
  for (const unsafe of ["http://lh3.googleusercontent.com/a", "https://localhost/a",
    "https://avatars.githubusercontent.com@host/a", "data:image/svg+xml,bad", "https://lh3.googleusercontent.com.evil/a"]) {
    assert.equal(avatarUrl(unsafe), null);
  }
  let token: string | null = null;
  const profile = { displayName: "", nickname: "", avatarDataUrl: null as string | null };
  let tailscale: { name: string; picture: string } | null = null;
  const { useEffectiveProfile: renderProfile } = loadWithStubs<{
    useEffectiveProfile: () => {
      displayTitle: string;
      avatarDataUrl: string | null;
      addressName: string;
      sessionSub: string | null;
    };
  }>(
    new URL(
      "../src/features/profile/hooks/use-effective-profile.ts",
      import.meta.url,
    ),
    {
      "@/features/auth": { getAuthToken: () => token, OWNER_USERNAME: "unsloth" },
      "./tailscale-profile": { avatarUrl, useTailscaleProfile: () => tailscale },
      "../utils/address-name": { addressName },
      "../utils/jwt-subject": { decodeJwtSubject },
      "../stores/user-profile-store": {
        useUserProfileStore: (select: (state: typeof profile) => unknown) =>
          select(profile),
      },
    },
  );

  // The owner's reserved id "unsloth" displays as "Unsloth"; other usernames show verbatim.
  for (const [username, shown] of [
    ["unsloth", "Unsloth"],
    ["alice", "alice"],
    ["bob", "bob"],
  ]) {
    token = `test.${Buffer.from(JSON.stringify({ sub: username })).toString("base64url")}.test`;
    const effective = renderProfile();
    assert.equal(effective.displayTitle, shown);
    assert.equal(effective.addressName, shown);
    assert.equal(effective.sessionSub, username);
    assert.equal(
      initialsFromName(effective.displayTitle),
      username[0].toUpperCase(),
    );
  }

  tailscale = { name: "Bob Smith", picture: "https://avatars.githubusercontent.com/u/1" };
  assert.equal(renderProfile().displayTitle, "Bob Smith");
  assert.equal(renderProfile().addressName, "Bob");
  assert.equal(renderProfile().avatarDataUrl, tailscale.picture);
  assert.equal(renderProfile().sessionSub, "bob");
  profile.avatarDataUrl = "data:image/png;base64,local";
  assert.equal(renderProfile().avatarDataUrl, profile.avatarDataUrl);
  profile.displayName = "  Robert Smith  ";
  profile.nickname = "Rob";
  assert.equal(renderProfile().displayTitle, "Robert Smith");
  assert.equal(renderProfile().addressName, "Rob");

  tailscale = null;
  profile.displayName = "  ";
  assert.equal(renderProfile().displayTitle, "bob");
  for (const invalidToken of [null, "invalid-token"]) {
    token = invalidToken;
    assert.equal(renderProfile().displayTitle, "Unsloth");
  }
});

test("a late profile response cannot appear after a session change", async () => {
  let mark = "first";
  let loaded: unknown;
  let finish!: (response: Response) => void;
  const response = new Promise<Response>((resolve) => { finish = resolve; });
  const { TailscaleProfileProvider } = loadWithStubs<{
    TailscaleProfileProvider: (props: { children: null }) => StubElement;
  }>(new URL("../src/features/profile/hooks/tailscale-profile.tsx", import.meta.url), {
    react: {
      createContext: () => ({}),
      useState: () => [loaded, (next: unknown) => { loaded = next; }],
      useEffect: (effect: () => void) => effect(),
    },
    "react/jsx-runtime": stubJsxRuntime(),
    "@/features/auth": { authFetch: () => response, getAuthSessionMark: () => mark },
    "@/features/auth/account-session": { useTsidpSessionMark: () => mark },
  });
  TailscaleProfileProvider({ children: null });
  mark = "second";
  finish(Response.json({ tailscale: { sub: "userid:1" } }));
  await new Promise((resolve) => setImmediate(resolve));
  assert.equal(loaded, null);
  loaded = { mark: "first", profile: { sub: "userid:1" } };
  assert.equal(TailscaleProfileProvider({ children: null }).props.value, null);
});
