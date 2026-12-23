# Tailscale sign-in for Studio

This optional integration uses [Tailscale’s experimental self-hosted tsidp](https://tailscale.com/docs/features/tsidp) as Studio’s only interactive sign-in method. It applies to the Studio web server. It does not configure how users join a tailnet.

With no configuration or prior activation, existing Studio installations keep their usual sign-in behavior. **Activation is permanent for this Studio home.** Removing the configuration after activation locks Studio. There is no password reset or local recovery login.

## Prepare the tailnet

1. Run a persistent tsidp instance inside your tailnet, with MagicDNS, HTTPS and persistent state. Follow [Tailscale’s configuration guide](https://tailscale.com/docs/reference/tsidp-configuration). Grant only the necessary users access to Studio and tsidp. Limit tsidp administration to trusted operators. Keep STS/token exchange and custom identity claims disabled. Do not use Funnel.
2. Expose Studio at one dedicated HTTPS origin, at the site root. Terminate TLS at a trusted proxy or the server. Restrict access to its backend port. Do not publish via a public tunnel, share the origin with other applications, or log callback query strings, authorization headers, cookies, request bodies or token responses. The Studio host must reach tsidp over HTTPS with a trusted certificate. Studio limits sign-in starts to 12 per client address per minute. If all requests come through a reverse proxy, set `UNSLOTH_STUDIO_TRUST_FORWARDED=1` only when the backend is reachable exclusively through a trusted proxy that sets or appends the real client address to `X-Forwarded-For`. Otherwise the clients share a limit. The browser must run on a user-owned tailnet node. On a shared device, the identity is the node owner, regardless of who is at the keyboard. Tagged nodes have no user identity.
3. Use a single Studio web server process. The sign-in transaction lives in memory for five minutes. A restart or switching workers during sign-in requires starting again. Stop older Studio servers on the same home, including desktop instances. Use a matching current CLI, backend and frontend. Desktop-owned servers and Colab cannot activate this integration.
4. In the tsidp admin UI create a confidential OIDC client. Register exactly `https://studio.example.ts.net/api/auth/tsidp/callback`, substituting the real Studio origin. Keep the client ID and secret private. Studio requests only `openid`, with authorization code, PKCE S256 and `client_secret_basic`. There is no dynamic registration or secretless client.

## Identify the accounts before switching

On the intended owner’s authenticated, untagged node, inspect `tailscale status --json`. Match `Self.UserID` to the corresponding `User` entry. Cross-check the node from a trusted tailnet device with `tailscale whois --json <node-IP>`, matching `Node.User` and `UserProfile.ID`. Verify ownership with the administrator. Use the exact decimal user ID, preserving all digits. Do not substitute the node ID, login name or email.

For user ID 123456, the subject is `userid:123456`. This profile follows [tsidp’s ID token construction](https://github.com/tailscale/tsidp/blob/v0.0.23/server/token.go) and [Tailscale’s UserID.String](https://github.com/tailscale/tailscale/blob/main/tailcfg/tailcfg.go). The local mock tests pin that subject format and RS256. No live provider compatibility check was performed. Verify your tsidp version before migration without collecting tokens or enabling token logging.

The owner always has Studio ID `owner` and is configured separately. For an existing installation, start with an empty `accounts` object in the configuration below. Before confirming the switch, sign in as the local owner and open Settings → Accounts. Copy each managed account’s 32-character lowercase hexadecimal ID into the mapping and verify each pairing independently. Replace the file before starting Tailscale sign-in. Mapping a subject grants access to that account’s existing data and credentials. Usernames are reusable and never establish a link.

## Configure Studio

Back up the whole Studio home with the service stopped. Keep the backup private, including the database, encryption keys and any old login material. Plan a maintenance window and notify users. Stop jobs that should not continue across a change of identity.

Place a UTF-8 JSON file at `<Studio home>/auth/tsidp.json`. The home is the directory selected by `UNSLOTH_STUDIO_HOME` or Studio’s default home. Keep the auth directory private (0700). Use a regular file owned by the Studio process user with mode 0600 or 0400 on a POSIX system. Write a private temporary file in the same directory and rename it atomically. Avoid editor backups. The file cannot be a link, have multiple hard links or exceed 64 KiB.

```json
{
  "version": 1,
  "issuer": "https://idp.example.ts.net",
  "public_origin": "https://studio.example.ts.net",
  "client_id": "replace-with-client-id",
  "client_secret": "replace-with-client-secret",
  "owner_subject": "userid:123456",
  "accounts": {
    "userid:789012": "0123456789abcdef0123456789abcdef"
  }
}
```

Use canonical lowercase HTTPS origins with no trailing slash, path, user information, query or fragment. Omit the default port. The issuer must exactly match discovery and the signed issuer claim. Studio pins the provider’s [discovery endpoints](https://github.com/tailscale/tsidp/blob/v0.0.23/server/oauth-metadata.go) on that origin, rejects redirects and verifies the key ID, signature, timestamps, nonce, audience and authorized party. Keep clocks synchronized.

The client ID and secret must each contain 1 to 512 ASCII letters, digits or characters from `._~-`. Each subject and each managed ID may occur only once. Use an empty `accounts` object for a new installation. Any extra fields, duplicate JSON keys, owner aliases or malformed mappings invalidate the file.

Before activation, remove `--password` and `UNSLOTH_STUDIO_PASSWORD` from service startup settings. In Tailscale mode an explicit password argument stops startup. Studio ignores a leftover password environment variable with a warning.

## Activate

- **New installation.** Start Studio with the file in place. Studio records the authentication mode without seeding a password. Only a successful Tailscale sign-in by the configured owner creates the first account. No confirmation is needed because there are no prior accounts to migrate.
- **Existing installation.** Local sign-in and the first-login password requirement remain in force until confirmation. An invalid draft shows a warning and prevents Tailscale sign-in. A fresh home with a malformed file stays locked until repaired. Sign out, open the configured Studio origin and choose **Sign in with Tailscale**. Only the configured owner can preview the change. Review the affected active owner keys and each managed account’s mapping and key prefixes. Unmapped users lose access and need replacement keys after linking. Mapped users must sign in once before their keys work again. Jobs using these credentials can fail during the change. Cancel before confirmation to leave credentials intact. You may remove the file before activation to abandon the change.
- **Confirm once.** Choose **Switch to Tailscale only**. A changed configuration or key list requires starting again. In one database transaction Studio rotates every account’s signing secret, invalidates existing access and refresh sessions, clears password salts, hashes, setup codes and desktop authentication, records activation and opens a new owner session. It removes saved bootstrap, desktop and Colab login files after commit and retries cleanup on startup. Check warnings for files requiring manual removal. This does not erase backups, browser password managers, filesystem snapshots or historical SQLite pages.

Account IDs, roles, data, model permissions, encryption keys and provider credentials remain in place. Existing tasks and separately issued sharing capabilities such as preview links have their own lifetimes. Keyless access, desktop login, local bootstrap, terminal password changes, CLI password resets and direct CLI credential minting no longer grant access. Launch the web server with `unsloth studio`. Workflows that automatically mint a local owner key, including `unsloth studio run`, require a different workflow using an explicitly issued Studio key.

## Onboard users and replace API keys

1. In Settings → Accounts create a managed account. Copy its immutable ID. No setup code or password is issued. Add the verified Tailscale subject and ID to `accounts` and atomically replace the file. The user signs in at the configured Studio origin. Renaming a Studio account does not change the mapping.
2. Each linked user can open Settings → API and create, list or revoke their own Studio keys without a password. Select the narrowest scope and a suitable expiry. Copy the new key once into the client’s secret store and replace its bearer credential. Test with an allowed endpoint such as `GET /v1/models`. Reapply any required per-key connection grants. Never use a Tailscale ID or access token as a Studio API key.
3. **Unlinked owner keys stop working at activation.** Their database records remain unbound and are reported inactive. Reissue them, including credentials used by desktop integrations, CLI clients or scripts. Remove obsolete local `.cli_api_key_*` cache files from the private auth directory once those clients have migrated. New external owner keys explicitly belong to `owner`. Existing managed keys are dormant until their mapped user proves the same identity configured at cutover. Without that initial mapping, issue replacements. Internal workflow keys remain hidden and follow their expiry and cleanup rules.

## Account profile

On each mapped account’s first sign-in (or next sign-in after upgrade), Studio saves the verified subject, node and tailnet in the private auth database. It uses the access token only for a bounded GET to the issuer’s `/userinfo` without redirects. In [tsidp v0.0.21](https://github.com/tailscale/tsidp/blob/v0.0.21/server/userinfo.go), `openid` alone can supply name, username, email and picture. Studio accepts these only for the same subject. Missing fields are retried on later sign-ins. Existing values stay fixed, so node and tailnet describe the initial import, not current network access.

Settings → Account shows these details only to the signed-in user. Local names and photos take precedence. The browser can load HTTPS avatars from GitHub, Google or Gravatar without sending a referrer or cross-origin credentials. Other valid picture URLs appear as text. No profile field grants permissions or changes a Studio login. Reassignment replaces the imported profile when the new identity signs in. Local personalization stays with the Studio account.

## Revoke access and recover

Removing a mapping immediately blocks subsequent session, refresh and API key checks for that user. Restoring the same mapping can restore still-valid credentials. For permanent revocation, disable the managed account in Studio before removing its mapping. Disablement retires the account’s sessions and keys. Reassigning an account or changing the issuer blocks the old credentials and retires them when the new identity first signs in. Reversing that reassignment cannot restore retired keys. The new person inherits the account’s stored data. Prefer a new account for a different person.

Studio checks its local mappings on use. It does not poll Tailscale membership or introspect provider tokens. Revoking tailnet access alone may leave existing Studio sessions and keys valid on reachable networks. Remove the mapping or disable the account as well. Signing out revokes refresh credentials, while already issued access tokens expire normally.

A provider outage prevents new sign-ins. Existing Studio sessions, refresh and API keys can continue while their local bindings remain valid. Missing, insecure or invalid configuration after activation blocks all of them, even after restart. A failed refresh during a configuration outage returns HTTP 503 and preserves the original token expiry. Repair the file locally with the correct issuer, owner subject, permissions and client credentials. For a lost owner identity, a trusted host operator must verify the replacement and update `owner_subject` in the private file. Renew any affected keys after the replacement signs in. Do not delete the marker, reset the database or run an older Studio version against this home.
