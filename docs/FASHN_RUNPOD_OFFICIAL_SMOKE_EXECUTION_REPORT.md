# FASHN RunPod Official Example Execution Report

**Date:** 19 October 2026  
**Pod:** fixed_beige_fox-migration  
**Requested milestone:** Transfer the prepared FASHN VTON v1.5 evaluation files, run preflight and bootstrap, and generate the official example on an RTX 4090.

## Result

Execution is blocked at SSH authentication. Remote work stopped before file transfer, preflight, installation, model download, or inference. No generated image exists, so successful FASHN inference is not claimed.

## Checks completed

- Windows OpenSSH and SCP are installed and callable.
- The local private and public key files exist and are non-empty. The private key contents were not displayed or copied.
- Strict SSH host-key checking remained enabled.
- The most recently used RunPod endpoint was reachable and presented the expected known host key.
- The SSH server recognized the offered `runpod_fashn` public key and the client successfully signed the authentication request.
- Authentication then ended with the exact error `Permission denied (publickey,password).`
- A second previously used endpoint was checked once and returned the exact error `Connection refused.`
- Retrying the reachable endpoint with `IdentitiesOnly=yes` did not change the result.
- Retrying with unbound public-key authentication did not change the result.

## What was not executed

- No project archive was uploaded.
- No checksum was verified remotely.
- `preflight.sh` was not run.
- `bootstrap.sh` was not run.
- No dependency versions or model code were changed.
- No model weights were downloaded.
- No model was loaded and no GPU inference was run.
- No private photographs were transferred or tested.
- No remote logs, metrics, or output image were created because authenticated access was never established.

## Finding

The reachable SSH service recognizes the local key but does not complete authentication for the current connection. This points to an SSH authorization or current endpoint problem on the migrated Pod, not a confirmed FASHN, Python, CUDA, or dependency failure. The exact server-side reason remains unverified because remote shell access was not obtained.

## Required next action

1. Stop the paid Pod now to prevent additional GPU billing.
2. When ready to retry, start the Pod and open its RunPod **Connect** panel.
3. Confirm that the public key corresponding to `%USERPROFILE%\.ssh\runpod_fashn` is attached to the migrated Pod. Never share the private key or its contents.
4. Copy the current **SSH over exposed TCP** command from RunPod. The host and mapped port can change after migration or restart.
5. Provide that exact SSH command for the next execution attempt. It should contain only the username, host, port, and local key path; it must not contain a password, token, or private-key contents.

After authenticated SSH succeeds, the prepared sequence remains: transfer the audited Git-only archive, compare SHA-256 checksums, verify the RTX 4090 and `/workspace`, run `preflight.sh`, run `bootstrap.sh` only if preflight passes, then run the official example and preserve its image, metrics, and logs under `/workspace`.

## Billing safety

RunPod compute billing continues while the Pod is running even though this execution is blocked. Stop the Pod in the RunPod console now, then verify that its status is **Stopped** while keeping the `catvton-model-storage` network volume intact.
