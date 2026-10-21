# RunPod SSH Authentication Review and Agent Setup

**Date:** 19 October 2026  
**Scope:** Offline review only. No RunPod connection, network probe, paid-resource action, private-key inspection, or passphrase access was performed.

## Conclusion

The successful Windows PowerShell login proves that the `runpod_fashn` key, its passphrase, and a direct TCP RunPod endpoint worked together at least once. The later Codex failure does not invalidate that success.

Codex currently cannot reproduce the interactive login reliably because its command channel cannot safely answer a private-key passphrase prompt, while the Windows `ssh-agent` service is disabled and stopped. Endpoint freshness is also a material risk: local history contains two different mapped SSH ports and two different redacted endpoint identities. The later automated attempt recovered an endpoint from history instead of reading the current RunPod Connect panel.

The recommended solution is for the user to unlock the key once in an explicitly authorized Windows `ssh-agent` session. Codex can then verify agent visibility locally and, only after separate approval and endpoint refresh, use non-interactive public-key authentication without ever receiving the passphrase.

## Verified findings

- The user reached an Ubuntu 22.04 welcome message and a `root@...` prompt from Windows PowerShell. This proves one real authenticated session succeeded.
- Codex commands run under the same Windows account, `FarruxHP_2000`.
- OpenSSH for Windows 9.5p1 is installed.
- `%USERPROFILE%\.ssh\runpod_fashn` and its `.pub` file exist and are non-empty. Their private contents were not read.
- No SSH config file exists, so every connection depends on explicit username, host, port, and identity arguments.
- The Windows `ssh-agent` service is currently `Disabled` and `Stopped`.
- `SSH_AUTH_SOCK` is not set, and `ssh-add -l` returns `Error connecting to agent: No such file or directory.`
- Redacted command-history analysis found two distinct direct-TCP endpoints with different mapped ports. Both command shapes selected user `root` and identity file `runpod_fashn`.
- The later Codex command explicitly selected the key, mapped port, `root` user, `IdentitiesOnly=yes`, and strict host-key checking. Its basic construction was correct.
- The later verbose SSH trace reported that the server recognized the offered public key and that the client reached the signing step before authentication ended with `Permission denied (publickey,password)`.
- Trying unbound public-key authentication did not change the failure, so host-bound signature mode is not supported as the primary explanation.

## Likely cause and remaining hypotheses

**Most likely operational cause:** the endpoint or Pod-side SSH authorization state was no longer identical to the state used by the successful manual login. The endpoint had changed at least once, and RunPod mapped host and port values can change after migration or restart. This remains a hypothesis because no network check is authorized in this review.

**Confirmed reliability gap:** the automated command channel has no usable SSH agent and should not be expected to answer a passphrase prompt. `BatchMode=yes` deliberately prevents interactive password and passphrase prompts. This explains why direct use of a passphrase-protected key is not a safe repeatable method for Codex.

**Important qualification:** the captured debug trace reached the signing step, so missing passphrase interaction alone does not fully explain that specific final server denial. A stale endpoint, changed Pod authorization state, proxy-to-container authorization difference, or other server-side policy may also have contributed. These possibilities cannot be distinguished offline.

## Secure setup steps

Keep the RunPod Pod stopped while completing steps 1 through 4. These steps make no RunPod connection.

### 1 Enable the Windows agent manually

Open **PowerShell as Administrator** and run:

```powershell
Set-Service -Name ssh-agent -StartupType Manual
Start-Service -Name ssh-agent
Get-Service -Name ssh-agent
```

The final command should show `Running`. Setting the service to `Manual` avoids starting it automatically at every Windows boot.

### 2 Add the key in the user session

Close the Administrator window. Open a normal PowerShell window as the regular Windows user and run:

```powershell
ssh-add -t 4h "$env:USERPROFILE\.ssh\runpod_fashn"
```

Enter the key passphrase only into that local PowerShell prompt. Do not paste it into chat, a script, an environment variable, SSH config, command history, or the repository. The four-hour lifetime limits how long the unlocked identity remains available.

### 3 Verify the public fingerprint locally

Run:

```powershell
ssh-keygen -lf "$env:USERPROFILE\.ssh\runpod_fashn.pub"
ssh-add -l
```

The two public fingerprints must match. Public fingerprints are safe to compare; the passphrase and private key remain secret.

### 4 Let Codex perform an offline agent check

Authorize Codex to run only `ssh-add -l`. If Codex sees the same public fingerprint, agent reuse is verified locally. If it still reports that no agent exists or lists no matching identity, stop. Do not attempt a network connection and do not send the passphrase to Codex.

### 5 Refresh the endpoint before any future connection

Only when paid execution is separately approved, start the Pod and copy the current **SSH over exposed TCP** command directly from the RunPod Connect panel. Do not reuse a host or port from PowerShell history.

Check whether the exact current endpoint already has a verified local host-key entry:

```powershell
ssh-keygen -F "[$RunpodHost]:$RunpodPort"
```

If no entry exists, perform the documented manual first-connection fingerprint comparison with `StrictHostKeyChecking=ask`. If the entry exists and matches the trusted RunPod fingerprint, later Codex commands must use `StrictHostKeyChecking=yes`.

### 6 Use fail-closed agent authentication

After local agent visibility, endpoint freshness, host-key verification, and separate network approval are all confirmed, Codex should use this command shape:

```powershell
ssh `
  -o BatchMode=yes `
  -o IdentitiesOnly=yes `
  -o PreferredAuthentications=publickey `
  -o PasswordAuthentication=no `
  -o KbdInteractiveAuthentication=no `
  -o StrictHostKeyChecking=yes `
  -o ConnectTimeout=15 `
  -o ConnectionAttempts=1 `
  -i "$env:USERPROFILE\.ssh\runpod_fashn" `
  -p $RunpodPort `
  "${RunpodUser}@${RunpodHost}" `
  'printf "SSH_AUTHENTICATED\n"; id -un; hostname'
```

`BatchMode=yes` is desirable only after the agent is confirmed: it makes the attempt fail instead of prompting Codex for a secret. Password and keyboard-interactive fallbacks are disabled so the connection can succeed only with the authorized public key.

### 7 Remove the unlocked identity after work

In the normal user PowerShell window, run:

```powershell
ssh-add -d "$env:USERPROFILE\.ssh\runpod_fashn.pub"
ssh-add -l
```

Stop the agent service if it is no longer needed:

```powershell
Stop-Service -Name ssh-agent
```

Do not use `ssh-add -D` unless intentionally removing every identity from the agent.

## Next approval boundary

The next safe milestone is local only: the user enables the agent, adds the key interactively, and authorizes Codex to run `ssh-add -l`. A RunPod connection must wait for a fresh Connect-panel endpoint and separate explicit network approval.
