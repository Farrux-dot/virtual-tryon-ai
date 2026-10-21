# Runpod SSH and FASHN transfer readiness

**Prepared:** 19 October 2026  
**Status:** Offline preparation complete. No Pod was started, no SSH or network probe was attempted, no key content was read, and no paid activity occurred.

## Decision

The local machine is ready for a later SSH attempt. Windows OpenSSH, SCP, and SFTP are installed, and the named private/public key files exist. Actual Runpod access remains unverified until a running Pod supplies a real endpoint and one authenticated connection succeeds.

Use **Full SSH via public IP**, shown in the Runpod Connect tab as **SSH over exposed TCP**, for the project transfer. Runpod's basic proxied SSH endpoint at `ssh.runpod.io` supports a shell but does **not** support SCP or SFTP. If the Connect tab does not provide the full-SSH endpoint, stop and do not use the SCP commands below. This distinction is documented in [Runpod's SSH guide](https://docs.runpod.io/pods/configuration/use-ssh).

## Verified local prerequisites

| Check | Offline result |
|---|---|
| Windows SSH client | OpenSSH for Windows 9.5p1 available |
| SCP and SFTP | Both available |
| Private key | `%USERPROFILE%\.ssh\runpod_fashn` exists and is non-empty |
| Private-key permissions | Owned by the current Windows user; no broad read ACL detected |
| Public key | `%USERPROFILE%\.ssh\runpod_fashn.pub` exists and is non-empty |
| Key contents | Not read or displayed |
| Required scripts | `preflight.sh`, `bootstrap.sh`, and `run_evaluation.py` present |
| Shell syntax | `preflight.sh` and `bootstrap.sh` pass `bash -n` |
| FASHN preparation tests | 6 of 6 passed |
| Line endings | Required scripts use LF, suitable for Ubuntu |
| Transfer privacy audit | No photographs, weights, credentials, secret patterns, or reparse points in the prepared archive |

The transfer package was generated from committed Git content only. It contains exactly eight files under `runpod/fashn_vton`, is 9,521 bytes, and had SHA-256 `44284b2315eb122a24d193c3258a20ac328ed2e65f16dc7c4a8f4990b26afc1e` during this validation. Regenerate it immediately before transfer so its checksum matches the current commit. Ignored local `__pycache__` files are not included.

## Information to copy from Runpod after deployment

Do not guess these values. In the Pod's **Connect** tab, copy the values shown under **SSH over exposed TCP**:

- Public IP address or hostname
- Mapped SSH port
- SSH username, normally `root` but use the displayed value

In Windows PowerShell, fill in only the quoted placeholders:

```powershell
$RunpodHost = "<COPY_PUBLIC_IP_OR_HOST_FROM_RUNPOD>"
$RunpodPort = "<COPY_MAPPED_SSH_PORT_FROM_RUNPOD>"
$RunpodUser = "<COPY_SSH_USERNAME_FROM_RUNPOD>"
$RunpodKey = "$env:USERPROFILE\.ssh\runpod_fashn"
$Target = "${RunpodUser}@${RunpodHost}"
```

## Secure first connection

1. After the Pod is running, open its authenticated **Runpod web terminal** first.
2. Display the public host-key fingerprints of the Pod's SSH daemon. This reads public host keys, not the local private key:

```bash
for key in /etc/ssh/ssh_host_*_key.pub; do
  [ -f "$key" ] && ssh-keygen -lf "$key"
done
```

3. From Windows PowerShell, make the first connection with strict checking left enabled:

```powershell
ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=ask -o ConnectTimeout=15 -o ConnectionAttempts=1 -i $RunpodKey -p $RunpodPort $Target
```

4. Compare the algorithm and `SHA256:` fingerprint in the Windows SSH prompt with the value from the trusted Runpod web terminal. Type `yes` only if they match. If they do not match, type `no` and stop.
5. A successful acceptance writes the verified host key to the normal Windows `known_hosts` file. For every later command, use `StrictHostKeyChecking=yes`. Never use `StrictHostKeyChecking=no` or `UserKnownHostsFile=/dev/null`.

If the web terminal returns no host-key fingerprint, or the Connect tab shows only a basic `ssh.runpod.io` command, stop before transfer and review the Pod's full-SSH configuration.

## Create the privacy-scoped transfer package

Run this in Windows PowerShell from the local repository. It refuses to package changed FASHN transfer files and uses `git archive`, so ignored files, private photographs, model weights, caches, credentials, and other repository content are excluded.

```powershell
Set-Location "D:\Projects\virtual-tryon-ai"

$ScopeStatus = @(git status --porcelain -- runpod/fashn_vton)
if ($ScopeStatus.Count -ne 0) {
    throw "Stop: runpod/fashn_vton has uncommitted or untracked changes. Review them first."
}

$Archive = Join-Path $env:TEMP "fashn-eval-scripts.tar.gz"
$HashFile = "$Archive.sha256"

git archive --format=tar.gz --output=$Archive HEAD runpod/fashn_vton
$Hash = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
"$Hash  fashn-eval-scripts.tar.gz" | Set-Content -LiteralPath $HashFile -Encoding ascii

Get-Item -LiteralPath $Archive, $HashFile
Get-FileHash -LiteralPath $Archive -Algorithm SHA256
```

## Transfer and verify the project files

These commands require the full-SSH public-IP endpoint and a successful first connection.

Create the persistent destination:

```powershell
ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -i $RunpodKey -p $RunpodPort $Target 'umask 077; mkdir -p /workspace/virtual-tryon-ai/.transfer'
```

Upload the archive and checksum:

```powershell
scp -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -P $RunpodPort -i $RunpodKey $Archive $HashFile "${Target}:/workspace/virtual-tryon-ai/.transfer/"
```

Connect again:

```powershell
ssh -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -i $RunpodKey -p $RunpodPort $Target
```

Then run these commands on the Pod:

```bash
set -euo pipefail
cd /workspace/virtual-tryon-ai/.transfer
sha256sum -c fashn-eval-scripts.tar.gz.sha256
tar -xzf fashn-eval-scripts.tar.gz -C /workspace/virtual-tryon-ai

cd /workspace/virtual-tryon-ai
bash -n runpod/fashn_vton/preflight.sh
bash -n runpod/fashn_vton/bootstrap.sh
python3 -c 'import ast, pathlib; ast.parse(pathlib.Path("runpod/fashn_vton/run_evaluation.py").read_text(encoding="utf-8")); print("Python syntax OK")'
find runpod/fashn_vton -maxdepth 1 -type f -printf '%f\n' | sort
```

The checksum command must print `OK`. If it fails, stop and transfer a freshly generated archive. Do not extract or run a failed package.

## Exact post deployment execution order

All commands below run on the Pod. They are prepared only; this task did not execute them.

### A Check GPU and persistent storage

```bash
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="/workspace/fashn-vton-eval/logs/manual"
mkdir -p "$LOG_DIR"

{
  date -u
  cat /etc/os-release
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader
  findmnt -T /workspace
  df -h /workspace
  free -h
} 2>&1 | tee "$LOG_DIR/${STAMP}-host-check.log"
```

Expected: Ubuntu 22.04, one RTX 4090 with about 24 GB VRAM, `/workspace` on the intended network volume, and at least 25 GiB free. If any check differs, stop before installation.

### B Run preflight

```bash
cd /workspace/virtual-tryon-ai
set -o pipefail
bash runpod/fashn_vton/preflight.sh 2>&1 \
  | tee "/workspace/fashn-vton-eval/logs/manual/${STAMP}-preflight.log"
PRE_RC=${PIPESTATUS[0]}
echo "preflight exit code: $PRE_RC"
[ "$PRE_RC" -eq 0 ] || { echo "STOP: preflight failed"; false; }
```

Do not continue unless the exit code is `0`.

### C Run bootstrap only after preflight succeeds

```bash
cd /workspace/virtual-tryon-ai
bash runpod/fashn_vton/bootstrap.sh
```

Bootstrap installs the pinned isolated environment and public checkpoints below `/workspace/fashn-vton-eval`. It writes its own timestamped log and status events. On an error, stop and preserve the log; do not reinstall blindly.

### D Run the official FASHN example

```bash
source /workspace/fashn-vton-eval/activate.sh

python /workspace/virtual-tryon-ai/runpod/fashn_vton/run_evaluation.py \
  --weights-dir /workspace/fashn-vton-eval/weights \
  --source-dir /workspace/fashn-vton-eval/source-7c0f10af \
  --person-image /workspace/fashn-vton-eval/source-7c0f10af/examples/data/model.webp \
  --garment-image /workspace/fashn-vton-eval/source-7c0f10af/examples/data/garment.webp \
  --category tops \
  --garment-photo-type model \
  --output-root /workspace/fashn-vton-eval/runs \
  --run-label official-smoke
```

Success requires a real `result.png`, completed metrics, and a reviewable ZIP. Model loading alone is not success.

### E Preserve and download logs and results

On the Pod:

```bash
RUN_DIR="$(ls -dt /workspace/fashn-vton-eval/runs/official-smoke-* | head -n 1)"
test -f "$RUN_DIR/result.png"
test -f "${RUN_DIR}.zip"
sha256sum "${RUN_DIR}.zip" | tee "${RUN_DIR}.zip.sha256"
ls -lh "$RUN_DIR/result.png" "${RUN_DIR}.zip" "${RUN_DIR}.zip.sha256"
sync
```

The evaluation runner prints the exact ZIP path. In Windows PowerShell, replace the placeholder with that exact path:

```powershell
$RemoteZip = "<EXACT_ZIP_PATH_PRINTED_BY_RUN_EVALUATION>"
scp -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -P $RunpodPort -i $RunpodKey "${Target}:$RemoteZip" "$env:USERPROFILE\Downloads\"
scp -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -P $RunpodPort -i $RunpodKey "${Target}:$RemoteZip.sha256" "$env:USERPROFILE\Downloads\"
```

Do not transfer private person or garment photographs during the official smoke test. A separately approved private-input transfer can follow only after the official result succeeds and is reviewed.

### F Stop GPU billing safely

1. On the Pod, wait for the current command to finish or stop it deliberately, then run `sync`.
2. Confirm that the required logs, run directory, ZIP, and checksum are under `/workspace`.
3. Type `exit` to close SSH. Closing SSH alone does **not** stop billing.
4. In the Runpod console, expand the Pod, click the square **Stop** button, confirm, and wait until the status is **Stopped**.
5. Do not click **Terminate** unless deletion is intentional and artifacts have been verified. Runpod documents that stopping releases GPU compute while `/workspace` persists; network-volume storage charges continue. See [Manage Pods](https://docs.runpod.io/pods/manage-pods) and [Network volumes](https://docs.runpod.io/storage/network-volumes).

## Offline and online boundary

### Completed offline

- SSH, SCP, and SFTP executable checks
- Named key-file existence, non-empty metadata, ownership, and private-key ACL check
- Required-script existence, LF line endings, shell syntax, Python/static tests, and immutable revision checks
- Privacy-scoped Git archive generation, content listing, SHA-256, path-safety check, and secret-pattern scan
- Command and path review for `/workspace/virtual-tryon-ai` and `/workspace/fashn-vton-eval`

### Requires a running Pod and separate approval

- Confirming that **SSH over exposed TCP** is available
- Reading the Pod's public host-key fingerprint in the trusted web terminal
- Real SSH authentication and creation of the local `known_hosts` entry
- SCP transfer, remote checksum verification, and extraction
- GPU, mount, free-space, and Python checks
- Bootstrap installation and public checkpoint downloads
- Official FASHN inference and output review
- Stopping the paid Pod after the milestone

## Codex access limitation

Codex can run the local Windows SSH client, but outbound network activity is restricted by its execution sandbox and requires explicit approval for the specific connection command. It also cannot start or stop a Pod without separate authorization and an available Runpod control integration. Therefore, this report does not claim that SSH authentication, SCP, or inference works.

## Remaining blockers and approvals

1. RTX 4090 capacity and a running Pod are not currently available through this preparation task.
2. The real public IP or hostname, mapped port, and username are unknown until deployment.
3. Full SSH over exposed TCP must be available; basic proxied SSH is insufficient for SCP/SFTP.
4. The host-key fingerprint must be verified before accepting the first connection.
5. Paid Pod startup, real SSH/SCP, bootstrap installation/download, official inference, and final Pod stop each require the user's explicit execution approval.

**Prepared conclusion:** local prerequisites and the privacy-scoped transfer procedure are ready. Stop here until a Pod is available and paid GPU execution is separately approved.
