# Running the EEG fit on Oracle Cloud Always Free

This recipe provisions a short-lived ARM VM, streams the public EEG datasets,
fits the simulator, and retrieves a small archive. It is designed for an
independent researcher: no institutional account, GPU, or paid service is
required.

The laptop that produced the repository has very little free disk. The VM
holds one recording at a time and keeps only the feature CSV and the fit
artifacts.

## What gets created

| Resource | Always Free allowance | This recipe |
|---|---|---|
| Compute | 2 OCPU / 12 GB Ampere A1 | one `VM.Standard.A1.Flex`, 2 OCPU / 12 GB |
| Block storage | 200 GB total | 200 GB boot volume |
| Egress | 10 TB / month | a few GB |
| Duration | ongoing | minutes to a few hours; destroy afterwards |

The feature CSV is under 1 MB. Fit artifacts are a few MB. Raw PsiConnect
recordings are about 90 MB each and are deleted after each subject, so the
peak disk footprint is one recording plus the Python environment.

## 1. Push the code to a private repository

The VM needs to clone the code. Create an empty private repository (GitHub,
Codeberg, or any Git host) from the laptop:

```bash
git remote add origin git@github.com:<you>/<private-repo>.git
git push -u origin master
```

If the host requires a token, use a fine-grained token with read-only access
to that repository. For a long-lived deployment, prefer a read-only deploy
key over pasting a token into the VM shell.

## 2. Create the VM

1. Sign in to the Oracle Cloud console and choose a home region.
2. **Compute → Instances → Create instance**.
3. Name it, for example `psychedelic-fit`.
4. **Image and shape**: Ubuntu 24.04 (aarch64), shape
   **VM.Standard.A1.Flex**, **2 OCPUs**, **12 GB memory**.
5. **Boot volume**: 200 GB. Keep the default encryption.
6. **SSH keys**: upload the public key you will use from the laptop.
7. Leave the default VCN and security list. The default list allows SSH on
   port 22; no other ingress is needed because all dataset access is outbound
   HTTPS.
8. Under **Show advanced options → Management**, paste the contents of
   [`cloud-init.yaml`](cloud-init.yaml) as the cloud-init script.
9. Create the instance and wait for the public IP.

### If A1 capacity is unavailable

`Out of host capacity` is common for Always Free A1 shapes. Options:

- retry at a different time of day;
- try another availability domain in the same region;
- create the instance with 1 OCPU / 6 GB and resize after it boots, if the
  console allows it;
- do not upgrade to Pay As You Go just to obtain capacity unless you accept
  possible charges.

## 3. Install and run

Copy the two scripts to the VM (the repository itself is cloned by
`setup.sh`):

```bash
scp cloud/oracle/setup.sh cloud/oracle/run.sh ubuntu@<public-ip>:~/
ssh ubuntu@<public-ip>
```

Then:

```bash
bash setup.sh https://github.com/<you>/<private-repo>.git
tmux new -s fit
bash run.sh
```

Detach from tmux with `Ctrl-b d`; reattach with `tmux attach -t fit`. The run
is resumable: if the SSH session or VM stops, rerun `run.sh` and existing
`(dataset, drug, subject, condition)` rows are skipped. Raw downloads are also
resumed or skipped when a complete file is already present.

To test on a few participants first:

```bash
LIMIT=3 DATASET=psilocybin bash run.sh
```

Then run the full extraction:

```bash
DATASET=all bash run.sh
```

If MNE is already installed and the tests were run during setup, a full run
looks like:

```text
== Feature extraction (all) ==
  ... 130 recordings ...
== Fit ==
Fitted EEG model
...
Wrote outputs/fit/fit.json
Wrote outputs/fit/fit.png
== Artifacts ==
artifacts/psychedelic-fit.tar.gz
```

## 4. Retrieve the results

From the laptop:

```bash
scp ubuntu@<public-ip>:~/psychedelic-sim/artifacts/psychedelic-fit.tar.gz .
scp ubuntu@<public-ip>:~/psychedelic-sim/artifacts/SHA256SUMS .
sha256sum -c SHA256SUMS
tar -xzf psychedelic-fit.tar.gz
```

The archive contains `features/features.csv`, `outputs/fit/fit.json`, and
`outputs/fit/fit.png`. Commit the feature CSV and fit artifacts to the
repository if you want the fitted result to be reproducible without the VM.

## 5. Destroy the VM

**Compute → Instances → your instance → Terminate**. Keep the boot volume
only if you plan to restart the same machine; otherwise delete it so the
200 GB allowance is released. The fit is deterministic, so the artifacts can
be regenerated from the code and the public datasets.

## Notes and troubleshooting

- **Dataverse 403**: the downloader sends a User-Agent; plain `wget` or
  `curl` without one may be rejected.
- **NEMAR 404 on a file**: the NEMAR file layout is discovered through the
  directory JSON API at download time, so a missing participant or task is
  reported and skipped rather than aborting the run.
- **Partial results**: the output CSV is appended and flushed after every
  recording. Delete it to recompute from scratch.
- **Idle reclamation**: Oracle may reclaim idle Always Free A1 instances after
  seven days below the CPU/network/memory thresholds. This job is short; do
  not leave the VM running as a service.
- **MNE install size**: the virtual environment is roughly 1 GB. The 200 GB
  boot volume is ample, but do not keep raw recordings around with
  `--keep-raw` unless you need them.
- **Licences and citation**: the datasets keep their own licences (PsiConnect
  CC0, DMT CC-BY-4.0, ayahuasca Dataverse terms). Cite the original papers
  listed in `src/psychedelic_sim/data/EEG_SOURCES.json` and in
  [`docs/fit_method.md`](../../docs/fit_method.md).
