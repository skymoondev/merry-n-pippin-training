# CLAUDE.md

Training pipelines and MLOps for the SO-101 vial pick-and-place policies (ACT, SmolVLA, π0.5, GR00T). Runs are
tracked in MLflow and checkpoints go to S3. Sim, data recording and policy eval live in the sibling repo
`Sim-to-Real-SO-101-Workshop`. The docs site (GitHub Pages) is built from `docs/`.

## Task router: read these first

| When you work on | Code | Read |
|---|---|---|
| Docs site | `docs/`, `mkdocs.yml`, `.github/workflows/docs.yml` | `docs/index.md` |
| Training code (`hor_mlops`) | not written yet | the Notion task for it |

## Running things

- No AWS training infrastructure exists right now. The hand-made SageMaker setup (MLflow App, domain,
  bucket, ECR repo, roles) was deleted on 2026-12-16 so it can be rebuilt with infrastructure-as-code.
  Notion pages that mention the MLflow App `merry-n-pippin` or the ECR repo `lerobot-vla` describe that
  deleted setup.
- When rebuilding: give the ECR repo a lifecycle rule (keep the newest tagged images, expire untagged)
  and the checkpoint bucket a lifecycle rule (move old checkpoints to a cheaper class, abort incomplete
  multipart uploads).
- Docs: `mkdocs serve` locally. CI runs `mkdocs build --strict` and deploys on push to `main` when `docs/`
  changes. A broken link fails the deploy.

## Rules

- **No always-on AWS resources.** Training is SageMaker jobs, which bill only while they run; tracking is
  the managed MLflow App. Don't add hosts, NAT, RDS, Batch, a self-hosted MLflow or a training EC2
  instance. There is no sim-eval instance now; the Isaac Automator box was terminated on 2026-12-16 and
  its root disk kept as an EBS snapshot. A stopped instance still bills for its EBS disk, so keep disks
  small.
- **All AWS resources go through infrastructure-as-code.** No hand-made resources in the console or CLI.
- **Docs site = how to run what exists.** `docs/` only covers features that are built. Plans, architecture,
  backlogs and acceptance criteria go in the project's Notion Tasks database. Don't write
  `architecture.md` or `plan.md` here.
- **This repo is public.** No account ids, instance ids, IPs, security group ids, key paths, secrets or
  private links in tracked files, and that includes MLflow App ARNs. Put them in a gitignored `.env`.
  Check `git diff --cached` for them before every commit.
- **Every training run is tracked.** Log it to MLflow with its config, dataset id and code version. Store
  the checkpoint in S3 under the run. A run that should be compared later also gets a row in the Notion
  Experiments database.
- **Present every training run and experiment result as a claude.ai artifact page**, never as a long chat
  answer or a local image path. The chat reply is a short summary and the link. The page has:
  - the finding as its title, and the key figures (losses, steps/s, time, billed seconds);
  - the MLflow curves (training and validation loss, KL, gradient norm);
  - any eval results, with a frame strip per episode;
  - the run details (job, recipe, dataset revision, image tag, code version, MLflow run id);
  - what's next.

  No account ids, ARNs or bucket names on the page. Also file it as a page in the Notion Diary, dated the day
  of the run, with Type Result and the code versions in Commits. Put a text summary of the key figures first,
  then the page's HTML uploaded and embedded, then the run details.
- **Scripts are idempotent.** Any setup or launch script must be safe to re-run.
- **Scratch work goes in `.local/`**, which is gitignored.

## Skills for this project

- `/grill-task SIM2R-NN`: stress-test a Notion task's plan (training config, infra change) before spending GPU time.
- `/improve-setup`: end-of-session retro that turns corrections into memory, this file or docs.
- Evals of trained policies run in Sim-to-Real and are checked there with `/eval-check`.
