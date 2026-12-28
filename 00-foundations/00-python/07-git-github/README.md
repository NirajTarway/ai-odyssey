# Git and GitHub for learners

*M00 Python for Data Science · Part 0: Foundations · Lesson 7 of 8*

This lesson has no notebooks: Git runs in a **terminal**, not in Python. Read it with a terminal open beside it and type the commands as you go. Optional exercises, with solutions, are at the end.

## At a glance

| | |
|---|---|
| **You will learn to** | • explain what version control is and why every data project uses it<br>• create a repository and save snapshots with **`init`, `add`, `commit`**<br>• see what changed with **`status`, `diff` and `log`**, and undo a mistake<br>• put a project on **GitHub** with **`push`**<br>• **clone** this tutorial, keep it up to date, and save your exercise work on your own **branch** |
| **Before you start** | [M00-01 Setting up your environment](../01-setup/) (a terminal; Python isn't needed here). Optional: a free [GitHub](https://github.com/) account for Parts 4 and 6. |
| **Time** | about 60 minutes, plus 30 for the exercises |
| **Compute** | any computer with Git installed. Using only Colab? Read Parts 1-2, then jump to [Colab and GitHub](#7-colab-and-github). |
| **Data** | none |

## The picture

```mermaid
flowchart LR
    W["Working folder<br>your files"] -- "git add" --> S["Staging area<br>changes chosen for the next save"]
    S -- "git commit" --> L["Local repository<br>every saved version"]
    L -- "git push" --> G["GitHub<br>copy online"]
    G -- "git pull" --> W
```

*Git in one picture: choose changes, save them with a note, and copy them online. The rest of this lesson walks along these four arrows.*

## Why it matters

Without version control, projects end up as `analysis_final_v3_REALLY_final.ipynb`. **Git** keeps every saved version of every file in one folder, with who changed what, when and why. You can go back to any earlier state, try an idea without risking the working version, and combine work from several people. **GitHub** keeps a copy online: a backup, a portfolio and the place where most data science and AI code is shared, this tutorial included.

## Intuition

Think of a video game's **save points**. You play (edit files); when you reach a good state, you **save** (commit) with a short note of what you did. If things go wrong, you load an earlier save. Before saving, you choose which changes go into this save: that's the **staging area** (`git add`). A **branch** is a separate save slot: try a risky route there, and the main game is untouched. **GitHub** is a cloud copy of all your save points; `push` uploads new ones and `pull` downloads other people's.

## Definitions

| Term | Meaning | Command |
|---|---|---|
| repository (repo) | a project folder whose history Git tracks (in a hidden `.git` folder) | `git init` |
| commit | a saved snapshot of the staged files, with a message, an author and an ID (hash) | `git commit -m "..."` |
| staging area | the changes you've chosen for the next commit | `git add <file>` |
| working tree | the files as they are on your disk right now | `git status` |
| branch | an independent line of commits; `main` is the default | `git switch -c <name>` |
| remote | another copy of the repository, usually on GitHub; the usual name is `origin` | `git remote -v` |
| push / pull | upload your commits to a remote / download and merge new ones | `git push`, `git pull` |
| clone | download a whole repository, with its history | `git clone <url>` |
| fork | your own copy of someone else's repository on GitHub | the **Fork** button |

## 1. Install and introduce yourself

| System | Install | Check |
|---|---|---|
| **Windows** | the installer from [git-scm.com](https://git-scm.com/downloads); the default options are fine. It also installs *Git Bash*, a terminal. | `git --version` |
| **macOS** | type `git --version` in *Terminal*; if Git is missing, macOS offers to install it (the "command line developer tools"). Or `brew install git`. | `git --version` |
| **Linux** | `sudo apt install git` (Ubuntu/Debian) or your system's package manager | `git --version` |

Then tell Git who you are, **once per computer**. Every commit records this name and email:

```bash
git config --global user.name "Ada Learner"
git config --global user.email "ada@example.com"
git config --global init.defaultBranch main     # call the first branch "main"
git config --global pull.rebase false           # make "git pull" merge (the simplest behaviour)
git config --global --list                      # check
```

> **Privacy tip:** commits on GitHub are public, and so is the email in them. To keep your address private, use the `...@users.noreply.github.com` address shown in GitHub's *Settings → Emails*, and tick "Keep my email addresses private" there.

## 2. Your first repository

Make a folder for your course notes and turn it into a repository:

```bash
mkdir my-ds-notes
cd my-ds-notes
git init
git status
```

```text
Initialized empty Git repository in .../my-ds-notes/.git/
On branch main

No commits yet

nothing to commit (create/copy files and use "git add" to track)
```

Create a file `notes.md` in that folder with any editor (VS Code, Notepad, TextEdit), containing these three lines:

```text
# My data science notes

M00-01: set up Python and Colab.
```

Save it, then ask Git again:

```bash
git status
```

```text
Untracked files:
  (use "git add <file>..." to include in what will be committed)
	notes.md
```

**Untracked** means Git sees the file but isn't keeping its history yet. Saving a snapshot takes two steps: **stage** the file, then **commit**:

```bash
git add notes.md
git commit -m "Start my notes"
```

```text
[main (root-commit) 7308587] Start my notes
 1 file changed, 3 insertions(+)
 create mode 100644 notes.md
```

`7308587` is the start of the commit's ID (its **hash**); yours will be different. Now add a line to `notes.md` (say, `M00-02: lists, dicts and loops.`) and look at the change before committing it:

```bash
git status --short     # M = modified
git diff               # exactly what changed: + added lines, - removed lines
```

```text
 M notes.md

@@ -1,3 +1,4 @@
 # My data science notes

 M00-01: set up Python and Colab.
+M00-02: lists, dicts and loops.
```

Commit it, then look at the history:

```bash
git add notes.md
git commit -m "Add notes on Python basics"
git log --oneline
```

```text
7bb4e8a Add notes on Python basics
7308587 Start my notes
```

That's the whole everyday loop: **edit → `git status` → `git add` → `git commit` → repeat.** `git log` (without `--oneline`) also shows each commit's author and date.

**Good commit messages** say *what* and *why* in a few words, in the present tense: "Add bootstrap exercise", "Fix wrong column in tip chart". Not "stuff" or "update".

### Undoing things

| You want to... | Command |
|---|---|
| throw away edits that you haven't staged yet | `git restore notes.md` |
| unstage a file (keep the edits, take it out of the next commit) | `git restore --staged notes.md` |
| throw away edits that you've already staged with `git add` | `git restore --staged notes.md`, then `git restore notes.md` |
| see an old version of a file | `git show 7308587:notes.md` |
| undo a commit that was already pushed, safely | `git revert <hash>`: a new commit that reverses it |

`git restore notes.md` really discards your edits: there's no undo for changes that were never committed. Commit often.

## 3. What not to commit: `.gitignore`

Some files don't belong in a repository: virtual environments (big, and different on every computer), downloaded data, notebook checkpoints, and above all **secrets** (passwords, API keys). List them in a file called `.gitignore` in the repository's top folder, and Git ignores them:

```text
.venv/
data/
.ipynb_checkpoints/
__pycache__/
.env
```

After creating it, `git status` no longer lists those files. Commit the `.gitignore` itself. It only works for files that Git doesn't track yet. If you've already committed one, stop tracking it with `git rm --cached <file>` (for a folder: `git rm -r --cached <folder>`) and commit. The file stays on your disk, and the old versions stay in the history. This tutorial's own [`.gitignore`](../../../.gitignore) is a fuller example.

> **Never commit a password or API key**, not even for a minute. Deleting it in a later commit doesn't help: it stays in the history, and public repositories are scanned by bots within minutes. If it happens, cancel the key (create a new one) right away. Later modules keep keys in a `.env` file, which is ignored.

## 4. Put your repository on GitHub

1. On [github.com](https://github.com/), click **+ → New repository**. Name it `my-ds-notes`, choose Public or Private, and **don't** tick "Add a README" (your repository already has commits).
2. GitHub shows the address of the new, empty repository. Connect it and upload:

```bash
git remote add origin https://github.com/<your-username>/my-ds-notes.git
git push -u origin main
```

`origin` is the conventional name for "my copy on GitHub". `-u` remembers it, so next time a plain `git push` is enough. Reload the GitHub page: your files and commits are there.

**Signing in.** GitHub doesn't accept your account password for Git. The first `push` opens a browser window to sign in on Windows (Git Credential Manager comes with Git for Windows). On macOS and Linux the simplest way is GitHub's own command-line tool: install [`gh`](https://cli.github.com/) and run `gh auth login` once. Alternatively, create a *personal access token* in GitHub's *Settings → Developer settings* and paste it when Git asks for a password.

From now on: **commit locally, `git push` to back up.** On another computer, `git clone` your repository, and `git pull` before you start working to bring in what you pushed from elsewhere.

## 5. Clone this tutorial and keep it up to date

To get every lesson on your computer (M00-01 used this command; now you know what it does). If you already have the `ai-odyssey` folder from M00-01, skip the clone and just `cd` into it. Otherwise, first **leave your notes folder**: a repository inside another repository confuses Git.

```bash
cd ..                # out of my-ds-notes
git clone https://github.com/NirajTarway/ai-odyssey.git
cd ai-odyssey
```

New lessons and fixes appear over time. To download them:

```bash
git pull
```

That's all you need **as long as you don't change the tutorial's files**. Edit `exercises.ipynb` in place, and the next `git pull` may stop with a conflict when the same notebook was updated. Part 6 shows how to keep your work separate.

## 6. Save your exercise work on a branch

The cleanest set-up uses **your own fork** (so you can push your work to GitHub) and **a branch** (so your work and the tutorial's updates never collide):

**Once:**

1. On the [tutorial's GitHub page](https://github.com/NirajTarway/ai-odyssey), click **Fork**. You now have `github.com/<your-username>/ai-odyssey`.
2. Connect your computer to the fork. Which way depends on whether you already have the tutorial.

   **You have it already** (from Part 5 or M00-01). Go into its folder, give the original the name `upstream`, and make your fork the new `origin`:

```bash
cd ai-odyssey        # skip this if you're already in it
git remote rename origin upstream
git remote add origin https://github.com/<your-username>/ai-odyssey.git
git remote -v        # origin = your fork, upstream = the original
```

   **You don't have it yet.** Clone **your fork**, and add the original as a second remote called `upstream`:

```bash
git clone https://github.com/<your-username>/ai-odyssey.git
cd ai-odyssey
git remote add upstream https://github.com/NirajTarway/ai-odyssey.git
git remote -v        # origin = your fork, upstream = the original
```

3. Make a branch for your work and switch to it:

```bash
git switch -c my-work
```

```text
Switched to a new branch 'my-work'
```

**Each time you do exercises:** copy the notebook into a folder of your own, work on the copy, and commit it to your branch:

```bash
mkdir my-work
cp 00-foundations/00-python/05-pandas-essentials/exercises.ipynb my-work/m00-05-exercises.ipynb
# ... open my-work/m00-05-exercises.ipynb and do the exercises ...
git add my-work
git commit -m "My answers to M00-05"
git push -u origin my-work        # the first time; afterwards just "git push"
```

Working on **copies** means the tutorial's own files never change on your side, so updates can't conflict with your answers. (On Windows *Command Prompt*, use `copy` instead of `cp`; PowerShell and Git Bash accept `cp`.)

**When new lessons appear:** update `main` from the original, then bring the updates into your branch:

```bash
git switch main
git pull upstream main       # download the new lessons
git push origin main         # update your fork on GitHub too (optional)
git switch my-work
git merge main               # your branch now has the new lessons and your answers
```

```text
Merge made by the 'ort' strategy.
 ...
```

`git log --oneline --graph --all` draws the branches:

```text
*   c5abd89 Bring in the new lessons
|\
| * f9fd98d Lesson 6
* | 59c2577 My answers to lesson 5
|/
* 2ea5677 Lesson 5
```

Your answers (left) and the tutorial's new lesson (right) grew separately, then joined. `git merge` may open an editor for the merge message: save and close it to accept the default. (GitHub's **Sync fork** button on your fork's page does the `pull upstream` and `push origin` steps for `main` in the browser.)

## 7. Colab and GitHub

Colab can save a notebook straight to GitHub, no terminal needed: **File → Save a copy in GitHub**. The first time, Colab asks for permission to access your GitHub account. Choose your repository (for example your fork, and the `my-work` branch), a file path and a commit message. **File → Save a copy in Drive** is the other option: a private copy in your Google Drive.

**Notebooks and Git.** A notebook stores its outputs (tables, charts) inside the file, so a commit after re-running shows huge, unreadable differences. Two habits help: **clear the outputs before committing** exercise work (*Edit → Clear all outputs* in Colab, *Edit → Clear Outputs of All Cells* in JupyterLab, *Clear All Outputs* in VS Code's notebook toolbar), and commit only notebooks you actually changed.

## Common mistakes

| Message or problem | What happened, and the fix |
|---|---|
| `fatal: not a git repository` | the terminal is in the wrong folder; `cd` into the repository (the folder with `.git`) |
| `Author identity unknown ... Please tell me who you are` | run the two `git config --global user...` lines from Part 1 |
| `nothing added to commit but untracked files present` | you forgot `git add` |
| `! [rejected] ... Updates were rejected because the remote contains work that you do not have locally` | someone (maybe you, on another computer) pushed first: `git pull`, then `git push` |
| `You have divergent branches and need to specify how to reconcile them` | run `git config --global pull.rebase false` once, then `git pull` again |
| `warning: ... LF will be replaced by CRLF` (Windows) | harmless: Git converts line endings between Windows and other systems |
| `CONFLICT (content): Merge conflict in ...` | both sides changed the same lines. Open the file, keep the right version between the `<<<<<<<` / `=======` / `>>>>>>>` markers, delete the markers, then `git add` the file and `git commit`. For a notebook, it's simpler to keep one side whole: `git checkout --theirs <file>` (or `--ours`), then `git add` |
| the `.venv` folder or a data file appears in `git status` | add it to `.gitignore`; if it was already committed, also `git rm -r --cached <name>` |
| `warning: adding embedded git repository` | you cloned one repository inside another. Take it out again with `git rm --cached -f <folder>`, and move the folder somewhere else |
| `fatal: destination path 'ai-odyssey' already exists` | you've cloned the tutorial before: use the first way in Part 6 |
| a password or key was committed | treat it as public: cancel it and make a new one; deleting the line isn't enough |

## Summary

- Git saves **snapshots** (commits) of a folder; GitHub stores a copy online.
- Everyday loop: edit → `git status` → `git add` → `git commit -m "..."` → `git push`.
- `git diff` shows unsaved changes, `git log --oneline` the history, `git restore` discards edits.
- `.gitignore` keeps environments, data, outputs and secrets out of the repository.
- Clone the tutorial and `git pull` for updates; to keep your own work, **fork**, work on **copies** in a **branch**, and `git merge main` after updating from `upstream`.

## Optional exercises

Do them in a terminal; check with the solutions below each one.

**1. A repository from scratch.** Leave the other repositories first (`cd ..`). Create a folder `git-practice`, make it a repository, add a file `plan.md` with three lines, and commit it. Change the second line, look at the change with `git diff`, and commit again. How many commits does `git log --oneline` show?

<details>
<summary>Solution</summary>

```bash
mkdir git-practice
cd git-practice
git init
# create plan.md with three lines in your editor
git add plan.md
git commit -m "Add a three-line plan"
# edit the second line
git diff                 # one line with -, one with +
git add plan.md
git commit -m "Reword step 2"
git log --oneline        # 2 commits
```

Changing a line shows up in `git diff` as one removed line (`-`) and one added line (`+`).

</details>

**2. Undo.** In `git-practice`, delete all the text in `plan.md` and save. Get it back without retyping it.

<details>
<summary>Solution</summary>

```bash
git status               # modified: plan.md
git restore plan.md      # back to the last commit
```

This works because the text was committed. Uncommitted text can't be recovered this way.

</details>

**3. Ignore.** In `git-practice`, create a folder `data` with a file `big.csv`, and a file `.env` containing `API_KEY=123`. Make `git status` stop listing both.

<details>
<summary>Solution</summary>

Create `.gitignore` containing:

```text
data/
.env
```

Then `git status` lists only `.gitignore` itself; commit it with `git add .gitignore` and `git commit -m "Ignore data and secrets"`.

</details>

**4. A branch.** In `git-practice`, create a branch `idea`, add a file `idea.md` and commit it. Switch back to `main`: is `idea.md` still in the folder? Then merge the branch into `main`.

<details>
<summary>Solution</summary>

```bash
git switch -c idea
# create idea.md
git add idea.md
git commit -m "Try an idea"
git switch main          # idea.md disappears from the folder: it exists only on the branch
git merge idea           # now main has it too
```

Switching branches changes the files on disk to match that branch: Git keeps the other version safely in the repository.

</details>

**5. Your course work on GitHub** (needs a GitHub account). Fork this tutorial, clone your fork, add `upstream`, create the `my-work` branch, copy this module's [M00-05 exercises](../05-pandas-essentials/exercises.ipynb) into `my-work/`, commit and push. Check on GitHub that the branch is there (the branch menu above the file list).

<details>
<summary>Solution</summary>

Follow Part 6 step by step. On GitHub, your fork's page shows a branch menu (it says `main`); choose `my-work` to see your folder. If the push is rejected with a sign-in error, see "Signing in" in Part 4.

</details>

## Further reading

- [Pro Git](https://git-scm.com/book/en/v2), the free official book: chapters 1-3 cover everything here and more.
- [GitHub Skills: Introduction to GitHub](https://skills.github.com/), a hands-on course inside GitHub.
- [GitHub Docs: Fork a repository](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/fork-a-repo) and [Syncing a fork](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/syncing-a-fork).
- [Oh Shit, Git!?!](https://ohshitgit.com/): plain-English fixes for common mistakes (mild language).

## Navigation

← Previous: [M00-06 Plotting with Matplotlib, Seaborn and Plotly](../06-plotting/) · ↑ [M00 Python for Data Science](../) · Next: [M00-08 Self-check quiz](../08-self-check-quiz/) →
