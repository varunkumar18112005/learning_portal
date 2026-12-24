---
slug: linux
summary: Almost every GPU server, container and cloud VM runs Linux. Learn the shell, files and permissions, pipes and text tools, processes, environment variables, SSH and the commands you need to train models remotely, inspect logs and keep long jobs running.
difficulty: beginner
minutes: 45
prerequisites: []
visualizations: []
next: rest-apis
tags: [linux, shell, bash, command line, ssh, processes, permissions, pipes, gpu servers]
practice:
  - q: "Count how many times each HTTP status code appears in access.log, where the status is the 9th space-separated field, most common first."
    solution: "awk '{print $9}' access.log | sort | uniq -c | sort -rn"
  - q: "Start a long training script on a remote server so it keeps running after you disconnect, and log its output to a file."
    solution: "Either: nohup python train.py > train.log 2>&1 &  (then tail -f train.log), or run it inside tmux: tmux new -s train, run python train.py, detach with Ctrl-b d, reattach later with tmux attach -t train."
  - q: "Your training job is slow. Which commands help you check GPU usage, CPU/memory usage and disk space?"
    solution: "nvidia-smi (or watch -n 1 nvidia-smi) for GPU utilisation and memory; htop/top for CPU, RAM and processes; free -h for memory; df -h for disk space and du -sh * for folder sizes; iostat for disk I/O bottlenecks."
interview:
  - q: "What does chmod 750 mean, and how is it shown by ls -l?"
    a: "ls -l shows a type character (- for a file, d for a directory) followed by three permission triplets for the owner, the group and everyone else. 750 means: owner rwx (read, write, execute = 4+2+1 = 7), group r-x (read and execute = 5), others no permissions at all (0). chmod changes permissions (chmod 600 ~/.ssh/id_ed25519 makes a private key readable only by you), chown changes ownership."
  - q: "Explain stdin, stdout, stderr and pipes."
    a: "Every process has three standard streams: stdin (input, fd 0), stdout (normal output, fd 1) and stderr (errors, fd 2). A pipe (cmd1 | cmd2) connects cmd1's stdout to cmd2's stdin, letting small tools compose into pipelines. Redirections: > writes stdout to a file (overwrite), >> appends, 2> redirects stderr, 2>&1 merges stderr into stdout, < reads stdin from a file."
quiz:
  - kind: mcq
    prompt: "Which command shows the last lines of a log file and keeps updating as it grows?"
    options: ["cat -n log", "tail -f log", "head log", "less +F log only"]
    answer: 1
    explanation: "less +F also works; tail -f is the classic."
  - kind: mcq
    prompt: "grep -r 'learning_rate' src/ does what?"
    options: ["Deletes matching lines", "Searches recursively for the text in files under src/", "Renames files", "Counts files"]
    answer: 1
    explanation: "Add -n for line numbers, -i to ignore case."
  - kind: mcq
    prompt: "In python train.py > out.log 2>&1, the 2>&1 part:"
    options: ["Runs two copies", "Sends error output to the same place as normal output", "Runs in the background", "Sets priority"]
    answer: 1
    explanation: "So errors also land in out.log."
  - kind: mcq
    prompt: "The environment variable CUDA_VISIBLE_DEVICES=0,1 makes a program:"
    options: ["Use all GPUs", "See only GPUs 0 and 1", "Run on CPU", "Use 2 CPU cores"]
    answer: 1
    explanation: "A common way to assign GPUs to jobs."
---

## [overview] What is Linux and the shell?

**Linux** is the operating system of servers, cloud VMs, containers and most GPU machines. You work with it through a **shell** (usually `bash` or `zsh`): a text interface where you type commands.

```bash
pwd                          # where am I?
ls -lh data/                 # list files with sizes
cd ~/projects/llm-eval       # change directory
python train.py --epochs 3   # run a program
```

The **filesystem** is one tree starting at `/`: your home directory is `~` (`/home/you`), configuration lives in `/etc`, programs in `/usr/bin`, temporary files in `/tmp`, mounted disks often under `/mnt` or `/data`.

## [why] Why this matters for AI engineers

- **GPU training happens on remote Linux machines** you reach over SSH.
- **Docker images and Kubernetes pods** are Linux environments; debugging them requires shell skills.
- **Logs, datasets and outputs** are inspected with command-line tools faster than any GUI.
- **Long-running jobs** need `tmux`/`nohup`, process monitoring and resource checks (`nvidia-smi`, `htop`, `df`).
- **Automation**: shell scripts, cron jobs and CI pipelines are shell commands.

## [intuition] The intuition

The shell is a conversation with the computer in short sentences: verb (command), options (flags) and objects (files). Each command does one small job well, and pipes (`|`) let you chain them like an assembly line: "take this log → keep error lines → extract the error type → count each type → sort".

## [technical] How it works

### Files and directories

| Command | Does |
|---|---|
| `ls -la`, `tree` | list (including hidden files) |
| `cd`, `pwd` | move / show location |
| `mkdir -p a/b`, `touch f` | create directories / empty files |
| `cp -r src dst`, `mv a b`, `rm -r dir` | copy, move/rename, delete (no undo!) |
| `cat`, `less`, `head -n 20`, `tail -n 50`, `tail -f` | view files |
| `find . -name "*.parquet"` | find files |
| `du -sh *`, `df -h` | folder sizes, free disk space |
| `ln -s target link` | symbolic link |
| `tar -czf out.tgz dir/`, `unzip f.zip` | archives |

### Text processing and pipes

```bash
grep -rn "CUDA out of memory" logs/             # search
grep -c ERROR app.log                            # count matching lines
cut -d, -f2 data.csv | sort | uniq -c | sort -rn | head   # value counts of column 2
awk -F, '$3 > 0.9 {print $1}' results.csv        # filter rows by a column
sed -i 's/lr=0.01/lr=0.001/' config.txt          # find and replace
wc -l train.jsonl                                # count examples
jq '.messages[0].content' sample.json            # query JSON
```

Redirection: `>` overwrite, `>>` append, `2>` stderr, `2>&1` merge, `<` input, `|` pipe.

### Permissions

`ls -l` shows `-rwxr-xr--`: owner/group/others × read/write/execute. `chmod +x run.sh`, `chmod 600 key`, `chown user:group file`. `sudo` runs a command as administrator — use sparingly.

### Processes

| Command | Does |
|---|---|
| `ps aux \| grep python` | list processes |
| `top` / `htop` | live CPU/memory view |
| `kill PID`, `kill -9 PID` | stop a process (graceful / forced) |
| `cmd &`, `jobs`, `fg` | background jobs |
| `nohup cmd > log 2>&1 &` | survive logout |
| `tmux new -s name` / `tmux attach -t name` | persistent terminal sessions |
| `nvidia-smi`, `watch -n 1 nvidia-smi` | GPU utilisation and memory |
| `free -h`, `uptime`, `nproc` | memory, load, CPU count |

### Environment variables

```bash
export HF_HOME=/data/hf_cache
export CUDA_VISIBLE_DEVICES=0
echo $PATH
OPENAI_API_KEY=... python app.py      # set for one command
```

Store project settings in `.env` files (never commit them); `~/.bashrc` configures your shell at startup.

### Remote work

```bash
ssh user@gpu-server                    # log in (use key-based auth)
ssh -L 8888:localhost:8888 user@host   # tunnel a remote Jupyter/TensorBoard port
scp model.pt user@host:/data/models/   # copy files
rsync -avz --progress data/ user@host:/data/   # efficient sync
```

Generate keys with `ssh-keygen -t ed25519`; keep private keys `chmod 600`.

### Package management and scripts

`apt install` (Ubuntu/Debian) installs system packages. Shell scripts start with `#!/usr/bin/env bash` and `set -euo pipefail` (stop on errors, undefined variables and failed pipes).

## [simple] A simple program to start with

In a terminal, you type a command and press Enter. Here are five commands, each with the same action in Python.

```python
import os

print("pwd   -> shows the folder you are in")
os.makedirs("photos", exist_ok=True)
print("mkdir ->", "made the folder photos")
with open("photos/list.txt", "w") as file:
    file.write("beach.jpg")
print("ls    ->", os.listdir("photos"))
print("cat   ->", open("photos/list.txt").read())
os.remove("photos/list.txt")
print("rm    ->", os.listdir("photos"))
```

```output
pwd   -> shows the folder you are in
mkdir -> made the folder photos
ls    -> ['list.txt']
cat   -> beach.jpg
rm    -> []
```

**What it does:** `pwd` shows where you are, `mkdir` makes a folder, `ls` lists the files, `cat` shows what is in a file and `rm` deletes it.

## [example] Worked example: debugging a failed training run on a server

```bash
ssh me@gpu-box
tmux attach -t train                    # reattach to the session — the job has exited
tail -n 50 runs/exp42/train.log         # last lines: "CUDA out of memory"
grep -n "batch_size" configs/exp42.yaml # batch_size: 64
nvidia-smi                              # another process is using 30 GB on GPU 0
ps aux | grep python                    # a forgotten notebook kernel holds the memory
kill 12345                              # free the GPU
CUDA_VISIBLE_DEVICES=0 nohup python train.py --config configs/exp42.yaml > runs/exp42/train.log 2>&1 &
tail -f runs/exp42/train.log            # watch it run
```

Six commands found and fixed the problem without leaving the terminal.

## [python] Practice in your terminal

These are shell commands, so type them in a Linux or macOS terminal. On Windows, use WSL or Git Bash.

### 1. Make folders and files

```bash
mkdir project
cd project
mkdir data
echo "hello" > notes.txt
ls
```

```output
data
notes.txt
```

`mkdir` makes a folder, `cd` goes into it, `echo ... >` writes text to a file, and `ls` lists what is there.

### 2. Read and add to a file

`>` replaces the file. `>>` adds to the end.

```bash
echo "second line" >> notes.txt
cat notes.txt
wc -l < notes.txt
```

```output
hello
second line
2
```

`cat` shows the file and `wc -l` counts its lines.

### 3. Copy, rename and delete

```bash
cp notes.txt data/copy.txt
mv notes.txt diary.txt
rm data/copy.txt
ls
ls data
```

```output
data
diary.txt
```

Deleted files do not go to a recycle bin, so check before you use `rm`.

### 4. Search inside files

First make a small log file, then search it:

```bash
printf 'INFO start\nERROR disk full\nINFO retry\nERROR timeout\n' > app.log
grep ERROR app.log
grep -c ERROR app.log
grep -n retry app.log
```

```output
ERROR disk full
ERROR timeout
2
3:INFO retry
```

`-c` counts the matches and `-n` shows line numbers.

### 5. Join commands with a pipe

`|` sends the result of one command to the next. This counts how often each level appears:

```bash
cut -d' ' -f1 app.log | sort | uniq -c
```

```output
      2 ERROR
      2 INFO
```

`cut` keeps the first word of each line, `sort` puts equal words together and `uniq -c` counts them.

### 6. Look at the start or end of a file

```bash
head -n 1 app.log
tail -n 2 app.log
```

```output
INFO start
INFO retry
ERROR timeout
```

`head -n 1` shows the first line and `tail -n 2` shows the last two.

### 7. Find files by name

```bash
find . -name "*.log"
```

```output
./app.log
```

The dot means "start here", and `*.log` means any name that ends in `.log`.

### 8. Write and run a small script

```bash
cat > greet.sh <<'END'
#!/usr/bin/env bash
for name in Asha Ben; do
  echo "Hello $name"
done
END
chmod +x greet.sh
./greet.sh
```

```output
Hello Asha
Hello Ben
```

`chmod +x` allows the file to be run as a program.

### 9. Processes and disk space

```bash
ps aux | grep python     # find running Python programs
kill 12345               # stop the program with this number
df -h                    # free disk space
du -sh data              # size of a folder
```

Take the number from the `ps` list and give it to `kill`. Be careful: the program stops at once.

## [mistakes] Common mistakes

- **`rm -rf` with a wrong path or variable** — there's no recycle bin. Double-check, and never run it on `/` or `~`.
- **Running long jobs in a plain SSH session**, which dies when the connection drops — use `tmux` or `nohup`.
- **Forgetting `2>&1`**, so errors don't reach your log file.
- **Using `sudo pip install`** and breaking the system Python.
- **Secrets in shell history or committed scripts** — use environment variables and `.env` files outside Git.
- **Filling the disk** with checkpoints and caches; monitor with `df -h` and `du -sh`.

## [summary] Key takeaways

- The shell composes small commands with pipes and redirection; learn files, text tools and processes.
- `grep`, `awk`, `cut`, `sort | uniq -c`, `tail -f`, `jq` answer most log and data questions.
- Use SSH keys, `tmux`/`nohup`, `nvidia-smi`, `htop` and `df` to run and monitor remote training.
- Configure programs with environment variables; handle permissions and destructive commands carefully.
