#!/usr/bin/env bash
# Training queue on our GPU without tmux: starts the jobs of a queue file one after another, at most <max> of our
# runs at a time, in the background (its own session, so closing the terminal does not stop it).
#
#   source scripts/server/env.sh <gpu>          (DGR_ALLOW_BUSY_GPU=1 in front if our runs already use the GPU)
#   read -rs WANDB_API_KEY && export WANDB_API_KEY     (only if the jobs log to W&B; kept in memory, not on disk)
#   bash scripts/server/queue.sh start <queue file> [max runs at once, default 2]
#   bash scripts/server/queue.sh status
#   bash scripts/server/queue.sh stop           (stops the queue only; running jobs go on: train.sh stop <name>)
#
# Queue file (read again every cycle, so jobs can be appended while it runs): one job per line,
# "<name> <task> [isaaclab train arguments ...]"; '#' starts a comment. A job whose outputs/server_runs/<name>.pid
# exists was started before and is skipped (no automatic restart after a crash).
# Dependencies (queue-only words, removed before train.sh): "--after <run>" holds the job until that run was started
# and has ended (jobs below it may start meanwhile); "@last:<run>" is replaced by that run's last checkpoint
# (logs/rsl_rl/*/<date>_<run>/model_<largest>.pt), e.g. a student: "--after v2_teacher_f --checkpoint @last:v2_teacher_f".
# Before each start the queue checks that every compute process on the GPU belongs to one of our runs (the process
# groups recorded in outputs/server_runs/*.pid); while anyone else uses the GPU it starts nothing and waits.
# Log: outputs/server_runs/_queue.log.
set -uo pipefail

: "${DGR_GPU:?run 'source scripts/server/env.sh <gpu>' first}"
: "${DGR_REPO:?run 'source scripts/server/env.sh <gpu>' first}"
cd "$DGR_REPO" || exit 1
OUT=outputs/server_runs
QPID="$OUT/_queue.pid"
QLOG="$OUT/_queue.log"
mkdir -p "$OUT"

stamp() { date '+%F %T'; }

our_groups() {  # process groups of our runs that still run (train.sh's check: the group leader is that run)
  local f n pg
  for f in "$OUT"/*.pid; do
    [[ -e "$f" ]] || continue
    n="$(basename "$f" .pid)"
    [[ "$n" == _queue ]] && continue
    pg="$(cat "$f")"
    if [[ -r "/proc/$pg/cmdline" ]] && tr '\0' ' ' < "/proc/$pg/cmdline" | grep -q -- "--name $n "; then
      echo "$pg"
    fi
  done
  return 0
}

gpu_ours() {  # true if every compute process on our GPU is in one of our groups (or there is none)
  local groups pid pg
  groups=" $(our_groups | tr '\n' ' ') "
  for pid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$DGR_GPU" | tr -d ' '); do
    pg="$(ps -o pgid= -p "$pid" 2> /dev/null | tr -d ' ')"
    [[ -n "$pg" && "$groups" == *" $pg "* ]] || return 1
  done
  return 0
}

jobs_of() { sed 's/#.*//' "$1" | awk 'NF'; }

run_active() {  # true while run $1 runs (its recorded process group leader is that run)
  local f="$OUT/$1.pid" pg
  [[ -f "$f" ]] || return 1
  pg="$(cat "$f")"
  [[ -r "/proc/$pg/cmdline" ]] && tr '\0' ' ' < "/proc/$pg/cmdline" | grep -q -- "--name $1 "
}

last_ckpt() {  # newest run folder of run $1, its model with the largest iteration
  local run_dir last
  run_dir="$(ls -d logs/rsl_rl/*/*_"$1" 2> /dev/null | sort | tail -1)"
  [[ -n "$run_dir" ]] || return 1
  last="$(ls "$run_dir"/model_*.pt 2> /dev/null | sed 's/.*model_\([0-9]*\)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2-)"
  [[ -n "$last" ]] && echo "$last"
}

resolve_args() {  # $1: the job's arguments -> the train.sh arguments, or status 1 while a dependency is pending
  local out=() a prev="" ck
  for a in $1; do
    if [[ "$prev" == --after ]]; then
      prev=""
      [[ -f "$OUT/$a.pid" ]] && ! run_active "$a" || return 1
      continue
    fi
    [[ "$a" == --after ]] && { prev=--after; continue; }
    if [[ "$a" == @last:* ]]; then
      ck="$(last_ckpt "${a#@last:}")" || return 1
      a="$ck"
    fi
    out+=("$a")
  done
  echo "${out[*]}"
}

loop() {
  local qfile="$1" max="$2" name task args n all
  echo "$(stamp) queue on GPU $DGR_GPU: $qfile, at most $max at once"
  while true; do
    while read -r name task args; do
      [[ -f "$OUT/$name.pid" ]] && continue
      args="$(resolve_args "$args")" || continue # a dependency has not ended yet
      n="$(our_groups | wc -l)"
      ((n < max)) || break
      if ! gpu_ours; then
        echo "$(stamp) GPU $DGR_GPU has processes that are not ours; waiting"
        break
      fi
      echo "$(stamp) start $name $task $args"
      # shellcheck disable=SC2086  # the train arguments are meant to split into words
      bash scripts/server/train.sh start "$name" "$task" $args || echo "$(stamp) $name did not start"
      sleep "${DGR_QUEUE_GAP:-60}" # let it start up before counting again
    done < <(jobs_of "$qfile")
    all=1
    while read -r name _; do
      [[ -f "$OUT/$name.pid" ]] || all=0
    done < <(jobs_of "$qfile")
    if ((all)) && [[ -z "$(our_groups)" ]]; then
      echo "$(stamp) every job started and none runs: queue done"
      exit 0
    fi
    sleep "${DGR_QUEUE_SLEEP:-300}"
  done
}

queue_running() {
  [[ -f "$QPID" ]] && [[ -r "/proc/$(cat "$QPID")/cmdline" ]] \
    && tr '\0' ' ' < "/proc/$(cat "$QPID")/cmdline" | grep -q -- "queue.sh _loop"
}

case "${1:-}" in
  start)
    qfile="${2:?queue file needed}"
    max="${3:-2}"
    [[ -f "$qfile" ]] || { echo "no queue file $qfile" >&2; exit 2; }
    if queue_running; then echo "the queue already runs (process $(cat "$QPID"))" >&2; exit 1; fi
    setsid nohup bash "$0" _loop "$qfile" "$max" >> "$QLOG" 2>&1 < /dev/null &
    echo $! > "$QPID"
    sleep 1
    echo "queue started (process $(cat "$QPID")); log: $QLOG"
    ;;
  _loop) loop "$2" "$3" ;;
  status)
    if queue_running; then echo "queue: running (process $(cat "$QPID"))"; else echo "queue: not running"; fi
    [[ -f "$QLOG" ]] && tail -n 8 "$QLOG"
    echo "our runs now (process groups): $(our_groups | tr '\n' ' ')"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader -i "$DGR_GPU"
    ;;
  stop)
    if queue_running; then
      kill -TERM -- "-$(cat "$QPID")" # the loop's own group; the runs it started have their own sessions
      echo "stopped the queue; running jobs go on"
    else
      echo "queue: not running"
    fi
    ;;
  *)
    sed -n '5,9p' "$0" | sed 's/^# //' >&2
    exit 2
    ;;
esac
