import os
import re
import shutil
import torch

# The latest regular checkpoint of a run directory (ckpt/rank<N>/ckpt.pt), read by `init_from: resume`
LATEST_CHECKPOINT = "ckpt.pt"

# The checkpoint files of a run directory by kind (retention counts each kind separately); ckpt.pt is none of them.
# The first group is the iteration (the tie-break of equal modification times).
CHECKPOINT_PATTERNS = {
    "best": re.compile(r"^best-(\d+)-\d+-.*\.pt$"),                              # best-<iter>-<epoch>-<val_loss>.pt
    "regular": re.compile(r"^(\d+)-\d+-.*\.pt$"),                                # <iter>-<epoch>-<val_loss>.pt
    "sync": re.compile(r"^sync-model_version-\d+-iter-(\d+)-epoch-\d+\.pt$"),    # --save_on_sync
}


def checkpoint_kind(name):
    """``best`` | ``regular`` | ``sync`` for a checkpoint file name of the client, else None."""
    for kind, pattern in CHECKPOINT_PATTERNS.items():
        if pattern.match(name):
            return kind
    return None


#===============================================================================
# CheckpointManager
#===============================================================================
class CheckpointManager:
    """Writes the checkpoints of one run directory and keeps at most ``max_checkpoints`` files of each kind it
    writes (best, regular; or sync).

    Retention looks at the directory, not at what this process wrote: at start-up it counts the files of earlier
    runs (by name pattern, ``CHECKPOINT_PATTERNS``), and after every write it removes the oldest files of the kind
    just written (by modification time, then iteration) until ``max_checkpoints`` remain, so a restarted or resumed
    run keeps the limit too. ``ckpt.pt`` is never counted or removed.
    """

    def __init__(self, out_dir, max_checkpoints, kinds=("best", "regular"), logger=None):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.max_checkpoints = max_checkpoints
        self.kinds = tuple(kinds)
        self.logger = logger
        found = {kind: len(self._files(kind)) for kind in self.kinds}
        print(f"Checkpoint directory: {out_dir}")
        if any(found.values()):
            self._say(f"Checkpoint directory {out_dir} holds {', '.join(f'{n} {k}' for k, n in found.items() if n)} "
                      f"checkpoint(s) of earlier runs; at most {max_checkpoints} of each kind are kept (the oldest go "
                      f"first, at the next write of that kind)")

    def _say(self, message):
        print(message)
        if self.logger is not None:
            self.logger.info(message)

    def _files(self, kind):
        """[(mtime_ns, iteration, name)] of the files of ``kind`` in the directory, oldest first."""
        pattern = CHECKPOINT_PATTERNS[kind]
        out = []
        for name in os.listdir(self.out_dir):
            m = pattern.match(name)
            if m:
                try:
                    mtime = os.stat(os.path.join(self.out_dir, name)).st_mtime_ns
                except FileNotFoundError:
                    continue
                out.append((mtime, int(m.group(1)), name))
        return sorted(out)

    def save_checkpoint(self, checkpoint, checkpoint_name, is_best=False, latest=False):
        """Write <out_dir>/<checkpoint_name> and apply the retention limit to its kind.

        latest=True (the regular and best checkpoints of the training loop, not the sync checkpoints) also
        points <out_dir>/ckpt.pt at this file: the file `init_from: resume` reads. ckpt.pt is never counted
        or evicted; it keeps the data of an evicted named file.
        """
        checkpoint_path = os.path.join(self.out_dir, checkpoint_name)
        if os.path.lexists(checkpoint_path):
            # a file of the same name may be ckpt.pt's hard link: write a new file instead of truncating it
            os.remove(checkpoint_path)
        torch.save(checkpoint, checkpoint_path)
        if latest:
            self.update_latest(checkpoint_path)
        kind = checkpoint_kind(checkpoint_name) or ("best" if is_best else "regular")
        self.apply_retention(kind, keep=checkpoint_name)

    def apply_retention(self, kind, keep=None):
        """Remove the oldest files of ``kind`` beyond ``max_checkpoints`` (never ``keep``, the file just written)."""
        files = [f for f in self._files(kind) if f[2] != keep]
        excess = len(files) + (1 if keep else 0) - self.max_checkpoints
        for _, _, name in files[:max(excess, 0)]:
            try:
                os.remove(os.path.join(self.out_dir, name))
            except FileNotFoundError:
                continue
            except OSError as e:
                self._say(f"Could not remove the old checkpoint {name}: {e}")

    def update_latest(self, checkpoint_path):
        """Atomically replace <out_dir>/ckpt.pt with checkpoint_path (written completely before): a hard link
        (no copy, no extra space) or, where the file system has none, a copy, created under a temporary name in
        the same directory and renamed over ckpt.pt, so a reader never sees a partial file."""
        latest_path = os.path.join(self.out_dir, LATEST_CHECKPOINT)
        tmp_path = os.path.join(self.out_dir, f".{LATEST_CHECKPOINT}.tmp-{os.getpid()}")
        if os.path.lexists(tmp_path):
            os.remove(tmp_path)
        try:
            os.link(checkpoint_path, tmp_path)
        except OSError:
            shutil.copyfile(checkpoint_path, tmp_path)
        os.replace(tmp_path, latest_path)


#===============================================================================
# Colorful print
#===============================================================================
def print_color(text, color='yellow'):
    colors = {
        'red': '\033[91m',
        'green': '\033[92m',
        'yellow': '\033[93m',
        'blue': '\033[94m',
        'purple': '\033[95m',
        'cyan': '\033[96m',
        'white': '\033[97m',
        'end': '\033[0m'
    }
    print(f"{colors[color]}{text}{colors['end']}")
