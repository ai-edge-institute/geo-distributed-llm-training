import os
import shutil
import torch

# The latest regular checkpoint of a run directory (ckpt/rank<N>/ckpt.pt), read by `init_from: resume`
LATEST_CHECKPOINT = "ckpt.pt"

#===============================================================================
# CheckpointManager
#===============================================================================
class CheckpointManager:
    def __init__(self, out_dir, max_checkpoints):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        print(f"Checkpoint directory: {out_dir}")
        self.max_checkpoints = max_checkpoints
        self.recent_checkpoints = []
        self.best_checkpoints = []

    def save_checkpoint(self, checkpoint, checkpoint_name, is_best=False, latest=False):
        """Write <out_dir>/<checkpoint_name> and apply the retention limit (max_checkpoints per kind).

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

        if is_best:
            self.best_checkpoints.append(checkpoint_path)
            if len(self.best_checkpoints) > self.max_checkpoints:
                oldest_checkpoint = self.best_checkpoints.pop(0)
                try:
                    os.remove(oldest_checkpoint)
                except:
                    print(f"Error removing oldest checkpoint: {oldest_checkpoint}. The checkpoint may already be removed.")
        else:
            self.recent_checkpoints.append(checkpoint_path)
            if len(self.recent_checkpoints) > self.max_checkpoints:
                oldest_checkpoint = self.recent_checkpoints.pop(0)
                try:
                    os.remove(oldest_checkpoint)
                except:
                    print(f"Error removing oldest checkpoint: {oldest_checkpoint}. The checkpoint may already be removed.")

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
