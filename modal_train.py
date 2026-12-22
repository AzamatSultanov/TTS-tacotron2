"""
Runs a training script on a Modal GPU. Run everything from this folder.

One-time setup (uploading doesn't use GPU time, so do it before your training window):
    pip install modal
    modal setup
    modal volume create tacotron2-uz
    modal volume put tacotron2-uz data/FeruzaSpeech/train data/FeruzaSpeech/train
    modal volume put tacotron2-uz data/FeruzaSpeech/test data/FeruzaSpeech/test
    modal volume put tacotron2-uz data/FeruzaSpeech/dev data/FeruzaSpeech/dev
    modal volume put tacotron2-uz data/clean_trimmed data/clean_trimmed
    modal secret create wandb WANDB_API_KEY=<your key from wandb.ai/authorize>

    modal run --detach modal_train.py
   --detach keeps it running if your laptop sleeps or the terminal closes. Watch it on wandb or modal.com/apps
Get the results:        modal volume get tacotron2-uz work_dir/save_gen save_gen
"""
import subprocess
from pathlib import Path
import modal

GPU = "H100"  # batch 128 needs ~48 GB => an 80 GB card: "H100" or "A100-80GB"
HOURS = 5     # hard stop for the whole job (train_taco.sh already stops training after 4.5 h)

app = modal.App("tacotron2-uz")
volume = modal.Volume.from_name("tacotron2-uz", create_if_missing=True)

### Same package versions as on the Mac where the code was tested ###
image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install("torch==2.15.0", "accelerate==1.16.0", "librosa==1.1.0", "soundfile==0.14.0",
                    "numpy==2.5.5", "pandas==3.1.2", "matplotlib==3.11.2", "wandb")
    .add_local_dir(Path(__file__).parent, "/root/project",
                   ignore=[".venv", ".git", "data", "work_dir", "wandb", "__pycache__", "*.png"])
)


@app.function(image=image, gpu=GPU, timeout=HOURS * 60 * 60, cpu=4, memory=16 * 1024,
              volumes={"/vol": volume}, secrets=[modal.Secret.from_name("wandb")])
def train(script: str):
    import os
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    os.chdir("/root/project")

    ### Copy the audio from the Volume to local disk first (in parallel, ~1 min). Reading 128 files
    ### one by one from the Volume for every batch was too slow and left the GPU waiting ###
    sources = [os.path.join(folder, name) for folder, _, names in os.walk("/vol/data") for name in names]

    def copy_to_local(src):
        dst = src.replace("/vol/data", "/root/data", 1)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)

    with ThreadPoolExecutor(64) as pool:
        list(pool.map(copy_to_local, sources))
    print(f"Copied {len(sources)} files to local disk")

    ### data/ is the local copy, work_dir/ stays on the Volume so checkpoints survive restarts ###
    os.makedirs("/vol/work_dir", exist_ok=True)
    for link, target in [("data", "/root/data"), ("work_dir", "/vol/work_dir")]:
        if not os.path.exists(link):
            os.symlink(target, link)

    ### PYTHONUNBUFFERED: show log lines right away instead of in delayed chunks ###
    subprocess.run(["bash", script], check=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})


@app.local_entrypoint()
def main(script: str = "train_taco.sh"):
    ### spawn = start it on Modal and return right away, so nothing on this laptop/terminal can cancel it ###
    call = train.spawn(script)
    print(f"Started {script} on Modal ({call.object_id}). You can close the terminal. Logs: modal.com/apps")
